//! Deterministic Behavior Tree & Blackboard runtime evaluator (`*.bt.json`, `v2.7.0`, `GAP-AI1`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    BehaviorTreeDocument, BlackboardValue, BtCompareOp, BtNode, canonical_zero_f32, scrub_f32,
};

/// Result status returned by evaluating a behavior tree node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BtStatus {
    Success,
    Failure,
    Running,
}

/// Steering directive emitted by an active [`BtNode::MoveTo`] leaf.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BtMoveGoal {
    pub node_id: String,
    pub target: [f32; 3],
    pub speed: Option<f32>,
    pub stop_distance: f32,
}

/// Event emitted deterministically onto the simulation `EventBus` by `emit-event` or `script-leaf`.
#[derive(Debug, Clone, PartialEq)]
pub struct BtFiredEvent {
    pub name: String,
    pub target_entity: Option<String>,
    pub data: serde_json::Value,
}

/// Per-entity snapshotted runtime state for a `BehaviorComponent`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BehaviorRuntimeState {
    pub tree_id: String,
    pub enabled: bool,
    pub tick_interval_ticks: u32,
    pub running_node: Option<String>,
    pub blackboard: BTreeMap<String, BlackboardValue>,
    pub wait_timers: BTreeMap<String, f32>,
    pub cooldown_until_s: BTreeMap<String, f32>,
    pub repeat_counts: BTreeMap<String, u32>,
    pub move_arrived_node: Option<String>,
}

impl BehaviorRuntimeState {
    pub fn new(
        tree_id: String,
        enabled: bool,
        tick_interval_ticks: u32,
        overrides: &BTreeMap<String, BlackboardValue>,
    ) -> Self {
        let mut blackboard = BTreeMap::new();
        for (k, v) in overrides {
            blackboard.insert(k.clone(), v.clone().scrubbed());
        }
        Self {
            tree_id,
            enabled,
            tick_interval_ticks: tick_interval_ticks.max(1),
            running_node: None,
            blackboard,
            wait_timers: BTreeMap::new(),
            cooldown_until_s: BTreeMap::new(),
            repeat_counts: BTreeMap::new(),
            move_arrived_node: None,
        }
    }

    pub fn seed_defaults_from_doc(&mut self, doc: &BehaviorTreeDocument) {
        for (k, v) in &doc.initial_blackboard {
            self.blackboard
                .entry(k.clone())
                .or_insert_with(|| v.clone().scrubbed());
        }
    }

    pub fn reset(&mut self, doc: Option<&BehaviorTreeDocument>) {
        self.running_node = None;
        self.wait_timers.clear();
        self.cooldown_until_s.clear();
        self.repeat_counts.clear();
        self.move_arrived_node = None;
        self.blackboard.clear();
        if let Some(d) = doc {
            for (k, v) in &d.initial_blackboard {
                self.blackboard.insert(k.clone(), v.clone().scrubbed());
            }
        }
    }
}

fn eval_compare(
    op: BtCompareOp,
    actual: Option<&BlackboardValue>,
    expected: Option<&BlackboardValue>,
) -> bool {
    match op {
        BtCompareOp::Exists => actual.is_some(),
        BtCompareOp::Eq => actual == expected,
        BtCompareOp::Ne => actual != expected,
        BtCompareOp::Gt => {
            matches!((actual.and_then(|v| v.as_f32()), expected.and_then(|v| v.as_f32())), (Some(a), Some(b)) if a > b)
        }
        BtCompareOp::Gte => {
            matches!((actual.and_then(|v| v.as_f32()), expected.and_then(|v| v.as_f32())), (Some(a), Some(b)) if a >= b)
        }
        BtCompareOp::Lt => {
            matches!((actual.and_then(|v| v.as_f32()), expected.and_then(|v| v.as_f32())), (Some(a), Some(b)) if a < b)
        }
        BtCompareOp::Lte => {
            matches!((actual.and_then(|v| v.as_f32()), expected.and_then(|v| v.as_f32())), (Some(a), Some(b)) if a <= b)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_node(
    node: &BtNode,
    state: &mut BehaviorRuntimeState,
    entity_pos: [f32; 3],
    entity_positions: &BTreeMap<String, [f32; 3]>,
    dt: f32,
    sim_time_s: f32,
    events: &mut Vec<BtFiredEvent>,
    move_goal: &mut Option<BtMoveGoal>,
) -> BtStatus {
    match node {
        BtNode::Selector { children, .. } => {
            for ch in children {
                let st = eval_node(
                    ch,
                    state,
                    entity_pos,
                    entity_positions,
                    dt,
                    sim_time_s,
                    events,
                    move_goal,
                );
                if st != BtStatus::Failure {
                    return st;
                }
            }
            BtStatus::Failure
        }
        BtNode::Sequence { children, .. } => {
            for ch in children {
                let st = eval_node(
                    ch,
                    state,
                    entity_pos,
                    entity_positions,
                    dt,
                    sim_time_s,
                    events,
                    move_goal,
                );
                if st != BtStatus::Success {
                    return st;
                }
            }
            BtStatus::Success
        }
        BtNode::Parallel {
            success_threshold,
            children,
            ..
        } => {
            let mut successes = 0usize;
            let mut running = 0usize;
            let mut failures = 0usize;
            for ch in children {
                match eval_node(
                    ch,
                    state,
                    entity_pos,
                    entity_positions,
                    dt,
                    sim_time_s,
                    events,
                    move_goal,
                ) {
                    BtStatus::Success => successes += 1,
                    BtStatus::Running => running += 1,
                    BtStatus::Failure => failures += 1,
                }
            }
            let thresh = (*success_threshold as usize).max(1);
            if successes >= thresh {
                BtStatus::Success
            } else if successes + running < thresh && failures > 0 {
                BtStatus::Failure
            } else {
                BtStatus::Running
            }
        }
        BtNode::Inverter { child, .. } => {
            match eval_node(
                child,
                state,
                entity_pos,
                entity_positions,
                dt,
                sim_time_s,
                events,
                move_goal,
            ) {
                BtStatus::Success => BtStatus::Failure,
                BtStatus::Failure => BtStatus::Success,
                BtStatus::Running => BtStatus::Running,
            }
        }
        BtNode::Repeat { id, times, child } => {
            let st = eval_node(
                child,
                state,
                entity_pos,
                entity_positions,
                dt,
                sim_time_s,
                events,
                move_goal,
            );
            match st {
                BtStatus::Running => BtStatus::Running,
                BtStatus::Failure => {
                    state.repeat_counts.remove(id);
                    BtStatus::Failure
                }
                BtStatus::Success => {
                    if *times == 0 {
                        BtStatus::Running
                    } else {
                        let c = state.repeat_counts.entry(id.clone()).or_insert(0);
                        *c += 1;
                        if *c >= *times {
                            state.repeat_counts.remove(id);
                            BtStatus::Success
                        } else {
                            BtStatus::Running
                        }
                    }
                }
            }
        }
        BtNode::Cooldown {
            id,
            duration_s,
            child,
        } => {
            let until = state.cooldown_until_s.get(id).copied().unwrap_or(-1.0);
            if sim_time_s < until {
                return BtStatus::Failure;
            }
            let st = eval_node(
                child,
                state,
                entity_pos,
                entity_positions,
                dt,
                sim_time_s,
                events,
                move_goal,
            );
            if st == BtStatus::Success {
                state.cooldown_until_s.insert(
                    id.clone(),
                    canonical_zero_f32(sim_time_s + duration_s.max(0.0)),
                );
            }
            st
        }
        BtNode::CheckBlackboard { key, op, value, .. } => {
            let actual = state.blackboard.get(key);
            if eval_compare(*op, actual, value.as_ref()) {
                BtStatus::Success
            } else {
                BtStatus::Failure
            }
        }
        BtNode::SetBlackboard { key, value, .. } => {
            state
                .blackboard
                .insert(key.clone(), value.clone().scrubbed());
            BtStatus::Success
        }
        BtNode::MoveTo {
            id,
            target_key,
            target_entity,
            position,
            speed,
            stop_distance,
        } => {
            let target = target_key
                .as_deref()
                .and_then(|k| state.blackboard.get(k))
                .and_then(|v| v.as_vec3())
                .or_else(|| {
                    target_entity
                        .as_deref()
                        .and_then(|eid| entity_positions.get(eid).copied())
                })
                .or(*position);
            let Some(tgt) = target else {
                return BtStatus::Failure;
            };
            let dx = tgt[0] - entity_pos[0];
            let dy = tgt[1] - entity_pos[1];
            let dz = tgt[2] - entity_pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist <= stop_distance.max(0.05)
                || state.move_arrived_node.as_deref() == Some(id.as_str())
            {
                state.move_arrived_node = None;
                return BtStatus::Success;
            }
            state.running_node = Some(id.clone());
            *move_goal = Some(BtMoveGoal {
                node_id: id.clone(),
                target: tgt,
                speed: *speed,
                stop_distance: stop_distance.max(0.05),
            });
            BtStatus::Running
        }
        BtNode::Wait { id, duration_s } => {
            let elapsed = state.wait_timers.entry(id.clone()).or_insert(0.0);
            *elapsed = canonical_zero_f32(scrub_f32(*elapsed + dt.max(0.0)).0);
            if *elapsed >= duration_s.max(0.0) {
                state.wait_timers.remove(id);
                BtStatus::Success
            } else {
                state.running_node = Some(id.clone());
                BtStatus::Running
            }
        }
        BtNode::EmitEvent {
            event,
            target_entity,
            data,
            ..
        } => {
            events.push(BtFiredEvent {
                name: event.clone(),
                target_entity: target_entity.clone(),
                data: data.clone().unwrap_or_else(|| serde_json::json!({})),
            });
            BtStatus::Success
        }
        BtNode::ScriptLeaf { id, action } => {
            events.push(BtFiredEvent {
                name: "bt-action".to_string(),
                target_entity: None,
                data: serde_json::json!({ "nodeId": id, "action": action }),
            });
            BtStatus::Success
        }
    }
}

/// Evaluates one deterministic tick of `doc` against `state`.
pub fn tick_behavior_tree(
    state: &mut BehaviorRuntimeState,
    doc: &BehaviorTreeDocument,
    entity_pos: [f32; 3],
    entity_positions: &BTreeMap<String, [f32; 3]>,
    dt: f32,
    sim_time_s: f32,
) -> (BtStatus, Vec<BtFiredEvent>, Option<BtMoveGoal>) {
    if !state.enabled {
        return (BtStatus::Failure, Vec::new(), None);
    }
    state.seed_defaults_from_doc(doc);
    state.running_node = None;
    let mut events = Vec::new();
    let mut move_goal = None;
    let status = eval_node(
        &doc.root,
        state,
        entity_pos,
        entity_positions,
        dt,
        sim_time_s,
        &mut events,
        &mut move_goal,
    );
    (status, events, move_goal)
}
