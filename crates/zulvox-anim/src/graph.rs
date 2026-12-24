//! Deterministic animation state machine, 1D/2D blend tree evaluation, and timeline event markers (`v2.3.0`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    AnimBlendTree, AnimCondition, AnimConditionOp, AnimGraphDocument, AnimParamDef, AnimStateDef,
};

use crate::loader::SkinnedAsset;
use crate::skin::{SkinPose, blend_poses, evaluate_clip, rest_pose};

/// Runtime parameter value held by an [`AnimGraphState`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "lowercase")]
pub enum AnimParamValue {
    Float(f32),
    Bool(bool),
}

impl AnimParamValue {
    pub fn as_float(self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(v),
            Self::Bool(_) => None,
        }
    }

    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(v),
            Self::Float(_) => None,
        }
    }
}

/// Deterministic timeline event emitted when a state crosses an `AnimEventMarker`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FiredAnimEvent {
    pub name: String,
    pub state: String,
    pub time_norm: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

/// Snapshot-serializable runtime state of an entity's animation graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnimGraphState {
    pub current_state: String,
    pub state_time_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev_state: Option<String>,
    #[serde(default)]
    pub prev_time_s: f32,
    #[serde(default)]
    pub crossfade_elapsed: f32,
    #[serde(default)]
    pub crossfade_duration: f32,
    #[serde(default)]
    pub params: BTreeMap<String, AnimParamValue>,
    #[serde(default)]
    pub last_norm_time: f32,
}

impl AnimGraphState {
    /// Initializes state at `graph.default_state` with declared parameter defaults.
    pub fn from_graph(graph: &AnimGraphDocument) -> Self {
        let mut params = BTreeMap::new();
        for (k, def) in &graph.parameters {
            let val = match def {
                AnimParamDef::Float { default } => {
                    AnimParamValue::Float(if default.is_finite() { *default } else { 0.0 })
                }
                AnimParamDef::Bool { default } => AnimParamValue::Bool(*default),
            };
            params.insert(k.clone(), val);
        }
        Self {
            current_state: graph.default_state.clone(),
            state_time_s: 0.0,
            prev_state: None,
            prev_time_s: 0.0,
            crossfade_elapsed: 0.0,
            crossfade_duration: 0.0,
            params,
            last_norm_time: 0.0,
        }
    }

    pub fn set_float(&mut self, name: &str, value: f32) {
        let clean = if value.is_finite() {
            if value == 0.0 { 0.0 } else { value }
        } else {
            0.0
        };
        self.params
            .insert(name.to_string(), AnimParamValue::Float(clean));
    }

    pub fn set_bool(&mut self, name: &str, value: bool) {
        self.params
            .insert(name.to_string(), AnimParamValue::Bool(value));
    }
}

fn eval_condition(cond: &AnimCondition, params: &BTreeMap<String, AnimParamValue>) -> bool {
    let Some(&val) = params.get(&cond.param) else {
        return false;
    };
    match (val, cond.float_value, cond.bool_value) {
        (AnimParamValue::Float(a), Some(b), _) => match cond.op {
            AnimConditionOp::Gt => a > b,
            AnimConditionOp::Gte => a >= b,
            AnimConditionOp::Lt => a < b,
            AnimConditionOp::Lte => a <= b,
            AnimConditionOp::Eq => (a - b).abs() <= 1e-5,
            AnimConditionOp::Neq => (a - b).abs() > 1e-5,
        },
        (AnimParamValue::Bool(a), _, Some(b)) => match cond.op {
            AnimConditionOp::Eq => a == b,
            AnimConditionOp::Neq => a != b,
            _ => false,
        },
        _ => false,
    }
}

fn compute_1d_weights(
    tree_param: &str,
    children: &[zulvox_contract::BlendChild1D],
    params: &BTreeMap<String, AnimParamValue>,
) -> Vec<(usize, f32)> {
    if children.is_empty() {
        return Vec::new();
    }
    if children.len() == 1 {
        return vec![(0, 1.0)];
    }
    let val = params
        .get(tree_param)
        .and_then(|v| v.as_float())
        .unwrap_or(0.0);
    let mut order: Vec<(f32, usize)> = children
        .iter()
        .enumerate()
        .map(|(i, c)| (c.threshold, i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if val <= order[0].0 {
        return vec![(order[0].1, 1.0)];
    }
    let last = order[order.len() - 1];
    if val >= last.0 {
        return vec![(last.1, 1.0)];
    }
    for w in order.windows(2) {
        let (t0, i0) = w[0];
        let (t1, i1) = w[1];
        if val >= t0 && val <= t1 {
            let span = (t1 - t0).max(1e-6);
            let alpha = ((val - t0) / span).clamp(0.0, 1.0);
            if alpha <= 1e-5 {
                return vec![(i0, 1.0)];
            }
            if alpha >= 1.0 - 1e-5 {
                return vec![(i1, 1.0)];
            }
            return vec![(i0, 1.0 - alpha), (i1, alpha)];
        }
    }
    vec![(order[0].1, 1.0)]
}

fn compute_2d_weights(
    param_x: &str,
    param_y: &str,
    children: &[zulvox_contract::BlendChild2D],
    params: &BTreeMap<String, AnimParamValue>,
) -> Vec<(usize, f32)> {
    if children.is_empty() {
        return Vec::new();
    }
    if children.len() == 1 {
        return vec![(0, 1.0)];
    }
    let px = params
        .get(param_x)
        .and_then(|v| v.as_float())
        .unwrap_or(0.0);
    let py = params
        .get(param_y)
        .and_then(|v| v.as_float())
        .unwrap_or(0.0);
    for (i, c) in children.iter().enumerate() {
        let d2 = (px - c.position[0]).powi(2) + (py - c.position[1]).powi(2);
        if d2 <= 1e-8 {
            return vec![(i, 1.0)];
        }
    }
    let mut raw = Vec::with_capacity(children.len());
    let mut sum = 0.0_f32;
    for (i, c) in children.iter().enumerate() {
        let d2 = (px - c.position[0]).powi(2) + (py - c.position[1]).powi(2);
        let w = 1.0 / d2.max(1e-6);
        raw.push((i, w));
        sum += w;
    }
    if sum <= 1e-8 {
        return vec![(0, 1.0)];
    }
    for (_, w) in &mut raw {
        *w /= sum;
    }
    raw
}

fn state_duration(
    state_def: &AnimStateDef,
    params: &BTreeMap<String, AnimParamValue>,
    clip_durations: &BTreeMap<String, f32>,
) -> f32 {
    if let Some(ref clip) = state_def.clip {
        return clip_durations.get(clip).copied().unwrap_or(1.0).max(1e-4);
    }
    if let Some(ref tree) = state_def.blend_tree {
        match tree {
            AnimBlendTree::OneD { param, children } => {
                let weights = compute_1d_weights(param, children, params);
                let dur: f32 = weights
                    .iter()
                    .map(|&(idx, w)| {
                        let c = &children[idx];
                        let d = clip_durations.get(&c.clip).copied().unwrap_or(1.0);
                        (d / c.speed.max(1e-3)) * w
                    })
                    .sum();
                return dur.max(1e-4);
            }
            AnimBlendTree::TwoD {
                param_x,
                param_y,
                children,
            } => {
                let weights = compute_2d_weights(param_x, param_y, children, params);
                let dur: f32 = weights
                    .iter()
                    .map(|&(idx, w)| {
                        let c = &children[idx];
                        let d = clip_durations.get(&c.clip).copied().unwrap_or(1.0);
                        (d / c.speed.max(1e-3)) * w
                    })
                    .sum();
                return dur.max(1e-4);
            }
        }
    }
    1.0
}

fn collect_crossed_events(
    state_name: &str,
    state_def: &AnimStateDef,
    prev_norm: f32,
    curr_norm: f32,
    wrapped: bool,
    out: &mut Vec<FiredAnimEvent>,
) {
    if state_def.events.is_empty() {
        return;
    }
    let mut markers: Vec<(f32, usize)> = state_def
        .events
        .iter()
        .enumerate()
        .map(|(i, e)| (e.time_norm.clamp(0.0, 1.0), i))
        .collect();
    markers.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (tn, idx) in markers {
        let crossed = if wrapped {
            tn > prev_norm || tn <= curr_norm
        } else {
            tn > prev_norm && tn <= curr_norm
        };
        if crossed {
            let ev = &state_def.events[idx];
            out.push(FiredAnimEvent {
                name: ev.name.clone(),
                state: state_name.to_string(),
                time_norm: tn,
                data: ev.data.clone(),
            });
        }
    }
}

/// Advances an [`AnimGraphState`] deterministically by `dt` seconds and returns fired events.
pub fn step_anim_graph(
    graph: &AnimGraphDocument,
    state: &mut AnimGraphState,
    dt: f32,
    clip_durations: &BTreeMap<String, f32>,
) -> Vec<FiredAnimEvent> {
    let mut fired = Vec::new();
    let Some(curr_def) = graph.states.get(&state.current_state) else {
        if graph.states.contains_key(&graph.default_state) {
            state.current_state = graph.default_state.clone();
            state.state_time_s = 0.0;
            state.last_norm_time = 0.0;
        }
        return fired;
    };

    let clean_dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
    let speed = if curr_def.speed.is_finite() {
        curr_def.speed.max(0.0)
    } else {
        1.0
    };
    let duration = state_duration(curr_def, &state.params, clip_durations);
    let prev_norm = state.last_norm_time.clamp(0.0, 1.0);
    let next_time = state.state_time_s + clean_dt * speed;
    let (final_time, curr_norm, wrapped) = if curr_def.looped {
        let w = next_time >= duration && duration > 0.0;
        let t = next_time.rem_euclid(duration);
        (t, (t / duration).clamp(0.0, 1.0), w)
    } else {
        let t = next_time.clamp(0.0, duration);
        (t, (t / duration).clamp(0.0, 1.0), false)
    };
    state.state_time_s = if final_time == 0.0 { 0.0 } else { final_time };
    state.last_norm_time = if curr_norm == 0.0 { 0.0 } else { curr_norm };

    if state.crossfade_duration > 0.0 && state.prev_state.is_some() {
        state.crossfade_elapsed =
            (state.crossfade_elapsed + clean_dt).min(state.crossfade_duration);
        state.prev_time_s += clean_dt;
        if state.crossfade_elapsed >= state.crossfade_duration {
            state.prev_state = None;
        }
    }

    collect_crossed_events(
        &state.current_state,
        curr_def,
        prev_norm,
        curr_norm,
        wrapped,
        &mut fired,
    );

    // Evaluate transitions deterministically: highest priority first, then declaration order.
    let mut candidates: Vec<(i32, usize)> = graph
        .transitions
        .iter()
        .enumerate()
        .filter(|(_, tr)| {
            (tr.from == state.current_state || tr.from == "*")
                && tr.to != state.current_state
                && graph.states.contains_key(&tr.to)
        })
        .map(|(i, tr)| (tr.priority, i))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for (_, idx) in candidates {
        let tr = &graph.transitions[idx];
        if let Some(exit_time) = tr.exit_time
            && curr_norm + 1e-5 < exit_time
        {
            continue;
        }
        if tr
            .conditions
            .iter()
            .all(|c| eval_condition(c, &state.params))
        {
            state.prev_state = Some(state.current_state.clone());
            state.prev_time_s = state.state_time_s;
            state.crossfade_duration = tr.crossfade_s.max(0.0);
            state.crossfade_elapsed = 0.0;
            state.current_state = tr.to.clone();
            state.state_time_s = 0.0;
            state.last_norm_time = 0.0;
            break;
        }
    }

    fired
}

fn evaluate_state_pose(
    asset: &SkinnedAsset,
    state_def: &AnimStateDef,
    state_time_s: f32,
    params: &BTreeMap<String, AnimParamValue>,
) -> SkinPose {
    if let Some(ref clip_name) = state_def.clip {
        return evaluate_clip(asset, clip_name, state_time_s, state_def.looped);
    }
    if let Some(ref tree) = state_def.blend_tree {
        match tree {
            AnimBlendTree::OneD { param, children } => {
                let weights = compute_1d_weights(param, children, params);
                return blend_weighted_clips(
                    asset,
                    &weights
                        .into_iter()
                        .map(|(i, w)| (children[i].clip.as_str(), children[i].speed, w))
                        .collect::<Vec<_>>(),
                    state_time_s,
                    state_def.looped,
                );
            }
            AnimBlendTree::TwoD {
                param_x,
                param_y,
                children,
            } => {
                let weights = compute_2d_weights(param_x, param_y, children, params);
                return blend_weighted_clips(
                    asset,
                    &weights
                        .into_iter()
                        .map(|(i, w)| (children[i].clip.as_str(), children[i].speed, w))
                        .collect::<Vec<_>>(),
                    state_time_s,
                    state_def.looped,
                );
            }
        }
    }
    rest_pose(asset)
}

fn blend_weighted_clips(
    asset: &SkinnedAsset,
    items: &[(&str, f32, f32)],
    time_s: f32,
    looped: bool,
) -> SkinPose {
    let mut acc_pose: Option<SkinPose> = None;
    let mut acc_w = 0.0_f32;
    for &(clip_name, speed, w) in items {
        if w <= 1e-5 {
            continue;
        }
        let s = if speed.is_finite() {
            speed.max(0.0)
        } else {
            1.0
        };
        let pose = evaluate_clip(asset, clip_name, time_s * s, looped);
        match acc_pose {
            None => {
                acc_pose = Some(pose);
                acc_w = w;
            }
            Some(ref cur) => {
                let next_w = acc_w + w;
                let t = (w / next_w.max(1e-6)).clamp(0.0, 1.0);
                acc_pose = Some(blend_poses(cur, &pose, t));
                acc_w = next_w;
            }
        }
    }
    acc_pose.unwrap_or_else(|| rest_pose(asset))
}

/// Evaluates the blended pose for `state` on `asset`, including active state crossfading.
pub fn evaluate_anim_graph_pose(
    asset: &SkinnedAsset,
    graph: &AnimGraphDocument,
    state: &AnimGraphState,
) -> SkinPose {
    let Some(curr_def) = graph.states.get(&state.current_state) else {
        return rest_pose(asset);
    };
    let curr_pose = evaluate_state_pose(asset, curr_def, state.state_time_s, &state.params);
    if let Some(ref prev_name) = state.prev_state
        && state.crossfade_duration > 1e-5
        && state.crossfade_elapsed < state.crossfade_duration
        && let Some(prev_def) = graph.states.get(prev_name)
    {
        let prev_pose = evaluate_state_pose(asset, prev_def, state.prev_time_s, &state.params);
        let alpha = (state.crossfade_elapsed / state.crossfade_duration).clamp(0.0, 1.0);
        return blend_poses(&prev_pose, &curr_pose, alpha);
    }
    curr_pose
}
