//! Deterministic Dialogue & Quest/Flag Graph runtime state (`*.dialogue.json`, `v3.0.0`, `GAP-N1`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use zulvox_contract::{DialogueCompareOp, DialogueCondition, DialogueValue};

/// Snapshotted runtime state for active dialogue playback and quest flags/counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DialogueRuntimeState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_dialogue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_node: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub flags: BTreeMap<String, bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters: BTreeMap<String, i32>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub visited_nodes: BTreeSet<String>,
}

impl DialogueRuntimeState {
    /// Returns `true` when no dialogue is active and no flags/counters have been mutated.
    /// Used to preserve bit-exact golden `StateDigest` parity on scenes without dialogue state.
    pub fn is_empty_for_digest(&self) -> bool {
        self.active_dialogue.is_none()
            && self.active_node.is_none()
            && self.flags.is_empty()
            && self.counters.is_empty()
    }
}

/// Evaluates a [`DialogueCondition`] deterministically against current quest `flags` and `counters`.
pub fn eval_dialogue_condition(
    cond: &DialogueCondition,
    flags: &BTreeMap<String, bool>,
    counters: &BTreeMap<String, i32>,
) -> bool {
    eval_dialogue_condition_with_inventory(cond, flags, counters, None)
}

/// Evaluates a [`DialogueCondition`] against quest `flags`, `counters`, and optional inventory item counts.
pub fn eval_dialogue_condition_with_inventory(
    cond: &DialogueCondition,
    flags: &BTreeMap<String, bool>,
    counters: &BTreeMap<String, i32>,
    item_counts: Option<&BTreeMap<String, u32>>,
) -> bool {
    if let Some(ref item_id) = cond.item {
        let min_req = cond.min_count.unwrap_or(1);
        let have = item_counts
            .and_then(|m| m.get(item_id))
            .copied()
            .unwrap_or(0);
        return have >= min_req;
    }
    if let Some(ref fkey) = cond.flag {
        let actual = flags.get(fkey).copied().unwrap_or(false);
        return match cond.op {
            DialogueCompareOp::Truthy => actual,
            DialogueCompareOp::Falsy => !actual,
            DialogueCompareOp::Eq => {
                matches!(cond.value, Some(DialogueValue::Bool(b)) if b == actual)
                    || (cond.value.is_none() && actual)
            }
            DialogueCompareOp::Ne => {
                matches!(cond.value, Some(DialogueValue::Bool(b)) if b != actual)
            }
            _ => false,
        };
    }
    if let Some(ref ckey) = cond.counter {
        let actual = counters.get(ckey).copied().unwrap_or(0);
        let expected = match cond.value {
            Some(DialogueValue::Int(i)) => i,
            Some(DialogueValue::Bool(b)) => i32::from(b),
            _ => 0,
        };
        return match cond.op {
            DialogueCompareOp::Truthy => actual != 0,
            DialogueCompareOp::Falsy => actual == 0,
            DialogueCompareOp::Eq => actual == expected,
            DialogueCompareOp::Ne => actual != expected,
            DialogueCompareOp::Gt => actual > expected,
            DialogueCompareOp::Gte => actual >= expected,
            DialogueCompareOp::Lt => actual < expected,
            DialogueCompareOp::Lte => actual <= expected,
        };
    }
    true
}
