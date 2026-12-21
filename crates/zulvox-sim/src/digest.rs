use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zulvox_contract::canonical_zero_f32;

use crate::world::EntityState;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StateDigest {
    pub tick: u64,
    pub overall: String,
    pub transforms: String,
    pub physics: String,
    pub goals: String,
    pub scripts: String,
}

fn hash_f32(h: &mut Sha256, v: f32) {
    let c = canonical_zero_f32(if v.is_finite() { v } else { 0.0 });
    h.update(c.to_le_bytes());
}

fn finish_hex(h: Sha256) -> String {
    hex::encode(h.finalize())
}

/// Computes per-subsystem SHA-256 hashes over deterministic canonical state.
pub fn compute_digest(
    seed: u64,
    tick: u64,
    entities: &BTreeMap<String, EntityState>,
    goals_reached: &BTreeSet<String>,
) -> StateDigest {
    let mut h_tx = Sha256::new();
    let mut h_ph = Sha256::new();
    let mut h_sc = Sha256::new();

    for (id, ent) in entities {
        h_tx.update((id.len() as u64).to_le_bytes());
        h_tx.update(id.as_bytes());
        h_tx.update([u8::from(ent.alive), u8::from(ent.visible)]);
        for v in ent.transform.position {
            hash_f32(&mut h_tx, v);
        }
        for v in ent.transform.rotation {
            hash_f32(&mut h_tx, v);
        }
        for v in ent.transform.scale {
            hash_f32(&mut h_tx, v);
        }

        h_ph.update((id.len() as u64).to_le_bytes());
        h_ph.update(id.as_bytes());
        for v in ent.linear_velocity {
            hash_f32(&mut h_ph, v);
        }
        h_ph.update([u8::from(ent.grounded), u8::from(ent.collider_enabled)]);

        h_sc.update((id.len() as u64).to_le_bytes());
        h_sc.update(id.as_bytes());
        let sc_json = serde_json::to_string(&ent.script_state).unwrap_or_default();
        h_sc.update((sc_json.len() as u64).to_le_bytes());
        h_sc.update(sc_json.as_bytes());
    }

    let mut h_go = Sha256::new();
    for g in goals_reached {
        h_go.update((g.len() as u64).to_le_bytes());
        h_go.update(g.as_bytes());
    }

    let transforms = finish_hex(h_tx);
    let physics = finish_hex(h_ph);
    let goals = finish_hex(h_go);
    let scripts = finish_hex(h_sc);

    let mut h_all = Sha256::new();
    h_all.update(seed.to_le_bytes());
    h_all.update(tick.to_le_bytes());
    h_all.update(transforms.as_bytes());
    h_all.update(physics.as_bytes());
    h_all.update(goals.as_bytes());
    h_all.update(scripts.as_bytes());
    let overall = finish_hex(h_all);

    StateDigest {
        tick,
        overall,
        transforms,
        physics,
        goals,
        scripts,
    }
}
