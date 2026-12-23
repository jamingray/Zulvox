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
///
/// Preserves bit-exact M1–M4 digests when no entity carries `anim_clip` and `vfx_digest` is `None`.
pub fn compute_digest(
    seed: u64,
    tick: u64,
    entities: &BTreeMap<String, EntityState>,
    goals_reached: &BTreeSet<String>,
) -> StateDigest {
    compute_digest_with_vfx(seed, tick, entities, goals_reached, None)
}

/// Computes per-subsystem SHA-256 hashes including optional active VFX state digest.
///
/// Animator fields (`anim_clip`, `anim_time`, `anim_playing`) are mixed ONLY for entities where
/// `anim_clip` is `Some(...)`, and `vfx_digest` is mixed ONLY when `Some(...)`, keeping M1–M4
/// scene digests 100% bit-exact identical.
pub fn compute_digest_with_vfx(
    seed: u64,
    tick: u64,
    entities: &BTreeMap<String, EntityState>,
    goals_reached: &BTreeSet<String>,
    vfx_digest: Option<&str>,
) -> StateDigest {
    compute_digest_with_dialogue(seed, tick, entities, goals_reached, vfx_digest, None)
}

/// Computes per-subsystem SHA-256 hashes including optional VFX digest and dialogue state.
///
/// `dialogue_state` (`0xA5`) and `hit_reaction` (`0xA6`) are mixed ONLY when active/non-empty
/// so all legacy M1–M7 golden digests stay 100% bit-exact.
pub fn compute_digest_with_dialogue(
    seed: u64,
    tick: u64,
    entities: &BTreeMap<String, EntityState>,
    goals_reached: &BTreeSet<String>,
    vfx_digest: Option<&str>,
    dialogue_state: Option<&crate::dialogue::DialogueRuntimeState>,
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
        if let Some(j_en) = ent.joint_enabled {
            h_ph.update([0xB2, u8::from(j_en)]);
            if let Some(mt) = ent.joint_motor_target {
                h_ph.update([1]);
                hash_f32(&mut h_ph, mt);
            } else {
                h_ph.update([0]);
            }
        }
        let has_feel = ent.coyote_timer_s > 0.0
            || ent.jump_buffer_timer_s > 0.0
            || matches!(
                ent.components.get("controller"),
                Some(zulvox_contract::Component::Controller(c))
                    if c.coyote_time_s > 0.0 || c.jump_buffer_s > 0.0
            );
        if has_feel {
            h_ph.update([0xA8]);
            hash_f32(&mut h_ph, ent.coyote_timer_s);
            hash_f32(&mut h_ph, ent.jump_buffer_timer_s);
        }
        if ent.vehicle_state.is_some() || ent.destructible_state.is_some() {
            h_ph.update([0xAB]);
            if let Some(ref vs) = ent.vehicle_state {
                h_ph.update([1]);
                hash_f32(&mut h_ph, vs.throttle);
                hash_f32(&mut h_ph, vs.steer);
                hash_f32(&mut h_ph, vs.brake);
                hash_f32(&mut h_ph, vs.speed);
                h_ph.update(vs.grounded_wheels.to_le_bytes());
                h_ph.update((vs.wheel_compressions.len() as u64).to_le_bytes());
                for c in &vs.wheel_compressions {
                    hash_f32(&mut h_ph, *c);
                }
            } else {
                h_ph.update([0]);
            }
            if let Some(ref ds) = ent.destructible_state {
                h_ph.update([1]);
                hash_f32(&mut h_ph, ds.hp);
                hash_f32(&mut h_ph, ds.max_hp);
                h_ph.update([u8::from(ds.broken)]);
            } else {
                h_ph.update([0]);
            }
        }

        h_sc.update((id.len() as u64).to_le_bytes());
        h_sc.update(id.as_bytes());
        let sc_json = serde_json::to_string(&ent.script_state).unwrap_or_default();
        h_sc.update((sc_json.len() as u64).to_le_bytes());
        h_sc.update(sc_json.as_bytes());

        if let Some(ref clip) = ent.anim_clip {
            h_sc.update([0xA1]);
            h_sc.update((clip.len() as u64).to_le_bytes());
            h_sc.update(clip.as_bytes());
            hash_f32(&mut h_sc, ent.anim_time);
            h_sc.update([u8::from(ent.anim_playing)]);
        }
        if ent.anim_graph_state.is_some() || !ent.ik_overrides.is_empty() {
            h_sc.update([0xA2]);
            if let Some(ref gs) = ent.anim_graph_state {
                h_sc.update([1]);
                h_sc.update((gs.current_state.len() as u64).to_le_bytes());
                h_sc.update(gs.current_state.as_bytes());
                hash_f32(&mut h_sc, gs.state_time_s);
                hash_f32(&mut h_sc, gs.last_norm_time);
                for (pk, pv) in &gs.params {
                    h_sc.update((pk.len() as u64).to_le_bytes());
                    h_sc.update(pk.as_bytes());
                    match *pv {
                        zulvox_anim::AnimParamValue::Float(v) => {
                            h_sc.update([0]);
                            hash_f32(&mut h_sc, v);
                        }
                        zulvox_anim::AnimParamValue::Bool(b) => {
                            h_sc.update([1, u8::from(b)]);
                        }
                    }
                }
            } else {
                h_sc.update([0]);
            }
            h_sc.update((ent.ik_overrides.len() as u64).to_le_bytes());
            for (ck, ov) in &ent.ik_overrides {
                h_sc.update((ck.len() as u64).to_le_bytes());
                h_sc.update(ck.as_bytes());
                if let Some(t) = ov.target {
                    h_sc.update([1]);
                    for c in t {
                        hash_f32(&mut h_sc, c);
                    }
                } else {
                    h_sc.update([0]);
                }
                if let Some(w) = ov.weight {
                    h_sc.update([1]);
                    hash_f32(&mut h_sc, w);
                } else {
                    h_sc.update([0]);
                }
                h_sc.update([match ov.enabled {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                }]);
            }
        }
        if let Some(ref seq) = ent.sequence_state {
            h_sc.update([0xA3]);
            h_sc.update((seq.sequence_id.len() as u64).to_le_bytes());
            h_sc.update(seq.sequence_id.as_bytes());
            hash_f32(&mut h_sc, seq.time_s);
            h_sc.update([u8::from(seq.playing), u8::from(seq.looped)]);
            hash_f32(&mut h_sc, seq.speed);
        }
        if let Some(ref bt) = ent.behavior_state {
            h_sc.update([0xA4]);
            h_sc.update((bt.tree_id.len() as u64).to_le_bytes());
            h_sc.update(bt.tree_id.as_bytes());
            h_sc.update([u8::from(bt.enabled)]);
            h_sc.update(bt.tick_interval_ticks.to_le_bytes());
            match bt.running_node {
                Some(ref rn) => {
                    h_sc.update([1]);
                    h_sc.update((rn.len() as u64).to_le_bytes());
                    h_sc.update(rn.as_bytes());
                }
                None => h_sc.update([0]),
            }
            h_sc.update((bt.blackboard.len() as u64).to_le_bytes());
            for (k, v) in &bt.blackboard {
                h_sc.update((k.len() as u64).to_le_bytes());
                h_sc.update(k.as_bytes());
                match v {
                    zulvox_contract::BlackboardValue::Bool(b) => h_sc.update([0, u8::from(*b)]),
                    zulvox_contract::BlackboardValue::Float(f) => {
                        h_sc.update([1]);
                        hash_f32(&mut h_sc, *f);
                    }
                    zulvox_contract::BlackboardValue::Vec3(vv) => {
                        h_sc.update([2]);
                        for c in vv {
                            hash_f32(&mut h_sc, *c);
                        }
                    }
                    zulvox_contract::BlackboardValue::String(s) => {
                        h_sc.update([3]);
                        h_sc.update((s.len() as u64).to_le_bytes());
                        h_sc.update(s.as_bytes());
                    }
                }
            }
            h_sc.update((bt.wait_timers.len() as u64).to_le_bytes());
            for (k, t) in &bt.wait_timers {
                h_sc.update((k.len() as u64).to_le_bytes());
                h_sc.update(k.as_bytes());
                hash_f32(&mut h_sc, *t);
            }
            h_sc.update((bt.cooldown_until_s.len() as u64).to_le_bytes());
            for (k, t) in &bt.cooldown_until_s {
                h_sc.update((k.len() as u64).to_le_bytes());
                h_sc.update(k.as_bytes());
                hash_f32(&mut h_sc, *t);
            }
            h_sc.update((bt.repeat_counts.len() as u64).to_le_bytes());
            for (k, c) in &bt.repeat_counts {
                h_sc.update((k.len() as u64).to_le_bytes());
                h_sc.update(k.as_bytes());
                h_sc.update(c.to_le_bytes());
            }
        }
        if let Some(ref hr) = ent.hit_reaction {
            h_sc.update([0xA6]);
            for v in hr.impulse {
                hash_f32(&mut h_sc, v);
            }
            hash_f32(&mut h_sc, hr.elapsed_s);
            hash_f32(&mut h_sc, hr.duration_s);
        }
        if let Some(ref sa) = ent.sprite_anim_state {
            h_sc.update([0xA7]);
            h_sc.update((sa.sheet_id.len() as u64).to_le_bytes());
            h_sc.update(sa.sheet_id.as_bytes());
            h_sc.update((sa.clip.len() as u64).to_le_bytes());
            h_sc.update(sa.clip.as_bytes());
            h_sc.update(sa.frame_index.to_le_bytes());
            h_sc.update(sa.sheet_frame.to_le_bytes());
            hash_f32(&mut h_sc, sa.elapsed_s);
            h_sc.update([u8::from(sa.playing), u8::from(sa.looped)]);
            h_sc.update([match sa.flip_x_override {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            }]);
        }
        if ent.stats_state.is_some() || ent.combat_state.is_some() {
            h_sc.update([0xA9]);
            if let Some(ref st) = ent.stats_state {
                h_sc.update([1]);
                hash_f32(&mut h_sc, st.hp);
                hash_f32(&mut h_sc, st.max_hp);
                hash_f32(&mut h_sc, st.stamina);
                hash_f32(&mut h_sc, st.max_stamina);
                hash_f32(&mut h_sc, st.mana);
                hash_f32(&mut h_sc, st.max_mana);
                h_sc.update((st.team.len() as u64).to_le_bytes());
                h_sc.update(st.team.as_bytes());
                h_sc.update((st.attributes.len() as u64).to_le_bytes());
                for (k, v) in &st.attributes {
                    h_sc.update((k.len() as u64).to_le_bytes());
                    h_sc.update(k.as_bytes());
                    hash_f32(&mut h_sc, *v);
                }
                h_sc.update((st.active_effects.len() as u64).to_le_bytes());
                for eff in &st.active_effects {
                    h_sc.update((eff.id.len() as u64).to_le_bytes());
                    h_sc.update(eff.id.as_bytes());
                    h_sc.update((eff.stat.len() as u64).to_le_bytes());
                    h_sc.update(eff.stat.as_bytes());
                    h_sc.update([eff.op as u8]);
                    hash_f32(&mut h_sc, eff.value);
                    hash_f32(&mut h_sc, eff.remaining_s);
                    hash_f32(&mut h_sc, eff.tick_accum_s);
                }
            } else {
                h_sc.update([0]);
            }
            if let Some(ref cb) = ent.combat_state {
                h_sc.update([1]);
                hash_f32(&mut h_sc, cb.i_frame_timer_s);
                h_sc.update((cb.hit_dedupe.len() as u64).to_le_bytes());
                for hid in &cb.hit_dedupe {
                    h_sc.update((hid.len() as u64).to_le_bytes());
                    h_sc.update(hid.as_bytes());
                }
            } else {
                h_sc.update([0]);
            }
        }
        if let Some(ref inv) = ent.inventory_state {
            h_sc.update([0xAA]);
            h_sc.update((inv.database.len() as u64).to_le_bytes());
            h_sc.update(inv.database.as_bytes());
            h_sc.update(inv.capacity.to_le_bytes());
            h_sc.update((inv.items.len() as u64).to_le_bytes());
            for stack in &inv.items {
                h_sc.update((stack.item.len() as u64).to_le_bytes());
                h_sc.update(stack.item.as_bytes());
                h_sc.update(stack.count.to_le_bytes());
            }
            h_sc.update((inv.equipped.len() as u64).to_le_bytes());
            for (slot, item) in &inv.equipped {
                h_sc.update((slot.len() as u64).to_le_bytes());
                h_sc.update(slot.as_bytes());
                h_sc.update((item.len() as u64).to_le_bytes());
                h_sc.update(item.as_bytes());
            }
        }
    }

    if let Some(dlg) = dialogue_state
        && !dlg.is_empty_for_digest()
    {
        h_sc.update([0xA5]);
        match dlg.active_dialogue {
            Some(ref id) => {
                h_sc.update([1]);
                h_sc.update((id.len() as u64).to_le_bytes());
                h_sc.update(id.as_bytes());
            }
            None => h_sc.update([0]),
        }
        match dlg.active_node {
            Some(ref nid) => {
                h_sc.update([1]);
                h_sc.update((nid.len() as u64).to_le_bytes());
                h_sc.update(nid.as_bytes());
            }
            None => h_sc.update([0]),
        }
        h_sc.update((dlg.flags.len() as u64).to_le_bytes());
        for (k, v) in &dlg.flags {
            h_sc.update((k.len() as u64).to_le_bytes());
            h_sc.update(k.as_bytes());
            h_sc.update([u8::from(*v)]);
        }
        h_sc.update((dlg.counters.len() as u64).to_le_bytes());
        for (k, v) in &dlg.counters {
            h_sc.update((k.len() as u64).to_le_bytes());
            h_sc.update(k.as_bytes());
            h_sc.update(v.to_le_bytes());
        }
    }

    if let Some(vd) = vfx_digest {
        h_sc.update([0xF1]);
        h_sc.update((vd.len() as u64).to_le_bytes());
        h_sc.update(vd.as_bytes());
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
