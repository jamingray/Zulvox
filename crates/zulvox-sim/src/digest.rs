use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zulvox_contract::canonical_zero_f32;

use crate::world::{EntityState, InputState, World};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DigestVersion {
    #[default]
    V1,
    V2,
}

impl DigestVersion {
    pub fn is_v1(&self) -> bool {
        *self == Self::V1
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubsystemDigests {
    pub clock: String,
    pub input: String,
    pub scene: String,
    pub gameplay: String,
    pub physics: String,
    pub scripts: String,
    pub ai: String,
    pub rng: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StateDigest {
    #[serde(default, skip_serializing_if = "DigestVersion::is_v1")]
    pub version: DigestVersion,
    pub tick: u64,
    pub overall: String,
    pub transforms: String,
    pub physics: String,
    pub goals: String,
    pub scripts: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsystems: Option<SubsystemDigests>,
}

fn hash_f32(h: &mut Sha256, v: f32) {
    let c = canonical_zero_f32(if v.is_finite() { v } else { 0.0 });
    h.update(c.to_le_bytes());
}

fn hash_f64(h: &mut Sha256, v: f64) {
    let f = if v.is_finite() { v } else { 0.0 };
    let c = if f == 0.0 { 0.0 } else { f };
    h.update(c.to_le_bytes());
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_opt_str(h: &mut Sha256, s: Option<&str>) {
    match s {
        Some(v) => {
            h.update([1]);
            hash_str(h, v);
        }
        None => h.update([0]),
    }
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
                if cb.attack_instance != 0 {
                    h_sc.update([0xAC]);
                    h_sc.update(cb.attack_instance.to_le_bytes());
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
        version: DigestVersion::V1,
        tick,
        overall,
        transforms,
        physics,
        goals,
        scripts,
        subsystems: None,
    }
}

fn hash_input_state(h: &mut Sha256, inp: &InputState) {
    hash_str(h, &inp.context);
    h.update((inp.buttons_held.len() as u64).to_le_bytes());
    for b in &inp.buttons_held {
        hash_str(h, b);
    }
    h.update((inp.buttons_pressed.len() as u64).to_le_bytes());
    for b in &inp.buttons_pressed {
        hash_str(h, b);
    }
    h.update((inp.buttons_released.len() as u64).to_le_bytes());
    for b in &inp.buttons_released {
        hash_str(h, b);
    }
    h.update((inp.axes.len() as u64).to_le_bytes());
    for (k, v) in &inp.axes {
        hash_str(h, k);
        hash_f32(h, v[0]);
        hash_f32(h, v[1]);
    }
    hash_f32(h, inp.look_delta[0]);
    hash_f32(h, inp.look_delta[1]);
    h.update((inp.button_timers.len() as u64).to_le_bytes());
    for (k, t) in &inp.button_timers {
        hash_str(h, k);
        h.update(t.to_le_bytes());
    }
    h.update((inp.axis_timers.len() as u64).to_le_bytes());
    for (k, t) in &inp.axis_timers {
        hash_str(h, k);
        h.update(t.to_le_bytes());
    }
}

fn hash_transform(h: &mut Sha256, tr: &zulvox_contract::TransformDoc) {
    for v in tr.position {
        hash_f32(h, v);
    }
    for v in tr.rotation {
        hash_f32(h, v);
    }
    for v in tr.scale {
        hash_f32(h, v);
    }
}

fn hash_json_value(h: &mut Sha256, val: &serde_json::Value) {
    match val {
        serde_json::Value::Null => h.update([0]),
        serde_json::Value::Bool(b) => h.update([1, u8::from(*b)]),
        serde_json::Value::Number(n) => {
            h.update([2]);
            if let Some(i) = n.as_i64() {
                h.update([0]);
                h.update(i.to_le_bytes());
            } else if let Some(u) = n.as_u64() {
                h.update([1]);
                h.update(u.to_le_bytes());
            } else if let Some(f) = n.as_f64() {
                h.update([2]);
                hash_f64(h, f);
            } else {
                h.update([3]);
                hash_str(h, &n.to_string());
            }
        }
        serde_json::Value::String(s) => {
            h.update([3]);
            hash_str(h, s);
        }
        serde_json::Value::Array(arr) => {
            h.update([4]);
            h.update((arr.len() as u64).to_le_bytes());
            for item in arr {
                hash_json_value(h, item);
            }
        }
        serde_json::Value::Object(map) => {
            h.update([5]);
            let sorted: BTreeMap<&String, &serde_json::Value> = map.iter().collect();
            h.update((sorted.len() as u64).to_le_bytes());
            for (k, v) in sorted {
                hash_str(h, k);
                hash_json_value(h, v);
            }
        }
    }
}

/// Computes the versioned `DigestVersion::V2` simulation digest covering all 8 authoritative subsystems.
pub fn compute_digest_v2(world: &World) -> StateDigest {
    // 1. Clock
    let mut h_clock = Sha256::new();
    h_clock.update(world.clock.tick.to_le_bytes());
    h_clock.update(world.clock.tick_rate.to_le_bytes());
    hash_f64(&mut h_clock, world.clock.fixed_dt);
    hash_f64(&mut h_clock, world.clock.sim_time);
    hash_f32(&mut h_clock, world.clock.time_scale);
    h_clock.update([
        u8::from(world.clock.paused),
        u8::from(world.clock.simulation_paused),
    ]);
    h_clock.update(world.paused_ticks.to_le_bytes());

    // 2. Input
    let mut h_input = Sha256::new();
    hash_input_state(&mut h_input, &world.input);
    h_input.update((world.player_inputs.len() as u64).to_le_bytes());
    for (pidx, pin) in &world.player_inputs {
        h_input.update([*pidx]);
        hash_input_state(&mut h_input, pin);
    }
    h_input.update((world.input_hold_ticks.len() as u64).to_le_bytes());
    for (pidx, map) in &world.input_hold_ticks {
        h_input.update([*pidx]);
        h_input.update((map.len() as u64).to_le_bytes());
        for (act, ticks) in map {
            hash_str(&mut h_input, act);
            h_input.update(ticks.to_le_bytes());
        }
    }
    h_input.update((world.input_last_press_tick.len() as u64).to_le_bytes());
    for (pidx, map) in &world.input_last_press_tick {
        h_input.update([*pidx]);
        h_input.update((map.len() as u64).to_le_bytes());
        for (act, t) in map {
            hash_str(&mut h_input, act);
            h_input.update(t.to_le_bytes());
        }
    }
    h_input.update((world.input_triggered.len() as u64).to_le_bytes());
    for (pidx, act) in &world.input_triggered {
        h_input.update([*pidx]);
        hash_str(&mut h_input, act);
    }
    h_input.update((world.input_just_triggered.len() as u64).to_le_bytes());
    for (pidx, act) in &world.input_just_triggered {
        h_input.update([*pidx]);
        hash_str(&mut h_input, act);
    }
    h_input.update((world.input_context_stack.len() as u64).to_le_bytes());
    for ctx in &world.input_context_stack {
        hash_str(&mut h_input, ctx);
    }

    // 3. Scene
    let mut h_scene = Sha256::new();
    hash_opt_str(&mut h_scene, world.active_scene_path.as_deref());
    h_scene.update(world.scene_generation.to_le_bytes());
    hash_str(&mut h_scene, &world.scene.meta.name);
    hash_str(&mut h_scene, world.scene.meta.space.as_str());
    match world.scene.meta.bounds {
        Some(bounds) => {
            h_scene.update([1]);
            for v in bounds.min {
                hash_f32(&mut h_scene, v);
            }
            for v in bounds.max {
                hash_f32(&mut h_scene, v);
            }
        }
        None => h_scene.update([0]),
    }
    for v in world.effective_gravity() {
        hash_f32(&mut h_scene, v);
    }
    h_scene.update((world.loaded_sub_scenes.len() as u64).to_le_bytes());
    for (pfx, path) in &world.loaded_sub_scenes {
        hash_str(&mut h_scene, pfx);
        hash_str(&mut h_scene, path);
    }
    match &world.pending_scene_transition {
        Some(pt) => {
            h_scene.update([1]);
            hash_str(&mut h_scene, &pt.scene_path);
            hash_f32(&mut h_scene, pt.fade_s);
        }
        None => h_scene.update([0]),
    }
    h_scene.update(world.next_spawn_seq.to_le_bytes());

    // 4. Gameplay, 5. Physics + Transforms, 6. Scripts, 7. AI
    let mut h_gameplay = Sha256::new();
    h_gameplay.update((world.goals_reached.len() as u64).to_le_bytes());
    for g in &world.goals_reached {
        hash_str(&mut h_gameplay, g);
    }
    h_gameplay.update((world.fired_triggers.len() as u64).to_le_bytes());
    for t in &world.fired_triggers {
        hash_str(&mut h_gameplay, t);
    }
    hash_opt_str(
        &mut h_gameplay,
        world.dialogue_state.active_dialogue.as_deref(),
    );
    hash_opt_str(&mut h_gameplay, world.dialogue_state.active_node.as_deref());
    h_gameplay.update((world.dialogue_state.flags.len() as u64).to_le_bytes());
    for (k, v) in &world.dialogue_state.flags {
        hash_str(&mut h_gameplay, k);
        h_gameplay.update([u8::from(*v)]);
    }
    h_gameplay.update((world.dialogue_state.counters.len() as u64).to_le_bytes());
    for (k, v) in &world.dialogue_state.counters {
        hash_str(&mut h_gameplay, k);
        h_gameplay.update(v.to_le_bytes());
    }
    h_gameplay.update((world.active_sensor_pairs.len() as u64).to_le_bytes());
    for (a, b) in &world.active_sensor_pairs {
        hash_str(&mut h_gameplay, a);
        hash_str(&mut h_gameplay, b);
    }
    h_gameplay.update((world.player_fell_out.len() as u64).to_le_bytes());
    for id in &world.player_fell_out {
        hash_str(&mut h_gameplay, id);
    }
    h_gameplay.update(world.next_event_seq.to_le_bytes());
    h_gameplay.update(world.last_script_event_seq.to_le_bytes());
    h_gameplay.update((world.events.len() as u64).to_le_bytes());
    for ev in &world.events {
        h_gameplay.update(ev.seq.to_le_bytes());
        h_gameplay.update(ev.tick.to_le_bytes());
        hash_str(&mut h_gameplay, &ev.name);
        hash_opt_str(&mut h_gameplay, ev.source.as_deref());
        hash_opt_str(&mut h_gameplay, ev.target.as_deref());
        h_gameplay.update([u8::from(ev.targeted)]);
        hash_json_value(&mut h_gameplay, &ev.data);
    }

    let mut h_tx = Sha256::new();
    let mut h_physics = Sha256::new();
    let mut h_scripts = Sha256::new();
    let mut h_ai = Sha256::new();

    for (id, ent) in &world.entities {
        // Transforms summary
        hash_str(&mut h_tx, id);
        h_tx.update([u8::from(ent.alive), u8::from(ent.visible)]);
        hash_transform(&mut h_tx, &ent.transform);

        // Gameplay entity identity & flags
        hash_str(&mut h_gameplay, id);
        hash_str(&mut h_gameplay, &ent.name);
        hash_opt_str(&mut h_gameplay, ent.parent.as_deref());
        h_gameplay.update((ent.tags.len() as u64).to_le_bytes());
        for tag in &ent.tags {
            hash_str(&mut h_gameplay, tag);
        }
        h_gameplay.update([
            u8::from(ent.alive),
            u8::from(ent.visible),
            u8::from(ent.persistent),
        ]);

        // Physics entity state
        hash_str(&mut h_physics, id);
        hash_transform(&mut h_physics, &ent.transform);
        for v in ent.linear_velocity {
            hash_f32(&mut h_physics, v);
        }
        h_physics.update([u8::from(ent.grounded), u8::from(ent.collider_enabled)]);
        hash_opt_str(&mut h_physics, ent.ground_entity.as_deref());
        match ent.joint_enabled {
            Some(je) => h_physics.update([1, u8::from(je)]),
            None => h_physics.update([0]),
        }
        match ent.joint_motor_target {
            Some(mt) => {
                h_physics.update([1]);
                hash_f32(&mut h_physics, mt);
            }
            None => h_physics.update([0]),
        }
        hash_f32(&mut h_physics, ent.coyote_timer_s);
        hash_f32(&mut h_physics, ent.jump_buffer_timer_s);
        match &ent.vehicle_state {
            Some(vs) => {
                h_physics.update([1]);
                hash_f32(&mut h_physics, vs.throttle);
                hash_f32(&mut h_physics, vs.steer);
                hash_f32(&mut h_physics, vs.brake);
                hash_f32(&mut h_physics, vs.speed);
                h_physics.update(vs.grounded_wheels.to_le_bytes());
                h_physics.update((vs.wheel_compressions.len() as u64).to_le_bytes());
                for c in &vs.wheel_compressions {
                    hash_f32(&mut h_physics, *c);
                }
            }
            None => h_physics.update([0]),
        }
        match &ent.destructible_state {
            Some(ds) => {
                h_physics.update([1]);
                hash_f32(&mut h_physics, ds.hp);
                hash_f32(&mut h_physics, ds.max_hp);
                h_physics.update([u8::from(ds.broken)]);
            }
            None => h_physics.update([0]),
        }
        match ent.shard_ttl_s {
            Some(ttl) => {
                h_physics.update([1]);
                hash_f32(&mut h_physics, ttl);
            }
            None => h_physics.update([0]),
        }

        // Scripts & gameplay subsystems per entity
        hash_str(&mut h_scripts, id);
        h_scripts.update((ent.script_state.len() as u64).to_le_bytes());
        for (sk, sv) in &ent.script_state {
            hash_str(&mut h_scripts, sk);
            hash_json_value(&mut h_scripts, sv);
        }
        hash_opt_str(&mut h_scripts, ent.anim_clip.as_deref());
        hash_f32(&mut h_scripts, ent.anim_time);
        h_scripts.update([u8::from(ent.anim_playing)]);
        hash_opt_str(&mut h_scripts, ent.anim_prev_clip.as_deref());
        hash_f32(&mut h_scripts, ent.anim_prev_time);
        hash_f32(&mut h_scripts, ent.anim_blend_elapsed);
        hash_f32(&mut h_scripts, ent.anim_blend_duration);
        h_scripts.update([match ent.anim_loop_override {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        }]);
        h_scripts.update([match ent.anim_auto_override {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        }]);
        match ent.anim_speed_override {
            Some(sp) => {
                h_scripts.update([1]);
                hash_f32(&mut h_scripts, sp);
            }
            None => h_scripts.update([0]),
        }
        match &ent.anim_graph_state {
            Some(gs) => {
                h_scripts.update([1]);
                hash_str(&mut h_scripts, &gs.current_state);
                hash_f32(&mut h_scripts, gs.state_time_s);
                hash_opt_str(&mut h_scripts, gs.prev_state.as_deref());
                hash_f32(&mut h_scripts, gs.prev_time_s);
                hash_f32(&mut h_scripts, gs.crossfade_elapsed);
                hash_f32(&mut h_scripts, gs.crossfade_duration);
                hash_f32(&mut h_scripts, gs.last_norm_time);
                h_scripts.update((gs.params.len() as u64).to_le_bytes());
                for (pk, pv) in &gs.params {
                    hash_str(&mut h_scripts, pk);
                    match *pv {
                        zulvox_anim::AnimParamValue::Float(v) => {
                            h_scripts.update([0]);
                            hash_f32(&mut h_scripts, v);
                        }
                        zulvox_anim::AnimParamValue::Bool(b) => {
                            h_scripts.update([1, u8::from(b)]);
                        }
                    }
                }
            }
            None => h_scripts.update([0]),
        }
        h_scripts.update((ent.ik_overrides.len() as u64).to_le_bytes());
        for (ck, ov) in &ent.ik_overrides {
            hash_str(&mut h_scripts, ck);
            match ov.target {
                Some(t) => {
                    h_scripts.update([1]);
                    for c in t {
                        hash_f32(&mut h_scripts, c);
                    }
                }
                None => h_scripts.update([0]),
            }
            match ov.weight {
                Some(w) => {
                    h_scripts.update([1]);
                    hash_f32(&mut h_scripts, w);
                }
                None => h_scripts.update([0]),
            }
            h_scripts.update([match ov.enabled {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            }]);
        }
        match &ent.sequence_state {
            Some(seq) => {
                h_scripts.update([1]);
                hash_str(&mut h_scripts, &seq.sequence_id);
                hash_f32(&mut h_scripts, seq.time_s);
                h_scripts.update([u8::from(seq.playing), u8::from(seq.looped)]);
                hash_f32(&mut h_scripts, seq.speed);
                hash_f32(&mut h_scripts, seq.last_fired_time_s);
            }
            None => h_scripts.update([0]),
        }
        match &ent.hit_reaction {
            Some(hr) => {
                h_scripts.update([1]);
                for v in hr.impulse {
                    hash_f32(&mut h_scripts, v);
                }
                hash_f32(&mut h_scripts, hr.elapsed_s);
                hash_f32(&mut h_scripts, hr.duration_s);
            }
            None => h_scripts.update([0]),
        }
        match &ent.sprite_anim_state {
            Some(sa) => {
                h_scripts.update([1]);
                hash_str(&mut h_scripts, &sa.sheet_id);
                hash_str(&mut h_scripts, &sa.clip);
                h_scripts.update(sa.frame_index.to_le_bytes());
                h_scripts.update(sa.sheet_frame.to_le_bytes());
                hash_f32(&mut h_scripts, sa.elapsed_s);
                hash_f32(&mut h_scripts, sa.speed);
                h_scripts.update([u8::from(sa.playing), u8::from(sa.looped)]);
                h_scripts.update([match sa.flip_x_override {
                    None => 0,
                    Some(false) => 1,
                    Some(true) => 2,
                }]);
                for u in sa.uv_rect {
                    hash_f32(&mut h_scripts, u);
                }
            }
            None => h_scripts.update([0]),
        }
        match &ent.stats_state {
            Some(st) => {
                h_scripts.update([1]);
                hash_f32(&mut h_scripts, st.hp);
                hash_f32(&mut h_scripts, st.max_hp);
                hash_f32(&mut h_scripts, st.stamina);
                hash_f32(&mut h_scripts, st.max_stamina);
                hash_f32(&mut h_scripts, st.mana);
                hash_f32(&mut h_scripts, st.max_mana);
                hash_str(&mut h_scripts, &st.team);
                h_scripts.update((st.attributes.len() as u64).to_le_bytes());
                for (k, v) in &st.attributes {
                    hash_str(&mut h_scripts, k);
                    hash_f32(&mut h_scripts, *v);
                }
                h_scripts.update((st.active_effects.len() as u64).to_le_bytes());
                for eff in &st.active_effects {
                    hash_str(&mut h_scripts, &eff.id);
                    hash_str(&mut h_scripts, &eff.stat);
                    h_scripts.update([eff.op as u8]);
                    hash_f32(&mut h_scripts, eff.value);
                    hash_f32(&mut h_scripts, eff.remaining_s);
                    hash_f32(&mut h_scripts, eff.tick_accum_s);
                }
            }
            None => h_scripts.update([0]),
        }
        match &ent.combat_state {
            Some(cb) => {
                h_scripts.update([1]);
                hash_f32(&mut h_scripts, cb.i_frame_timer_s);
                h_scripts.update((cb.hit_dedupe.len() as u64).to_le_bytes());
                for hid in &cb.hit_dedupe {
                    hash_str(&mut h_scripts, hid);
                }
                h_scripts.update((cb.hit_dedupe_order.len() as u64).to_le_bytes());
                for hid in &cb.hit_dedupe_order {
                    hash_str(&mut h_scripts, hid);
                }
                if cb.attack_instance != 0 {
                    h_scripts.update([0xAC]);
                    h_scripts.update(cb.attack_instance.to_le_bytes());
                }
            }
            None => h_scripts.update([0]),
        }
        match &ent.inventory_state {
            Some(inv) => {
                h_scripts.update([1]);
                hash_str(&mut h_scripts, &inv.database);
                h_scripts.update(inv.capacity.to_le_bytes());
                h_scripts.update((inv.items.len() as u64).to_le_bytes());
                for stack in &inv.items {
                    hash_str(&mut h_scripts, &stack.item);
                    h_scripts.update(stack.count.to_le_bytes());
                }
                h_scripts.update((inv.equipped.len() as u64).to_le_bytes());
                for (slot, item) in &inv.equipped {
                    hash_str(&mut h_scripts, slot);
                    hash_str(&mut h_scripts, item);
                }
            }
            None => h_scripts.update([0]),
        }

        // AI per entity
        hash_str(&mut h_ai, id);
        match &ent.behavior_state {
            Some(bt) => {
                h_ai.update([1]);
                hash_str(&mut h_ai, &bt.tree_id);
                h_ai.update([u8::from(bt.enabled)]);
                h_ai.update(bt.tick_interval_ticks.to_le_bytes());
                hash_opt_str(&mut h_ai, bt.running_node.as_deref());
                hash_opt_str(&mut h_ai, bt.move_arrived_node.as_deref());
                h_ai.update((bt.blackboard.len() as u64).to_le_bytes());
                for (k, v) in &bt.blackboard {
                    hash_str(&mut h_ai, k);
                    match v {
                        zulvox_contract::BlackboardValue::Bool(b) => h_ai.update([0, u8::from(*b)]),
                        zulvox_contract::BlackboardValue::Float(f) => {
                            h_ai.update([1]);
                            hash_f32(&mut h_ai, *f);
                        }
                        zulvox_contract::BlackboardValue::Vec3(vv) => {
                            h_ai.update([2]);
                            for c in vv {
                                hash_f32(&mut h_ai, *c);
                            }
                        }
                        zulvox_contract::BlackboardValue::String(s) => {
                            h_ai.update([3]);
                            hash_str(&mut h_ai, s);
                        }
                    }
                }
                h_ai.update((bt.wait_timers.len() as u64).to_le_bytes());
                for (k, t) in &bt.wait_timers {
                    hash_str(&mut h_ai, k);
                    hash_f32(&mut h_ai, *t);
                }
                h_ai.update((bt.cooldown_until_s.len() as u64).to_le_bytes());
                for (k, t) in &bt.cooldown_until_s {
                    hash_str(&mut h_ai, k);
                    hash_f32(&mut h_ai, *t);
                }
                h_ai.update((bt.repeat_counts.len() as u64).to_le_bytes());
                for (k, c) in &bt.repeat_counts {
                    hash_str(&mut h_ai, k);
                    h_ai.update(c.to_le_bytes());
                }
            }
            None => h_ai.update([0]),
        }
    }

    // Physics world-level runtime maps & Rapier authoritative state
    h_physics.update((world.player_vertical_vel.len() as u64).to_le_bytes());
    for (id, &vy) in &world.player_vertical_vel {
        hash_str(&mut h_physics, id);
        hash_f32(&mut h_physics, vy);
    }
    h_physics.update((world.prev_kinematic_pos.len() as u64).to_le_bytes());
    for (id, pos) in &world.prev_kinematic_pos {
        hash_str(&mut h_physics, id);
        for c in pos {
            hash_f32(&mut h_physics, *c);
        }
    }
    h_physics.update((world.camera_orbit.len() as u64).to_le_bytes());
    for (id, orb) in &world.camera_orbit {
        hash_str(&mut h_physics, id);
        hash_f32(&mut h_physics, orb[0]);
        hash_f32(&mut h_physics, orb[1]);
    }
    let phys_bytes = world.physics.authoritative_bytes();
    h_physics.update((phys_bytes.len() as u64).to_le_bytes());
    h_physics.update(&phys_bytes);

    // Script world-level state & VFX
    h_scripts.update((world.script_initialized.len() as u64).to_le_bytes());
    for id in &world.script_initialized {
        hash_str(&mut h_scripts, id);
    }
    h_scripts.update((world.script_disabled_modules.len() as u64).to_le_bytes());
    for m in &world.script_disabled_modules {
        hash_str(&mut h_scripts, m);
    }
    h_scripts.update((world.script_rotated_entities.len() as u64).to_le_bytes());
    for id in &world.script_rotated_entities {
        hash_str(&mut h_scripts, id);
    }
    if !world.vfx.emitters().is_empty() || !world.vfx.trails().is_empty() {
        h_scripts.update([1]);
        hash_str(&mut h_scripts, &world.vfx.digest_hex());
    } else {
        h_scripts.update([0]);
    }

    // AI world-level nav_agent_states & prev_nav_obstacle_pos
    h_ai.update((world.nav_agent_states.len() as u64).to_le_bytes());
    for (id, ns) in &world.nav_agent_states {
        hash_str(&mut h_ai, id);
        h_ai.update((ns.waypoint_idx as u64).to_le_bytes());
        hash_f32(&mut h_ai, ns.wander_angle);
        h_ai.update(ns.repath_cooldown.to_le_bytes());
        h_ai.update((ns.cached_path.len() as u64).to_le_bytes());
        for pt in &ns.cached_path {
            for c in pt {
                hash_f32(&mut h_ai, *c);
            }
        }
        h_ai.update((ns.waypoint_index as u64).to_le_bytes());
        match ns.cached_goal {
            Some(g) => {
                h_ai.update([1]);
                for c in g {
                    hash_f32(&mut h_ai, c);
                }
            }
            None => h_ai.update([0]),
        }
        h_ai.update(ns.repath_cooldown_ticks.to_le_bytes());
        for c in ns.last_pos {
            hash_f32(&mut h_ai, c);
        }
        h_ai.update(ns.stuck_ticks.to_le_bytes());
        match ns.cached_mode {
            Some(m) => h_ai.update([1, m]),
            None => h_ai.update([0]),
        }
    }
    h_ai.update((world.prev_nav_obstacle_pos.len() as u64).to_le_bytes());
    for (id, pos) in &world.prev_nav_obstacle_pos {
        hash_str(&mut h_ai, id);
        for c in pos {
            hash_f32(&mut h_ai, *c);
        }
    }

    // 8. RNG
    let mut h_rng = Sha256::new();
    h_rng.update(world.seed.to_le_bytes());
    h_rng.update((world.script_rng_draws.len() as u64).to_le_bytes());
    for (stream, draws) in &world.script_rng_draws {
        hash_str(&mut h_rng, stream);
        h_rng.update(draws.to_le_bytes());
    }

    let clock_hex = finish_hex(h_clock);
    let input_hex = finish_hex(h_input);
    let scene_hex = finish_hex(h_scene);
    let gameplay_hex = finish_hex(h_gameplay);
    let physics_hex = finish_hex(h_physics);
    let scripts_hex = finish_hex(h_scripts);
    let ai_hex = finish_hex(h_ai);
    let rng_hex = finish_hex(h_rng);
    let transforms = finish_hex(h_tx);

    let mut h_all = Sha256::new();
    h_all.update(b"ZLVX_DIGEST_V2");
    h_all.update(world.seed.to_le_bytes());
    h_all.update(world.clock.tick.to_le_bytes());
    for sub in [
        &clock_hex,
        &input_hex,
        &scene_hex,
        &gameplay_hex,
        &physics_hex,
        &scripts_hex,
        &ai_hex,
        &rng_hex,
    ] {
        h_all.update(sub.as_bytes());
    }
    let overall = finish_hex(h_all);

    StateDigest {
        version: DigestVersion::V2,
        tick: world.clock.tick,
        overall,
        transforms,
        physics: physics_hex.clone(),
        goals: gameplay_hex.clone(),
        scripts: scripts_hex.clone(),
        subsystems: Some(SubsystemDigests {
            clock: clock_hex,
            input: input_hex,
            scene: scene_hex,
            gameplay: gameplay_hex,
            physics: physics_hex,
            scripts: scripts_hex,
            ai: ai_hex,
            rng: rng_hex,
        }),
    }
}
