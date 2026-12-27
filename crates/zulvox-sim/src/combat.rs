//! Deterministic RPG stats, status effects, and hitbox/hurtbox combat helpers (`v3.2.0`, `GAP-RPG1`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    CombatBoxShape, HitboxComponent, HurtboxComponent, StatsComponent, StatusEffectOp,
    StatusEffectSpec,
};

/// Active timed status effect running on an entity's [`StatsRuntimeState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveStatusEffect {
    pub id: String,
    pub stat: String,
    pub op: StatusEffectOp,
    pub value: f32,
    pub remaining_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_interval_s: Option<f32>,
    #[serde(default)]
    pub tick_accum_s: f32,
}

impl From<&StatusEffectSpec> for ActiveStatusEffect {
    fn from(spec: &StatusEffectSpec) -> Self {
        Self {
            id: spec.id.clone(),
            stat: spec.stat.clone(),
            op: spec.op,
            value: spec.value,
            remaining_s: spec.duration_s.max(0.0),
            tick_interval_s: spec.tick_interval_s,
            tick_accum_s: 0.0,
        }
    }
}

/// Snapshotted runtime stats & timed status effects (hashed under `StateDigest` tag `0xA9`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StatsRuntimeState {
    pub hp: f32,
    pub max_hp: f32,
    pub stamina: f32,
    pub max_stamina: f32,
    pub mana: f32,
    pub max_mana: f32,
    pub team: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_effects: Vec<ActiveStatusEffect>,
    pub destroy_on_zero_hp: bool,
    pub hit_reaction_strength: f32,
    pub camera_shake_on_hit: f32,
}

impl StatsRuntimeState {
    pub fn from_component(c: &StatsComponent) -> Self {
        Self {
            hp: c.hp.clamp(0.0, c.max_hp.max(c.hp).max(0.0)),
            max_hp: c.max_hp.max(0.0),
            stamina: c.stamina.clamp(0.0, c.max_stamina.max(c.stamina).max(0.0)),
            max_stamina: c.max_stamina.max(0.0),
            mana: c.mana.clamp(0.0, c.max_mana.max(c.mana).max(0.0)),
            max_mana: c.max_mana.max(0.0),
            team: c.team.clone(),
            attributes: c.attributes.clone(),
            active_effects: c
                .active_effects
                .iter()
                .map(ActiveStatusEffect::from)
                .collect(),
            destroy_on_zero_hp: c.destroy_on_zero_hp,
            hit_reaction_strength: c.hit_reaction_strength.max(0.0),
            camera_shake_on_hit: c.camera_shake_on_hit.max(0.0),
        }
    }

    pub fn effective_stat(&self, key: &str, equipment_bonus: f32) -> f32 {
        let base = match key {
            "hp" => self.hp,
            "maxHp" => self.max_hp,
            "stamina" => self.stamina,
            "maxStamina" => self.max_stamina,
            "mana" => self.mana,
            "maxMana" => self.max_mana,
            other => self.attributes.get(other).copied().unwrap_or(0.0),
        };
        let mut add = equipment_bonus;
        let mut mul = 1.0f32;
        for eff in &self.active_effects {
            if eff.stat != key {
                continue;
            }
            match eff.op {
                StatusEffectOp::Add => add += eff.value,
                StatusEffectOp::Multiply => mul *= eff.value,
                StatusEffectOp::Dot | StatusEffectOp::Regen => {}
            }
        }
        ((base + add) * mul).max(0.0)
    }

    pub fn apply_effect(&mut self, spec: &StatusEffectSpec) {
        if let Some(existing) = self.active_effects.iter_mut().find(|e| e.id == spec.id) {
            existing.stat = spec.stat.clone();
            existing.op = spec.op;
            existing.value = spec.value;
            existing.remaining_s = spec.duration_s.max(0.0);
            existing.tick_interval_s = spec.tick_interval_s;
        } else {
            self.active_effects.push(ActiveStatusEffect::from(spec));
        }
    }

    /// Advances timed status effects and applies `Dot`/`Regen` ticks. Returns `(hp_delta, died)`.
    ///
    /// Both continuous (`tick_interval_s == None`) and discrete (`tick_interval_s == Some(interval)`)
    /// periodic effects clip against `active_dt = dt.min(remaining_s.max(0.0))` so expiring effects
    /// are pro-rated to their active fraction of the tick rather than applying full-tick deltas.
    pub fn step_effects(&mut self, dt: f32) -> (f32, bool) {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let mut hp_delta = 0.0f32;
        let mut pending: Vec<(String, f32)> = Vec::new();
        for eff in &mut self.active_effects {
            let active_dt = dt.min(eff.remaining_s.max(0.0));
            eff.remaining_s -= dt;
            if matches!(eff.op, StatusEffectOp::Dot | StatusEffectOp::Regen) && active_dt > 0.0 {
                let sign = if eff.op == StatusEffectOp::Dot {
                    -1.0
                } else {
                    1.0
                };
                let value = if eff.value.is_finite() {
                    eff.value
                } else {
                    0.0
                };
                if let Some(interval) = eff.tick_interval_s
                    && interval > 1e-4
                {
                    eff.tick_accum_s += active_dt;
                    while eff.tick_accum_s >= interval {
                        eff.tick_accum_s -= interval;
                        pending.push((eff.stat.clone(), sign * value));
                    }
                } else {
                    pending.push((eff.stat.clone(), sign * value * active_dt));
                }
            }
        }
        self.active_effects.retain(|e| e.remaining_s > 0.0);
        for (stat, delta) in pending {
            apply_periodic_stat(self, &stat, delta, &mut hp_delta);
        }
        let died = self.hp <= 0.0;
        (hp_delta, died)
    }
}

fn apply_periodic_stat(st: &mut StatsRuntimeState, stat: &str, delta: f32, hp_delta: &mut f32) {
    match stat {
        "hp" => {
            let prev = st.hp;
            st.hp = (st.hp + delta).clamp(0.0, st.max_hp.max(0.0));
            *hp_delta += st.hp - prev;
        }
        "stamina" => {
            st.stamina = (st.stamina + delta).clamp(0.0, st.max_stamina.max(0.0));
        }
        "mana" => {
            st.mana = (st.mana + delta).clamp(0.0, st.max_mana.max(0.0));
        }
        other => {
            let entry = st.attributes.entry(other.to_string()).or_insert(0.0);
            *entry += delta;
        }
    }
}

/// Maximum number of deduplicated hit IDs retained per entity (`SIM3`).
pub const MAX_HIT_DEDUPE_PER_ENTITY: usize = 64;

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

/// Per-entity combat runtime state tracking i-frames, attack-cycle counter, and per-hit-ID deduplication (`0xA9`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CombatRuntimeState {
    #[serde(default)]
    pub i_frame_timer_s: f32,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub attack_instance: u64,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub hit_dedupe: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "VecDeque::is_empty")]
    pub hit_dedupe_order: VecDeque<String>,
}

impl CombatRuntimeState {
    /// Advances `attack_instance` for a new attack swing / hitbox activation cycle.
    ///
    /// Wraps from `u64::MAX` directly to `1` so an active attack never uses `0`.
    pub fn begin_attack(&mut self) -> u64 {
        self.attack_instance = self.attack_instance.checked_add(1).unwrap_or(1);
        self.attack_instance
    }

    /// Formats the canonical hit-dedupe key `"{attacker_id}#{attack_instance}:{hit_id}"`.
    pub fn canonical_hit_key(
        attacker_id: &str,
        attack_instance: u64,
        raw_hit_id: Option<&str>,
    ) -> String {
        let hit_id = match raw_hit_id {
            Some(h) if !h.is_empty() => h,
            _ => "default",
        };
        format!("{attacker_id}#{attack_instance}:{hit_id}")
    }

    /// Records a scoped hit using [`Self::canonical_hit_key`] inside the bounded FIFO dedupe ring.
    pub fn record_scoped_hit(
        &mut self,
        attacker_id: &str,
        attack_instance: u64,
        raw_hit_id: Option<&str>,
    ) -> bool {
        let key = Self::canonical_hit_key(attacker_id, attack_instance, raw_hit_id);
        self.record_hit(&key)
    }

    /// Records `hit_id` if unseen, evicting the oldest entry once `MAX_HIT_DEDUPE_PER_ENTITY` is reached.
    ///
    /// Returns `true` when `hit_id` was newly recorded, or `false` if it was already present.
    pub fn record_hit(&mut self, hit_id: &str) -> bool {
        if self.hit_dedupe.contains(hit_id) {
            return false;
        }
        while self.hit_dedupe_order.len() >= MAX_HIT_DEDUPE_PER_ENTITY {
            if let Some(oldest) = self.hit_dedupe_order.pop_front() {
                self.hit_dedupe.remove(&oldest);
            }
        }
        while self.hit_dedupe.len() >= MAX_HIT_DEDUPE_PER_ENTITY {
            let _ = self.hit_dedupe.pop_first();
        }
        let owned = hit_id.to_string();
        self.hit_dedupe_order.push_back(owned.clone());
        self.hit_dedupe.insert(owned);
        true
    }

    /// Clears both the hit-dedupe lookup set and its insertion-order eviction queue.
    pub fn clear_hit_dedupe(&mut self) {
        self.hit_dedupe.clear();
        self.hit_dedupe_order.clear();
    }
}

/// Returns `true` when `attacker_team` is permitted to hit `defender_team` and layers match.
pub fn can_hit(hb: &HitboxComponent, hurt: &HurtboxComponent) -> bool {
    if !hb.active || !hurt.enabled {
        return false;
    }
    if hb.mask & hurt.layer == 0 {
        return false;
    }
    if hb.team != "neutral" && hurt.team != "neutral" && hb.team == hurt.team {
        return false;
    }
    true
}

/// Conservative deterministic overlap test between a hitbox and hurtbox in world space.
pub fn combat_volumes_overlap(
    a_pos: [f32; 3],
    a_shape: CombatBoxShape,
    a_extents: [f32; 3],
    a_radius: f32,
    a_offset: [f32; 3],
    b_pos: [f32; 3],
    b_shape: CombatBoxShape,
    b_extents: [f32; 3],
    b_radius: f32,
    b_offset: [f32; 3],
) -> bool {
    let ac = [
        a_pos[0] + a_offset[0],
        a_pos[1] + a_offset[1],
        a_pos[2] + a_offset[2],
    ];
    let bc = [
        b_pos[0] + b_offset[0],
        b_pos[1] + b_offset[1],
        b_pos[2] + b_offset[2],
    ];
    match (a_shape, b_shape) {
        (CombatBoxShape::Sphere, CombatBoxShape::Sphere) => {
            let dx = ac[0] - bc[0];
            let dy = ac[1] - bc[1];
            let dz = ac[2] - bc[2];
            let r = a_radius + b_radius;
            dx * dx + dy * dy + dz * dz <= r * r
        }
        (CombatBoxShape::Box, CombatBoxShape::Box) => {
            (ac[0] - bc[0]).abs() <= a_extents[0] + b_extents[0]
                && (ac[1] - bc[1]).abs() <= a_extents[1] + b_extents[1]
                && (ac[2] - bc[2]).abs() <= a_extents[2] + b_extents[2]
        }
        (CombatBoxShape::Sphere, CombatBoxShape::Box) => {
            sphere_aabb_overlap(ac, a_radius, bc, b_extents)
        }
        (CombatBoxShape::Box, CombatBoxShape::Sphere) => {
            sphere_aabb_overlap(bc, b_radius, ac, a_extents)
        }
    }
}

fn sphere_aabb_overlap(sc: [f32; 3], r: f32, bc: [f32; 3], be: [f32; 3]) -> bool {
    let mut dist_sq = 0.0f32;
    for i in 0..3 {
        let clamped = sc[i].clamp(bc[i] - be[i], bc[i] + be[i]);
        let d = sc[i] - clamped;
        dist_sq += d * d;
    }
    dist_sq <= r * r
}
