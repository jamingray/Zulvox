//! Deterministic timeline sequencer evaluator (`*.seq.json`, `v2.4.0`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    SequenceDocument, SequenceEasing, SequenceKeyframe, SequenceTrack, canonical_zero_f32,
};

/// Deterministic runtime cursor state for an entity carrying a `SequencerComponent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SequenceRuntimeState {
    pub sequence_id: String,
    pub time_s: f32,
    pub playing: bool,
    pub looped: bool,
    pub speed: f32,
    pub last_fired_time_s: f32,
}

impl SequenceRuntimeState {
    pub fn new(
        sequence_id: String,
        start_time_s: f32,
        playing: bool,
        looped: bool,
        speed: f32,
    ) -> Self {
        let t = if start_time_s.is_finite() {
            start_time_s.max(0.0)
        } else {
            0.0
        };
        Self {
            sequence_id,
            time_s: t,
            playing,
            looped,
            speed: if speed.is_finite() {
                speed.max(0.0)
            } else {
                1.0
            },
            last_fired_time_s: -1.0,
        }
    }
}

/// Sampled property delta to apply to a scene entity on a tick.
#[derive(Debug, Clone, PartialEq)]
pub enum SequenceSample {
    Vec3([f32; 3]),
    Quat([f32; 4]),
    Float(f32),
    Bool(bool),
}

/// Event marker fired during a sequence tick.
#[derive(Debug, Clone, PartialEq)]
pub struct FiredSequenceEvent {
    pub name: String,
    pub target_entity: Option<String>,
    pub data: Option<serde_json::Value>,
}

fn ease_t(t: f32, easing: SequenceEasing) -> f32 {
    let u = t.clamp(0.0, 1.0);
    match easing {
        SequenceEasing::Linear => u,
        SequenceEasing::Step => 0.0,
        SequenceEasing::EaseIn => u * u,
        SequenceEasing::EaseOut => 1.0 - (1.0 - u) * (1.0 - u),
        SequenceEasing::EaseInOut => {
            if u < 0.5 {
                2.0 * u * u
            } else {
                1.0 - (-2.0 * u + 2.0).powi(2) * 0.5
            }
        }
    }
}

fn quat_norm(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len <= 1e-6 || !len.is_finite() {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    }
}

fn quat_slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let a = quat_norm(a);
    let mut b = quat_norm(b);
    let mut dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if dot < 0.0 {
        dot = -dot;
        b = [-b[0], -b[1], -b[2], -b[3]];
    }
    let out = if dot > 0.9995 {
        quat_norm([
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ])
    } else {
        let theta_0 = dot.clamp(-1.0, 1.0).acos();
        let theta = theta_0 * t;
        let sin_theta = theta.sin();
        let sin_theta_0 = theta_0.sin().max(1e-6);
        let s0 = theta.cos() - dot * sin_theta / sin_theta_0;
        let s1 = sin_theta / sin_theta_0;
        quat_norm([
            a[0] * s0 + b[0] * s1,
            a[1] * s0 + b[1] * s1,
            a[2] * s0 + b[2] * s1,
            a[3] * s0 + b[3] * s1,
        ])
    };
    [
        canonical_zero_f32(out[0]),
        canonical_zero_f32(out[1]),
        canonical_zero_f32(out[2]),
        canonical_zero_f32(out[3]),
    ]
}

fn find_bracket(
    kfs: &[SequenceKeyframe],
    t: f32,
) -> Option<(&SequenceKeyframe, &SequenceKeyframe, f32)> {
    if kfs.is_empty() {
        return None;
    }
    if t <= kfs[0].time_s || kfs.len() == 1 {
        return Some((&kfs[0], &kfs[0], 0.0));
    }
    let last = kfs.last()?;
    if t >= last.time_s {
        return Some((last, last, 0.0));
    }
    for win in kfs.windows(2) {
        let (a, b) = (&win[0], &win[1]);
        if t >= a.time_s && t <= b.time_s {
            let span = (b.time_s - a.time_s).max(1e-6);
            let alpha = ease_t((t - a.time_s) / span, a.easing);
            return Some((a, b, alpha));
        }
    }
    Some((last, last, 0.0))
}

/// Evaluates a single [`SequenceTrack`] at timeline cursor `time_s`.
pub fn evaluate_sequence_track(track: &SequenceTrack, time_s: f32) -> Option<SequenceSample> {
    let (a, b, alpha) = find_bracket(&track.keyframes, time_s)?;
    match track.property.as_str() {
        "position" | "scale" => {
            let va = a.vec3?;
            let vb = b.vec3.unwrap_or(va);
            Some(SequenceSample::Vec3([
                canonical_zero_f32(va[0] + (vb[0] - va[0]) * alpha),
                canonical_zero_f32(va[1] + (vb[1] - va[1]) * alpha),
                canonical_zero_f32(va[2] + (vb[2] - va[2]) * alpha),
            ]))
        }
        "rotation" => {
            let qa = a.quat?;
            let qb = b.quat.unwrap_or(qa);
            Some(SequenceSample::Quat(quat_slerp(qa, qb, alpha)))
        }
        "fov" | "splineProgress" => {
            let fa = a.float?;
            let fb = b.float.unwrap_or(fa);
            Some(SequenceSample::Float(canonical_zero_f32(
                fa + (fb - fa) * alpha,
            )))
        }
        "visible" => {
            let v = if alpha >= 1.0 {
                b.bool_value.or(a.bool_value)?
            } else {
                a.bool_value?
            };
            Some(SequenceSample::Bool(v))
        }
        _ => None,
    }
}

/// Advances a [`SequenceRuntimeState`] by `dt`, returning fired event markers and sampled track values.
pub fn step_sequence(
    state: &mut SequenceRuntimeState,
    doc: &SequenceDocument,
    dt: f32,
) -> (
    Vec<(String, String, SequenceSample)>,
    Vec<FiredSequenceEvent>,
) {
    let mut fired = Vec::new();
    let mut samples = Vec::new();
    if !state.playing || !doc.duration_s.is_finite() || doc.duration_s <= 0.0 {
        return (samples, fired);
    }

    let prev_t = state.time_s;
    let raw_next = prev_t + dt.max(0.0) * state.speed.max(0.0);
    let dur = doc.duration_s;

    let wrapped = state.looped && raw_next >= dur;
    let next_t = if state.looped {
        raw_next.rem_euclid(dur)
    } else if raw_next >= dur {
        state.playing = false;
        dur
    } else {
        raw_next
    };

    for ev in &doc.events {
        let hit = if state.last_fired_time_s < 0.0 && prev_t == 0.0 && ev.time_s <= 1e-6 {
            true
        } else if wrapped {
            ev.time_s > prev_t || ev.time_s <= next_t
        } else {
            ev.time_s > prev_t && ev.time_s <= next_t
        };
        if hit {
            fired.push(FiredSequenceEvent {
                name: ev.name.clone(),
                target_entity: ev.target_entity.clone(),
                data: ev.data.clone(),
            });
        }
    }

    state.time_s = canonical_zero_f32(next_t);
    state.last_fired_time_s = state.time_s;

    for track in &doc.tracks {
        if let Some(sample) = evaluate_sequence_track(track, state.time_s) {
            samples.push((track.target_entity.clone(), track.property.clone(), sample));
        }
    }

    (samples, fired)
}

/// Evaluates all tracks at the current cursor without advancing time (used after seek/restore).
pub fn sample_sequence_at(
    doc: &SequenceDocument,
    time_s: f32,
) -> Vec<(String, String, SequenceSample)> {
    let mut out = Vec::with_capacity(doc.tracks.len());
    for track in &doc.tracks {
        if let Some(sample) = evaluate_sequence_track(track, time_s) {
            out.push((track.target_entity.clone(), track.property.clone(), sample));
        }
    }
    out
}

/// Helper keeping unused imports avoided when downstream crates serialize maps.
pub fn _marker(_m: &BTreeMap<String, SequenceDocument>) {}
