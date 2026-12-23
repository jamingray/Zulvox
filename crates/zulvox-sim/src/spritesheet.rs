//! Deterministic 2D sprite sheet flipbook state machine (`v3.1.0`, `GAP-2D1`).

use serde::{Deserialize, Serialize};
use zulvox_contract::{SpriteAnimatorComponent, SpriteSheetDocument, canonical_zero_f32};

/// Runtime playback state for an entity carrying a `spriteAnimator` component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpriteAnimRuntimeState {
    pub sheet_id: String,
    pub clip: String,
    /// Index into `clip.frames`.
    pub frame_index: u32,
    /// Actual frame index inside [`SpriteSheetDocument`].
    pub sheet_frame: u32,
    pub elapsed_s: f32,
    pub speed: f32,
    pub playing: bool,
    pub looped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flip_x_override: Option<bool>,
    /// Normalized UV rect `[u0, v0, u1, v1]` in `0..=1`.
    pub uv_rect: [f32; 4],
}

/// Deterministic event emitted when a sprite sheet clip enters a marked frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FiredSpriteAnimEvent {
    pub event: String,
    pub frame: u32,
    pub data: Option<serde_json::Value>,
}

fn canonical_uv(uv: [f32; 4]) -> [f32; 4] {
    [
        canonical_zero_f32(if uv[0].is_finite() { uv[0] } else { 0.0 }),
        canonical_zero_f32(if uv[1].is_finite() { uv[1] } else { 0.0 }),
        canonical_zero_f32(if uv[2].is_finite() { uv[2] } else { 1.0 }),
        canonical_zero_f32(if uv[3].is_finite() { uv[3] } else { 1.0 }),
    ]
}

/// Builds the initial runtime state for a `spriteAnimator` component.
pub fn init_sprite_anim_state(
    comp: &SpriteAnimatorComponent,
    doc: Option<&SpriteSheetDocument>,
) -> SpriteAnimRuntimeState {
    let mut state = SpriteAnimRuntimeState {
        sheet_id: comp.sheet.clone(),
        clip: comp.clip.clone(),
        frame_index: 0,
        sheet_frame: 0,
        elapsed_s: 0.0,
        speed: 1.0,
        playing: comp.playing,
        looped: comp.looped,
        flip_x_override: None,
        uv_rect: [0.0, 0.0, 1.0, 1.0],
    };
    if let Some(sheet) = doc {
        let chosen = sheet
            .clips
            .iter()
            .find(|c| c.name == comp.clip)
            .or_else(|| sheet.clips.first());
        if let Some(clip) = chosen {
            state.clip = clip.name.clone();
            if let Some(&sf) = clip.frames.first() {
                state.sheet_frame = sf;
                if let Some(uv) = sheet.frame_uv_rect(sf) {
                    state.uv_rect = canonical_uv(uv);
                }
            }
        } else if let Some(uv) = sheet.frame_uv_rect(0) {
            state.uv_rect = canonical_uv(uv);
        }
    }
    state
}

/// Resolves the effective normalized UV rect and `flip_x` flag for rendering.
pub fn resolve_sprite_uv_and_flip(
    state: &SpriteAnimRuntimeState,
    base_flip_x: bool,
) -> ([f32; 4], bool) {
    (
        canonical_uv(state.uv_rect),
        state.flip_x_override.unwrap_or(base_flip_x),
    )
}

fn emit_frame_events(
    clip: &zulvox_contract::SpriteAnimClip,
    frame_idx: u32,
    out: &mut Vec<FiredSpriteAnimEvent>,
) {
    for ev in &clip.events {
        if ev.frame == frame_idx {
            out.push(FiredSpriteAnimEvent {
                event: ev.event.clone(),
                frame: ev.frame,
                data: ev.data.clone(),
            });
        }
    }
}

/// Advances a `spriteAnimator` state deterministically by `dt` seconds.
pub fn step_sprite_animator(
    state: &mut SpriteAnimRuntimeState,
    comp: &SpriteAnimatorComponent,
    doc: &SpriteSheetDocument,
    dt: f32,
    velocity: [f32; 3],
    grounded: bool,
) -> Vec<FiredSpriteAnimEvent> {
    let mut fired = Vec::new();
    if comp.flip_x_from_velocity {
        if velocity[0] > 0.05 {
            state.flip_x_override = Some(false);
        } else if velocity[0] < -0.05 {
            state.flip_x_override = Some(true);
        }
    }

    if comp.auto_locomotion {
        let desired = if !grounded {
            comp.jump_clip.as_deref()
        } else if velocity[0].abs() > 0.1 || velocity[1].abs() > 0.1 {
            comp.walk_clip.as_deref()
        } else {
            comp.idle_clip.as_deref()
        };
        if let Some(target_name) = desired
            && target_name != state.clip
            && doc.clips.iter().any(|c| c.name == target_name)
        {
            state.clip = target_name.to_string();
            state.frame_index = 0;
            state.elapsed_s = 0.0;
            state.playing = true;
            if let Some(c) = doc.clips.iter().find(|c| c.name == state.clip) {
                emit_frame_events(c, 0, &mut fired);
            }
        }
    }

    let Some(clip) = doc
        .clips
        .iter()
        .find(|c| c.name == state.clip)
        .or_else(|| doc.clips.first())
    else {
        return fired;
    };
    if clip.frames.is_empty() {
        return fired;
    }

    let frame_count = clip.frames.len() as u32;
    if state.frame_index >= frame_count {
        state.frame_index = 0;
    }

    if state.playing {
        let fps = if clip.fps.is_finite() {
            clip.fps.max(0.001)
        } else {
            8.0
        };
        let frame_dur = 1.0 / fps;
        let mult = (state.speed * comp.speed).max(0.0);
        let eff_dt = if dt.is_finite() && mult.is_finite() {
            (dt * mult).max(0.0)
        } else {
            0.0
        };
        state.elapsed_s += eff_dt;
        let should_loop = state.looped && clip.looped;

        // Bound iterations per tick so extreme speed values cannot spin indefinitely.
        let mut steps = 0u32;
        while state.elapsed_s + 1e-6 >= frame_dur && steps < 64 {
            steps += 1;
            state.elapsed_s = (state.elapsed_s - frame_dur).max(0.0);
            let next_idx = state.frame_index + 1;
            if next_idx < frame_count {
                state.frame_index = next_idx;
                emit_frame_events(clip, state.frame_index, &mut fired);
            } else if should_loop {
                state.frame_index = 0;
                emit_frame_events(clip, 0, &mut fired);
            } else {
                state.frame_index = frame_count - 1;
                state.elapsed_s = 0.0;
                state.playing = false;
                break;
            }
        }
    }

    state.elapsed_s = canonical_zero_f32(if state.elapsed_s.is_finite() {
        state.elapsed_s.max(0.0)
    } else {
        0.0
    });
    if let Some(&sf) = clip.frames.get(state.frame_index as usize) {
        state.sheet_frame = sf;
        if let Some(uv) = doc.frame_uv_rect(sf) {
            state.uv_rect = canonical_uv(uv);
        }
    }
    fired
}
