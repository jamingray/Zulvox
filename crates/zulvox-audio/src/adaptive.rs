//! Beat/bar-quantized adaptive music stem crossfading controller (`v2.5.0`).

use std::collections::BTreeMap;

use zulvox_contract::AdaptiveStemSyncMode;

const MIN_STATE_CAPACITY: usize = 64;
const MIN_RESTART_CAPACITY: usize = 64;

/// Runtime stem entry managed by [`AdaptiveMusicController`].
#[derive(Debug, Clone, Default)]
pub struct AdaptiveStemState {
    pub name: String,
    pub voice_id: u64,
    pub states: BTreeMap<String, f32>,
    pub sync_mode: AdaptiveStemSyncMode,
    pub current_gain: f32,
    pub start_gain: f32,
    pub target_gain: f32,
}

/// Shared beat clock and beat-quantized crossfade envelope controller for adaptive music.
#[derive(Debug, Clone)]
pub struct AdaptiveMusicController {
    pub bpm: f32,
    pub beats_per_bar: u32,
    pub crossfade_beats: f32,
    pub volume: f32,
    pub active_state: String,
    pending_state_buf: String,
    has_pending_state: bool,
    pub beat_pos: f64,
    pub persistent: bool,
    transition_elapsed_beats: f64,
    transitioning: bool,
    pub stems: Vec<AdaptiveStemState>,
    pending_restarts: Vec<u64>,
}

impl AdaptiveMusicController {
    pub fn new(
        bpm: f32,
        beats_per_bar: u32,
        crossfade_beats: f32,
        volume: f32,
        initial_state: String,
        stems: Vec<AdaptiveStemState>,
    ) -> Self {
        let max_state_len = stems
            .iter()
            .flat_map(|s| s.states.keys().map(String::len))
            .chain(std::iter::once(initial_state.len()))
            .max()
            .unwrap_or(0)
            .max(MIN_STATE_CAPACITY);

        let mut active_state = String::with_capacity(max_state_len);
        active_state.push_str(&initial_state);

        let restart_cap = stems.len().max(MIN_RESTART_CAPACITY);
        let mut ctrl = Self {
            bpm: bpm.clamp(20.0, 300.0),
            beats_per_bar: beats_per_bar.clamp(1, 16),
            crossfade_beats: crossfade_beats.max(0.0),
            volume: volume.clamp(0.0, 1.0),
            active_state,
            pending_state_buf: String::with_capacity(max_state_len),
            has_pending_state: false,
            beat_pos: 0.0,
            persistent: false,
            transition_elapsed_beats: 0.0,
            transitioning: false,
            stems,
            pending_restarts: Vec::with_capacity(restart_cap),
        };
        apply_targets_for(
            &ctrl.active_state,
            &mut ctrl.stems,
            &mut ctrl.pending_restarts,
            true,
        );
        ctrl.pending_restarts.clear();
        ctrl
    }

    pub fn with_persistent(mut self, persistent: bool) -> Self {
        self.persistent = persistent;
        self
    }

    /// Returns the currently queued pending state name, if any.
    pub fn pending_state(&self) -> Option<&str> {
        if self.has_pending_state {
            Some(self.pending_state_buf.as_str())
        } else {
            None
        }
    }

    /// Requests a state transition quantized to the next beat boundary (or immediate when `crossfade_beats == 0`).
    /// Performs zero heap allocations when `next_state.len()` fits within preallocated state capacity.
    pub fn request_state(&mut self, next_state: &str) {
        if self.active_state == next_state && !self.has_pending_state {
            return;
        }
        if self.crossfade_beats <= 1e-4 {
            self.active_state.clear();
            self.active_state.push_str(next_state);
            self.has_pending_state = false;
            self.pending_state_buf.clear();
            self.transitioning = false;
            apply_targets_for(
                &self.active_state,
                &mut self.stems,
                &mut self.pending_restarts,
                true,
            );
        } else {
            self.pending_state_buf.clear();
            self.pending_state_buf.push_str(next_state);
            self.has_pending_state = true;
        }
    }

    /// Queues a manual restart for `stem_name` on the next rendered block.
    pub fn restart_stem(&mut self, stem_name: &str) -> bool {
        if let Some(stem) = self.stems.iter().find(|s| s.name == stem_name) {
            if !self.pending_restarts.contains(&stem.voice_id) {
                self.pending_restarts.push(stem.voice_id);
            }
            true
        } else {
            false
        }
    }

    pub fn voice_id_for_stem(&self, stem_name: &str) -> Option<u64> {
        self.stems
            .iter()
            .find(|s| s.name == stem_name)
            .map(|s| s.voice_id)
    }

    /// Drains queued restart voice IDs into caller-provided `out` without allocating
    /// when `out` has sufficient preallocated capacity.
    pub fn drain_pending_restarts_into(&mut self, out: &mut Vec<u64>) {
        out.clear();
        out.extend_from_slice(&self.pending_restarts);
        self.pending_restarts.clear();
    }

    pub fn drain_pending_restarts(&mut self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.pending_restarts.len());
        self.drain_pending_restarts_into(&mut out);
        out
    }

    /// Advances the beat clock by `frames` at `sample_rate` and updates every stem's gain
    /// without heap allocations or deallocations.
    pub fn advance(&mut self, frames: usize, sample_rate: u32) {
        let dt_s = frames as f64 / sample_rate.max(1) as f64;
        let beats_dt = dt_s * (f64::from(self.bpm) / 60.0);
        let prev_beat_floor = self.beat_pos.floor();
        self.beat_pos += beats_dt;

        if self.beat_pos.floor() > prev_beat_floor && self.has_pending_state {
            self.active_state.clear();
            self.active_state.push_str(&self.pending_state_buf);
            self.has_pending_state = false;
            self.pending_state_buf.clear();
            apply_targets_for(
                &self.active_state,
                &mut self.stems,
                &mut self.pending_restarts,
                false,
            );
            self.transition_elapsed_beats = 0.0;
            self.transitioning = true;
        }

        if self.transitioning {
            self.transition_elapsed_beats += beats_dt;
            let dur = f64::from(self.crossfade_beats.max(1e-4));
            let t = (self.transition_elapsed_beats / dur).clamp(0.0, 1.0) as f32;
            // Smooth equal-power-ish cosine interpolation.
            let w = 0.5 - 0.5 * (t * std::f32::consts::PI).cos();
            for stem in &mut self.stems {
                stem.current_gain = stem.start_gain + (stem.target_gain - stem.start_gain) * w;
            }
            if t >= 1.0 {
                self.transitioning = false;
            }
        }
    }

    pub fn stem_gain_for_voice(&self, voice_id: u64) -> Option<f32> {
        self.stems
            .iter()
            .find(|s| s.voice_id == voice_id)
            .map(|s| s.current_gain * self.volume)
    }
}

fn apply_targets_for(
    state_name: &str,
    stems: &mut [AdaptiveStemState],
    pending_restarts: &mut Vec<u64>,
    snap: bool,
) {
    for stem in stems {
        let tgt = stem
            .states
            .get(state_name)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        if stem.sync_mode == AdaptiveStemSyncMode::RestartOnActive
            && stem.current_gain <= 1e-4
            && tgt > 1e-4
            && !pending_restarts.contains(&stem.voice_id)
        {
            pending_restarts.push(stem.voice_id);
        }
        stem.start_gain = stem.current_gain;
        stem.target_gain = tgt;
        if snap {
            stem.current_gain = tgt;
            stem.start_gain = tgt;
        }
    }
}
