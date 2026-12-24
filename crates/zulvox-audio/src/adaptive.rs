//! Beat/bar-quantized adaptive music stem crossfading controller (`v2.5.0`).

use std::collections::BTreeMap;

use zulvox_contract::AdaptiveStemSyncMode;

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
    pub pending_state: Option<String>,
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
        let mut ctrl = Self {
            bpm: bpm.clamp(20.0, 300.0),
            beats_per_bar: beats_per_bar.clamp(1, 16),
            crossfade_beats: crossfade_beats.max(0.0),
            volume: volume.clamp(0.0, 1.0),
            active_state: initial_state.clone(),
            pending_state: None,
            beat_pos: 0.0,
            persistent: false,
            transition_elapsed_beats: 0.0,
            transitioning: false,
            stems,
            pending_restarts: Vec::new(),
        };
        ctrl.apply_targets(&initial_state, true);
        ctrl.pending_restarts.clear();
        ctrl
    }

    pub fn with_persistent(mut self, persistent: bool) -> Self {
        self.persistent = persistent;
        self
    }

    /// Requests a state transition quantized to the next beat boundary (or immediate when `crossfade_beats == 0`).
    pub fn request_state(&mut self, next_state: &str) {
        if self.active_state == next_state && self.pending_state.is_none() {
            return;
        }
        if self.crossfade_beats <= 1e-4 {
            self.active_state = next_state.to_string();
            self.pending_state = None;
            self.transitioning = false;
            self.apply_targets(next_state, true);
        } else {
            self.pending_state = Some(next_state.to_string());
        }
    }

    fn apply_targets(&mut self, state_name: &str, snap: bool) {
        for stem in &mut self.stems {
            let tgt = stem
                .states
                .get(state_name)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            if stem.sync_mode == AdaptiveStemSyncMode::RestartOnActive
                && stem.current_gain <= 1e-4
                && tgt > 1e-4
                && !self.pending_restarts.contains(&stem.voice_id)
            {
                self.pending_restarts.push(stem.voice_id);
            }
            stem.start_gain = stem.current_gain;
            stem.target_gain = tgt;
            if snap {
                stem.current_gain = tgt;
                stem.start_gain = tgt;
            }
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

    pub fn drain_pending_restarts(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_restarts)
    }

    /// Advances the beat clock by `frames` at `sample_rate` and updates every stem's gain.
    pub fn advance(&mut self, frames: usize, sample_rate: u32) {
        let dt_s = frames as f64 / sample_rate.max(1) as f64;
        let beats_dt = dt_s * (f64::from(self.bpm) / 60.0);
        let prev_beat_floor = self.beat_pos.floor();
        self.beat_pos += beats_dt;

        if self.beat_pos.floor() > prev_beat_floor
            && let Some(next_state) = self.pending_state.take()
        {
            self.active_state = next_state.clone();
            self.apply_targets(&next_state, false);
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
