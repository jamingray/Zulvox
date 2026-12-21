//! Zero-GPU deterministic tick flight recorder and performance profiler (stub for M7 Phase A).

use std::collections::{BTreeMap, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Default ring-buffer capacity in simulation ticks (10 seconds at 60 Hz).
pub const DEFAULT_RING_CAPACITY: usize = 600;

/// Per-tick subsystem timing and count sample recorded by [`FlightRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TickSample {
    pub tick: u64,
    pub total_us: u64,
    pub budget_us: u64,
    #[serde(default)]
    pub subsystems_us: BTreeMap<String, u64>,
    #[serde(default)]
    pub entity_count: u32,
    #[serde(default)]
    pub active_bodies: u32,
    #[serde(default)]
    pub script_calls: u32,
}

/// Summary statistics for a single simulation subsystem.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubsystemStat {
    pub name: String,
    pub mean_us: f64,
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub max_us: u64,
    pub share_pct: f64,
}

/// Aggregate timing summary over recorded [`TickSample`] entries.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileSummary {
    pub sample_count: usize,
    pub first_tick: Option<u64>,
    pub last_tick: Option<u64>,
    pub budget_us: u64,
    pub mean_total_us: f64,
    pub p50_total_us: u64,
    pub p95_total_us: u64,
    pub p99_total_us: u64,
    pub max_total_us: u64,
    pub overrun_count: usize,
    #[serde(default)]
    pub subsystems: Vec<SubsystemStat>,
}

/// Diagnosed cause explaining frame/tick budget overruns.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct WhyCause {
    pub subsystem: String,
    pub severity: String,
    pub contribution_pct: f64,
    pub message: String,
    pub suggestion: String,
}

/// Root-cause diagnostic report produced from a [`FlightRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileWhyReport {
    pub ok: bool,
    pub sample_count: usize,
    pub overrun_count: usize,
    #[serde(default)]
    pub causes: Vec<WhyCause>,
    pub summary: ProfileSummary,
}

/// Per-subsystem delta between a baseline and current [`ProfileSummary`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubsystemDiff {
    pub name: String,
    pub baseline_mean_us: f64,
    pub current_mean_us: f64,
    pub delta_us: f64,
    pub delta_pct: f64,
}

/// Comparison report between a baseline and current [`ProfileSummary`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileDiffReport {
    pub regressed: bool,
    pub delta_mean_us: f64,
    pub delta_p95_us: i64,
    pub delta_p99_us: i64,
    #[serde(default)]
    pub subsystems: Vec<SubsystemDiff>,
}

/// Fixed-capacity ring buffer storing recent [`TickSample`] entries.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    capacity: usize,
    ring: VecDeque<TickSample>,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

impl FlightRecorder {
    /// Creates a new flight recorder retaining at most `capacity` samples.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            ring: VecDeque::with_capacity(cap),
        }
    }

    /// Creates a new flight recorder with [`DEFAULT_RING_CAPACITY`].
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_RING_CAPACITY)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    pub fn clear(&mut self) {
        self.ring.clear();
    }

    pub fn record(&mut self, sample: TickSample) {
        if self.ring.len() >= self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(sample);
    }

    pub fn samples(&self) -> Vec<&TickSample> {
        self.ring.iter().collect()
    }

    /// Stub summary computation (full implementation lands in Phase B).
    pub fn summary(&self) -> ProfileSummary {
        ProfileSummary {
            sample_count: self.ring.len(),
            first_tick: self.ring.front().map(|s| s.tick),
            last_tick: self.ring.back().map(|s| s.tick),
            budget_us: self.ring.back().map(|s| s.budget_us).unwrap_or(0),
            ..ProfileSummary::default()
        }
    }

    /// Stub root-cause analysis (full implementation lands in Phase B).
    pub fn why(&self) -> ProfileWhyReport {
        let summary = self.summary();
        ProfileWhyReport {
            ok: true,
            sample_count: summary.sample_count,
            overrun_count: summary.overrun_count,
            causes: Vec::new(),
            summary,
        }
    }
}

/// Stub comparison between baseline and current profile summaries (full implementation in Phase B).
pub fn diff_profiles(baseline: &ProfileSummary, current: &ProfileSummary) -> ProfileDiffReport {
    let delta_mean_us = current.mean_total_us - baseline.mean_total_us;
    let delta_p95_us = current.p95_total_us as i64 - baseline.p95_total_us as i64;
    let delta_p99_us = current.p99_total_us as i64 - baseline.p99_total_us as i64;
    ProfileDiffReport {
        regressed: delta_p95_us > 0 || delta_mean_us > 0.0,
        delta_mean_us,
        delta_p95_us,
        delta_p99_us,
        subsystems: Vec::new(),
    }
}
