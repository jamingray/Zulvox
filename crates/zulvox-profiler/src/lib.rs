//! Zero-GPU deterministic tick flight recorder and performance profiler for Zulvox.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default ring-buffer capacity in simulation ticks (10 seconds at 60 Hz).
pub const DEFAULT_RING_CAPACITY: usize = 600;

/// Default frame/tick budget in milliseconds (60 Hz).
pub const DEFAULT_BUDGET_MS: f64 = 16.6667;

/// Default percentage delta threshold for regression detection in [`diff_profiles`].
pub const DEFAULT_REGRESSION_THRESHOLD_PCT: f64 = 5.0;

const SUBSYSTEM_NAMES: [&str; 7] = [
    "physics", "nav", "anim", "vfx", "events", "scripts", "render",
];

/// Explicit timing state distinguishing an unmeasured GPU pass duration from `0 us`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub enum MeasurementState {
    Measured(u64),
    #[default]
    Unmeasured,
}

impl MeasurementState {
    pub fn is_measured(self) -> bool {
        matches!(self, Self::Measured(_))
    }

    pub fn measured_us(self) -> Option<u64> {
        match self {
            Self::Measured(us) => Some(us),
            Self::Unmeasured => None,
        }
    }

    pub fn unwrap_or(self, default: u64) -> u64 {
        match self {
            Self::Measured(us) => us,
            Self::Unmeasured => default,
        }
    }
}

/// Per-tick subsystem timing and count sample recorded by [`FlightRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TickSample {
    pub tick: u64,
    pub total_us: u64,
    #[serde(default)]
    pub physics_us: u64,
    #[serde(default)]
    pub nav_us: u64,
    #[serde(default)]
    pub anim_us: u64,
    #[serde(default)]
    pub vfx_us: u64,
    #[serde(default)]
    pub combat_us: u64,
    #[serde(default)]
    pub camera_us: u64,
    #[serde(default)]
    pub events_us: u64,
    #[serde(default)]
    pub scripts_us: u64,
    #[serde(default)]
    pub render_us: u64,
    #[serde(default)]
    pub state_revision: u64,
    #[serde(default)]
    pub content_revision: String,
    #[serde(default)]
    pub rollback_depth: u32,
    #[serde(default)]
    pub wait_us: u64,
    #[serde(default)]
    pub entity_count: u32,
    #[serde(default)]
    pub contact_count: u32,
    #[serde(default)]
    pub particle_count: u32,
    #[serde(default)]
    pub script_count: u32,
    #[serde(default)]
    pub draw_count: u32,
}

impl TickSample {
    fn subsystem_us(&self, name: &str) -> u64 {
        match name {
            "physics" => self.physics_us,
            "nav" => self.nav_us,
            "anim" => self.anim_us,
            "vfx" => self.vfx_us,
            "combat" => self.combat_us,
            "camera" => self.camera_us,
            "events" => self.events_us,
            "scripts" => self.scripts_us,
            "render" => self.render_us,
            _ => 0,
        }
    }

    fn subsystem_sum_us(&self) -> u64 {
        self.physics_us
            .saturating_add(self.nav_us)
            .saturating_add(self.anim_us)
            .saturating_add(self.vfx_us)
            .saturating_add(self.combat_us)
            .saturating_add(self.camera_us)
            .saturating_add(self.events_us)
            .saturating_add(self.scripts_us)
            .saturating_add(self.render_us)
    }
}

/// Per-frame / per-view presentation timing, residency, and capture sample recorded by [`FlightRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct FrameSample {
    pub frame_id: u64,
    #[serde(default)]
    pub view_id: u32,
    #[serde(default)]
    pub captured_tick: u64,
    #[serde(default)]
    pub state_revision: u64,
    #[serde(default)]
    pub content_revision: String,
    #[serde(default)]
    pub cpu_extract_us: u64,
    #[serde(default)]
    pub cpu_submit_us: u64,
    #[serde(default)]
    pub gpu_pass_us: MeasurementState,
    #[serde(default)]
    pub readback_us: u64,
    #[serde(default)]
    pub png_encode_us: u64,
    #[serde(default)]
    pub draw_count: u32,
    #[serde(default)]
    pub resident_cpu_bytes: u64,
    #[serde(default)]
    pub resident_gpu_bytes: u64,
    #[serde(default)]
    pub audio_underruns: u64,
    #[serde(default)]
    pub queue_latency_us: u64,
}

/// Summary statistics for a single simulation or render subsystem.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubsystemStat {
    pub name: String,
    pub avg_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub share_pct: f64,
}

/// Aggregate timing and count summary over recorded [`TickSample`] entries.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileSummary {
    pub sample_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_tick: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_tick: Option<u64>,
    pub target_budget_ms: f64,
    pub mean_total_ms: f64,
    pub p50_total_ms: f64,
    pub p95_total_ms: f64,
    pub p99_total_ms: f64,
    pub max_total_ms: f64,
    pub over_budget_ticks: usize,
    pub avg_entities: f64,
    pub avg_contacts: f64,
    pub avg_particles: f64,
    pub avg_scripts: f64,
    pub avg_draws: f64,
    #[serde(default)]
    pub subsystems: Vec<SubsystemStat>,
}

/// Diagnosed subsystem cause explaining tick spikes or dominant budget usage.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct WhyCause {
    pub subsystem: String,
    pub severity: String,
    pub avg_ms: f64,
    pub max_ms: f64,
    pub share_pct: f64,
    pub evidence: String,
    pub recommendation: String,
}

/// Root-cause diagnostic report produced from a [`FlightRecorder`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileWhyReport {
    pub ok: bool,
    pub sample_count: usize,
    pub target_budget_ms: f64,
    pub over_budget_ticks: usize,
    pub max_total_ms: f64,
    pub p95_total_ms: f64,
    #[serde(default)]
    pub causes: Vec<WhyCause>,
    pub summary: String,
}

/// Aggregate metric delta between baseline and current [`ProfileSummary`] runs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct MetricDiff {
    pub before_ms: f64,
    pub after_ms: f64,
    pub delta_ms: f64,
    pub pct_change: f64,
    pub status: String,
}

/// Per-subsystem delta between baseline and current [`ProfileSummary`] runs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct SubsystemDiff {
    pub name: String,
    pub before_avg_ms: f64,
    pub after_avg_ms: f64,
    pub delta_ms: f64,
    pub pct_change: f64,
    pub status: String,
}

/// Comparison report between a baseline and current [`ProfileSummary`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ProfileDiffReport {
    pub regression_threshold_pct: f64,
    pub verdict: String,
    pub mean_total: MetricDiff,
    pub p95_total: MetricDiff,
    pub p99_total: MetricDiff,
    #[serde(default)]
    pub subsystems: Vec<SubsystemDiff>,
}

/// Fixed-capacity ring buffer storing recent [`TickSample`] and [`FrameSample`] entries.
#[derive(Debug, Clone)]
pub struct FlightRecorder {
    capacity: usize,
    budget_ms: f64,
    ring: VecDeque<TickSample>,
    frame_ring: VecDeque<FrameSample>,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::new(DEFAULT_RING_CAPACITY)
    }
}

impl FlightRecorder {
    /// Creates a new flight recorder retaining at most `capacity` samples (minimum 1).
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            budget_ms: DEFAULT_BUDGET_MS,
            ring: VecDeque::with_capacity(cap),
            frame_ring: VecDeque::with_capacity(cap),
        }
    }

    /// Sets the target tick budget in milliseconds (ignores non-finite or non-positive values).
    pub fn set_budget_ms(&mut self, budget_ms: f64) {
        if budget_ms.is_finite() && budget_ms > 0.0 {
            self.budget_ms = budget_ms;
        }
    }

    /// Returns the configured tick budget in milliseconds.
    pub fn budget_ms(&self) -> f64 {
        self.budget_ms
    }

    /// Returns the maximum number of samples retained by the ring buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of currently stored tick samples.
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// Returns `true` if no tick samples are stored.
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Removes all stored tick and frame samples while retaining capacity and budget configuration.
    pub fn clear(&mut self) {
        self.ring.clear();
        self.frame_ring.clear();
    }

    /// Removes all stored frame samples.
    pub fn clear_frames(&mut self) {
        self.frame_ring.clear();
    }

    /// Appends a tick sample, evicting the oldest sample when the ring buffer is full.
    pub fn record(&mut self, sample: TickSample) {
        if self.ring.len() >= self.capacity {
            self.ring.pop_front();
        }
        self.ring.push_back(sample);
    }

    /// Appends a frame/render sample, evicting the oldest sample when the frame ring is full.
    pub fn record_frame_sample(&mut self, sample: FrameSample) {
        if self.frame_ring.len() >= self.capacity {
            self.frame_ring.pop_front();
        }
        self.frame_ring.push_back(sample);
    }

    /// Returns the number of currently stored frame samples.
    pub fn frame_len(&self) -> usize {
        self.frame_ring.len()
    }

    /// Returns a chronological snapshot of all recorded frame samples.
    pub fn frame_samples(&self) -> Vec<FrameSample> {
        self.frame_ring.iter().cloned().collect()
    }

    /// Returns the most recently recorded frame sample, if any.
    pub fn latest_frame_sample(&self) -> Option<&FrameSample> {
        self.frame_ring.back()
    }

    /// Updates render timing and draw-call count on the latest recorded sample, if any.
    ///
    /// Adjusts `total_us` by the render-time delta so calling this repeatedly for the same tick
    /// does not double-count render time.
    pub fn record_render_stats(&mut self, render_us: u64, draw_count: u32) {
        if let Some(last) = self.ring.back_mut() {
            let prev_render = last.render_us;
            last.render_us = render_us;
            last.draw_count = draw_count;
            last.total_us = last
                .total_us
                .saturating_sub(prev_render)
                .saturating_add(render_us);
        }
    }

    /// Returns a chronological snapshot of all recorded samples.
    pub fn samples(&self) -> Vec<TickSample> {
        self.ring.iter().cloned().collect()
    }

    /// Computes aggregate percentiles, averages, and per-subsystem statistics.
    pub fn summary(&self) -> ProfileSummary {
        self.summary_with_budget(self.budget_ms)
    }

    fn summary_with_budget(&self, budget_ms: f64) -> ProfileSummary {
        let count = self.ring.len();
        if count == 0 {
            return ProfileSummary {
                target_budget_ms: budget_ms,
                ..ProfileSummary::default()
            };
        }

        let budget_us = (budget_ms * 1000.0).max(0.0);
        let mut totals: Vec<u64> = Vec::with_capacity(count);
        let mut total_sum_us: u128 = 0;
        let mut over_budget_ticks = 0usize;
        let mut entities_sum: u128 = 0;
        let mut contacts_sum: u128 = 0;
        let mut particles_sum: u128 = 0;
        let mut scripts_sum: u128 = 0;
        let mut draws_sum: u128 = 0;

        for s in &self.ring {
            totals.push(s.total_us);
            total_sum_us += s.total_us as u128;
            if s.total_us as f64 > budget_us {
                over_budget_ticks += 1;
            }
            entities_sum += s.entity_count as u128;
            contacts_sum += s.contact_count as u128;
            particles_sum += s.particle_count as u128;
            scripts_sum += s.script_count as u128;
            draws_sum += s.draw_count as u128;
        }
        totals.sort_unstable();

        let count_f = count as f64;
        let mean_total_us = total_sum_us as f64 / count_f;

        let mut raw_sub_means: Vec<(&'static str, f64, u64, u64)> =
            Vec::with_capacity(SUBSYSTEM_NAMES.len());
        let mut sub_mean_sum_us = 0.0_f64;

        for name in SUBSYSTEM_NAMES {
            let mut vals: Vec<u64> = self.ring.iter().map(|s| s.subsystem_us(name)).collect();
            let sum: u128 = vals.iter().map(|&v| v as u128).sum();
            vals.sort_unstable();
            let avg_us = sum as f64 / count_f;
            let p95_us = percentile_u64(&vals, 95.0);
            let max_us = *vals.last().unwrap_or(&0);
            sub_mean_sum_us += avg_us;
            raw_sub_means.push((name, avg_us, p95_us, max_us));
        }

        let share_denom_us = if mean_total_us > 0.0 {
            mean_total_us
        } else {
            sub_mean_sum_us
        };

        let subsystems = raw_sub_means
            .into_iter()
            .map(|(name, avg_us, p95_us, max_us)| SubsystemStat {
                name: name.to_string(),
                avg_ms: us_to_ms(avg_us),
                p95_ms: us_to_ms(p95_us as f64),
                max_ms: us_to_ms(max_us as f64),
                share_pct: if share_denom_us > 0.0 {
                    (avg_us / share_denom_us) * 100.0
                } else {
                    0.0
                },
            })
            .collect();

        ProfileSummary {
            sample_count: count,
            first_tick: self.ring.front().map(|s| s.tick),
            last_tick: self.ring.back().map(|s| s.tick),
            target_budget_ms: budget_ms,
            mean_total_ms: us_to_ms(mean_total_us),
            p50_total_ms: us_to_ms(percentile_u64(&totals, 50.0) as f64),
            p95_total_ms: us_to_ms(percentile_u64(&totals, 95.0) as f64),
            p99_total_ms: us_to_ms(percentile_u64(&totals, 99.0) as f64),
            max_total_ms: us_to_ms(*totals.last().unwrap_or(&0) as f64),
            over_budget_ticks,
            avg_entities: entities_sum as f64 / count_f,
            avg_contacts: contacts_sum as f64 / count_f,
            avg_particles: particles_sum as f64 / count_f,
            avg_scripts: scripts_sum as f64 / count_f,
            avg_draws: draws_sum as f64 / count_f,
            subsystems,
        }
    }

    /// Diagnoses the dominant subsystems responsible for tick budget usage and frame spikes.
    pub fn why(&self, budget_ms_override: Option<f64>) -> ProfileWhyReport {
        let budget_ms = budget_ms_override
            .filter(|b| b.is_finite() && *b > 0.0)
            .unwrap_or(self.budget_ms);

        if self.ring.is_empty() {
            return ProfileWhyReport {
                ok: true,
                sample_count: 0,
                target_budget_ms: budget_ms,
                over_budget_ticks: 0,
                max_total_ms: 0.0,
                p95_total_ms: 0.0,
                causes: Vec::new(),
                summary: "No tick samples recorded yet.".to_string(),
            };
        }

        let summary = self.summary_with_budget(budget_ms);
        let budget_us = (budget_ms * 1000.0).max(0.0);
        let spikes: Vec<&TickSample> = self
            .ring
            .iter()
            .filter(|s| s.total_us as f64 > budget_us)
            .collect();
        let has_spikes = !spikes.is_empty();
        let ok = !has_spikes && summary.p95_total_ms <= budget_ms;

        let max_entities = self.ring.iter().map(|s| s.entity_count).max().unwrap_or(0);
        let max_contacts = self.ring.iter().map(|s| s.contact_count).max().unwrap_or(0);
        let max_particles = self
            .ring
            .iter()
            .map(|s| s.particle_count)
            .max()
            .unwrap_or(0);
        let max_scripts = self.ring.iter().map(|s| s.script_count).max().unwrap_or(0);
        let max_draws = self.ring.iter().map(|s| s.draw_count).max().unwrap_or(0);

        let spike_total_avg_us = if has_spikes {
            let sum: u128 = spikes.iter().map(|s| s.total_us as u128).sum();
            sum as f64 / spikes.len() as f64
        } else {
            0.0
        };

        struct RankedCandidate {
            stat: SubsystemStat,
            spike_avg_ms: f64,
            spike_share_pct: f64,
        }

        let mut candidates: Vec<RankedCandidate> = summary
            .subsystems
            .iter()
            .filter(|st| st.max_ms > 0.0 || st.avg_ms > 0.0)
            .map(|st| {
                let (spike_avg_ms, spike_share_pct) = if has_spikes {
                    let sub_sum_us: u128 = spikes
                        .iter()
                        .map(|s| s.subsystem_us(&st.name) as u128)
                        .sum();
                    let sub_avg_us = sub_sum_us as f64 / spikes.len() as f64;
                    let share = if spike_total_avg_us > 0.0 {
                        (sub_avg_us / spike_total_avg_us) * 100.0
                    } else {
                        0.0
                    };
                    (us_to_ms(sub_avg_us), share)
                } else {
                    (0.0, 0.0)
                };
                RankedCandidate {
                    stat: st.clone(),
                    spike_avg_ms,
                    spike_share_pct,
                }
            })
            .collect();

        candidates.sort_by(|a, b| {
            let ord = if has_spikes {
                b.spike_avg_ms
                    .total_cmp(&a.spike_avg_ms)
                    .then_with(|| b.stat.share_pct.total_cmp(&a.stat.share_pct))
                    .then_with(|| b.stat.max_ms.total_cmp(&a.stat.max_ms))
            } else {
                b.stat
                    .share_pct
                    .total_cmp(&a.stat.share_pct)
                    .then_with(|| b.stat.max_ms.total_cmp(&a.stat.max_ms))
            };
            ord.then_with(|| a.stat.name.cmp(&b.stat.name))
        });

        let mut causes = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            let include = if has_spikes {
                idx == 0
                    || c.spike_share_pct >= 5.0
                    || c.stat.share_pct >= 5.0
                    || c.stat.max_ms >= budget_ms * 0.1
            } else {
                idx < 3 || c.stat.share_pct >= 15.0
            };
            if !include {
                continue;
            }

            let severity =
                if c.stat.max_ms >= budget_ms * 0.75 || (has_spikes && c.spike_share_pct >= 50.0) {
                    "critical"
                } else if c.stat.max_ms >= budget_ms * 0.25
                    || c.stat.share_pct >= 20.0
                    || (has_spikes && c.spike_share_pct >= 20.0)
                {
                    "warning"
                } else {
                    "info"
                };

            let spike_clause = if has_spikes {
                format!(
                    ", spike avg {:.3} ms ({:.1}% of over-budget ticks)",
                    c.spike_avg_ms, c.spike_share_pct
                )
            } else {
                String::new()
            };

            let (evidence, recommendation) = build_advice(
                &c.stat,
                &spike_clause,
                summary.avg_entities,
                max_entities,
                summary.avg_contacts,
                max_contacts,
                summary.avg_particles,
                max_particles,
                summary.avg_scripts,
                max_scripts,
                summary.avg_draws,
                max_draws,
            );

            causes.push(WhyCause {
                subsystem: c.stat.name.clone(),
                severity: severity.to_string(),
                avg_ms: c.stat.avg_ms,
                max_ms: c.stat.max_ms,
                share_pct: c.stat.share_pct,
                evidence,
                recommendation,
            });
        }

        let summary_text = if ok {
            if let Some(top) = causes.first() {
                format!(
                    "Within {:.2} ms budget across {} ticks (p95 {:.3} ms, max {:.3} ms). Dominant subsystem: {} ({:.1}% share).",
                    budget_ms,
                    summary.sample_count,
                    summary.p95_total_ms,
                    summary.max_total_ms,
                    top.subsystem,
                    top.share_pct
                )
            } else {
                format!(
                    "Within {:.2} ms budget across {} ticks (p95 {:.3} ms, max {:.3} ms).",
                    budget_ms, summary.sample_count, summary.p95_total_ms, summary.max_total_ms
                )
            }
        } else if let Some(top) = candidates.first() {
            format!(
                "Over {:.2} ms budget on {}/{} ticks (p95 {:.3} ms, max {:.3} ms). Top cause: {} (spike avg {:.3} ms, {:.1}% of spike ticks, max {:.3} ms).",
                budget_ms,
                summary.over_budget_ticks,
                summary.sample_count,
                summary.p95_total_ms,
                summary.max_total_ms,
                top.stat.name,
                top.spike_avg_ms,
                top.spike_share_pct,
                top.stat.max_ms
            )
        } else {
            format!(
                "Over {:.2} ms budget on {}/{} ticks (p95 {:.3} ms, max {:.3} ms), with unattributed overhead dominating.",
                budget_ms,
                summary.over_budget_ticks,
                summary.sample_count,
                summary.p95_total_ms,
                summary.max_total_ms
            )
        };

        ProfileWhyReport {
            ok,
            sample_count: summary.sample_count,
            target_budget_ms: budget_ms,
            over_budget_ticks: summary.over_budget_ticks,
            max_total_ms: summary.max_total_ms,
            p95_total_ms: summary.p95_total_ms,
            causes,
            summary: summary_text,
        }
    }

    /// Exports recorded samples in standard Chrome Trace Event format viewable in Perfetto UI.
    pub fn export_trace_json(&self) -> Value {
        let mut trace_events: Vec<Value> =
            Vec::with_capacity(1 + SUBSYSTEM_NAMES.len() + self.ring.len() * SUBSYSTEM_NAMES.len());

        trace_events.push(json!({
            "name": "process_name",
            "ph": "M",
            "pid": 1,
            "tid": 0,
            "args": { "name": "zulvox" }
        }));
        for (idx, name) in SUBSYSTEM_NAMES.iter().enumerate() {
            trace_events.push(json!({
                "name": "thread_name",
                "ph": "M",
                "pid": 1,
                "tid": (idx as u64) + 1,
                "args": { "name": name }
            }));
        }

        let mut cursor_us: u64 = 0;
        for sample in &self.ring {
            let mut sub_ts = cursor_us;
            for (idx, name) in SUBSYSTEM_NAMES.iter().enumerate() {
                let dur = sample.subsystem_us(name);
                let args = match *name {
                    "physics" | "events" => json!({
                        "tick": sample.tick,
                        "entityCount": sample.entity_count,
                        "contactCount": sample.contact_count,
                    }),
                    "vfx" => json!({
                        "tick": sample.tick,
                        "entityCount": sample.entity_count,
                        "particleCount": sample.particle_count,
                    }),
                    "scripts" => json!({
                        "tick": sample.tick,
                        "entityCount": sample.entity_count,
                        "scriptCount": sample.script_count,
                    }),
                    "render" => json!({
                        "tick": sample.tick,
                        "entityCount": sample.entity_count,
                        "drawCount": sample.draw_count,
                    }),
                    _ => json!({
                        "tick": sample.tick,
                        "entityCount": sample.entity_count,
                    }),
                };
                trace_events.push(json!({
                    "name": name,
                    "cat": "zulvox.tick",
                    "ph": "X",
                    "pid": 1,
                    "tid": (idx as u64) + 1,
                    "ts": sub_ts,
                    "dur": dur,
                    "args": args,
                }));
                sub_ts = sub_ts.saturating_add(dur);
            }
            let tick_span = sample.total_us.max(sample.subsystem_sum_us());
            cursor_us = cursor_us.saturating_add(tick_span);
        }

        json!({
            "displayTimeUnit": "ms",
            "traceEvents": trace_events,
        })
    }
}

/// Compares a baseline and current [`ProfileSummary`], classifying regressions safely.
pub fn diff_profiles(
    before: &ProfileSummary,
    after: &ProfileSummary,
    regression_threshold_pct: f64,
) -> ProfileDiffReport {
    let threshold = if regression_threshold_pct.is_finite() {
        regression_threshold_pct.abs()
    } else {
        DEFAULT_REGRESSION_THRESHOLD_PCT
    };

    let mean_total = build_metric_diff(before.mean_total_ms, after.mean_total_ms, threshold);
    let p95_total = build_metric_diff(before.p95_total_ms, after.p95_total_ms, threshold);
    let p99_total = build_metric_diff(before.p99_total_ms, after.p99_total_ms, threshold);

    let before_map: BTreeMap<&str, f64> = before
        .subsystems
        .iter()
        .map(|s| (s.name.as_str(), s.avg_ms))
        .collect();
    let after_map: BTreeMap<&str, f64> = after
        .subsystems
        .iter()
        .map(|s| (s.name.as_str(), s.avg_ms))
        .collect();

    let mut ordered_names: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for name in SUBSYSTEM_NAMES {
        if before_map.contains_key(name) || after_map.contains_key(name) {
            ordered_names.push(name.to_string());
            seen.insert(name.to_string());
        }
    }
    let mut extras: BTreeSet<String> = BTreeSet::new();
    for name in before_map.keys().chain(after_map.keys()) {
        if !seen.contains(*name) {
            extras.insert((*name).to_string());
        }
    }
    ordered_names.extend(extras);

    let subsystems: Vec<SubsystemDiff> = ordered_names
        .into_iter()
        .map(|name| {
            let b = before_map.get(name.as_str()).copied().unwrap_or(0.0);
            let a = after_map.get(name.as_str()).copied().unwrap_or(0.0);
            let md = build_metric_diff(b, a, threshold);
            SubsystemDiff {
                name,
                before_avg_ms: md.before_ms,
                after_avg_ms: md.after_ms,
                delta_ms: md.delta_ms,
                pct_change: md.pct_change,
                status: md.status,
            }
        })
        .collect();

    let total_statuses = [
        mean_total.status.as_str(),
        p95_total.status.as_str(),
        p99_total.status.as_str(),
    ];
    let verdict = if total_statuses.contains(&"regressed") {
        "regressed"
    } else if total_statuses.contains(&"improved") {
        "improved"
    } else if subsystems.iter().any(|s| s.status == "regressed") {
        "regressed"
    } else if subsystems.iter().any(|s| s.status == "improved") {
        "improved"
    } else {
        "unchanged"
    };

    ProfileDiffReport {
        regression_threshold_pct: threshold,
        verdict: verdict.to_string(),
        mean_total,
        p95_total,
        p99_total,
        subsystems,
    }
}

fn build_metric_diff(before_ms: f64, after_ms: f64, threshold: f64) -> MetricDiff {
    let raw_delta = after_ms - before_ms;
    let delta_ms = if raw_delta == 0.0 { 0.0 } else { raw_delta };
    let pct_change = safe_pct_change(before_ms, after_ms);
    let status = if delta_ms == 0.0 {
        "unchanged"
    } else if pct_change > threshold {
        "regressed"
    } else if pct_change < -threshold {
        "improved"
    } else {
        "unchanged"
    };
    MetricDiff {
        before_ms,
        after_ms,
        delta_ms,
        pct_change,
        status: status.to_string(),
    }
}

fn safe_pct_change(before: f64, after: f64) -> f64 {
    let delta = after - before;
    if delta.abs() <= f64::EPSILON {
        return 0.0;
    }
    if before.abs() <= f64::EPSILON {
        return if delta > 0.0 { 100.0 } else { -100.0 };
    }
    (delta / before) * 100.0
}

fn us_to_ms(us: f64) -> f64 {
    us / 1000.0
}

fn percentile_u64(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let p = pct.clamp(0.0, 100.0);
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

#[allow(clippy::too_many_arguments)]
fn build_advice(
    stat: &SubsystemStat,
    spike_clause: &str,
    avg_entities: f64,
    max_entities: u32,
    avg_contacts: f64,
    max_contacts: u32,
    avg_particles: f64,
    max_particles: u32,
    avg_scripts: f64,
    max_scripts: u32,
    avg_draws: f64,
    max_draws: u32,
) -> (String, String) {
    match stat.name.as_str() {
        "physics" => (
            format!(
                "physics avg {:.3} ms, max {:.3} ms ({:.1}% share){}; contacts avg {:.1} / max {}, entities avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_contacts,
                max_contacts,
                avg_entities,
                max_entities
            ),
            "Simplify complex collider shapes, disable CCD on slow bodies, let resting dynamic bodies sleep, or reduce dense contact stacks.".to_string(),
        ),
        "nav" => (
            format!(
                "nav avg {:.3} ms, max {:.3} ms ({:.1}% share){}; entities avg {:.1} / max {}.",
                stat.avg_ms, stat.max_ms, stat.share_pct, spike_clause, avg_entities, max_entities
            ),
            "Cache computed A* paths between replans, increase nav agent replan intervals, widen grid cell size, or limit concurrent active NavAgents.".to_string(),
        ),
        "anim" => (
            format!(
                "anim avg {:.3} ms, max {:.3} ms ({:.1}% share){}; entities avg {:.1} / max {}.",
                stat.avg_ms, stat.max_ms, stat.share_pct, spike_clause, avg_entities, max_entities
            ),
            "Disable autoLocomotion checks on static props and pause or cull animators on off-screen or distant entities.".to_string(),
        ),
        "vfx" => (
            format!(
                "vfx avg {:.3} ms, max {:.3} ms ({:.1}% share){}; particles avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_particles,
                max_particles
            ),
            "Reduce emitter spawn rate, burst count, or maxParticles, shorten particle lifetimes, and stop inactive emitters.".to_string(),
        ),
        "combat" => (
            format!(
                "combat avg {:.3} ms, max {:.3} ms ({:.1}% share){}; entities avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_entities,
                max_entities
            ),
            "Keep hitbox/hurtbox shapes disabled outside active attack frames and limit overlapping destructible volumes.".to_string(),
        ),
        "camera" => (
            format!(
                "camera avg {:.3} ms, max {:.3} ms ({:.1}% share){}; entities avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_entities,
                max_entities
            ),
            "Limit active virtual cameras and avoid expensive per-tick camera raycasts on distant rigs.".to_string(),
        ),
        "events" => (
            format!(
                "events avg {:.3} ms, max {:.3} ms ({:.1}% share){}; contacts avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_contacts,
                max_contacts
            ),
            "Shrink broad sensor volumes, mark one-shot triggers with once=true, and avoid overlapping many triggers on crowded dynamic piles.".to_string(),
        ),
        "scripts" => (
            format!(
                "scripts avg {:.3} ms, max {:.3} ms ({:.1}% share){}; scripted entities avg {:.1} / max {}.",
                stat.avg_ms,
                stat.max_ms,
                stat.share_pct,
                spike_clause,
                avg_scripts,
                max_scripts
            ),
            "Move polling logic from per-tick update hooks into targeted event callbacks, cache repeated queries, or throttle low-frequency AI scripts.".to_string(),
        ),
        "render" => (
            format!(
                "render avg {:.3} ms, max {:.3} ms ({:.1}% share){}; draw calls avg {:.1} / max {}.",
                stat.avg_ms, stat.max_ms, stat.share_pct, spike_clause, avg_draws, max_draws
            ),
            "Batch or instance repeated meshes, cut shadow-casting lights or shadow map resolution, and cull distant or occluded draw calls.".to_string(),
        ),
        other => (
            format!(
                "{other} avg {:.3} ms, max {:.3} ms ({:.1}% share){}.",
                stat.avg_ms, stat.max_ms, stat.share_pct, spike_clause
            ),
            "Inspect trace events for this subsystem to isolate the hot operation.".to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(tick: u64, total_us: u64, physics_us: u64, scripts_us: u64) -> TickSample {
        TickSample {
            tick,
            total_us,
            physics_us,
            scripts_us,
            entity_count: 10,
            contact_count: 4,
            script_count: 2,
            ..TickSample::default()
        }
    }

    #[test]
    fn ring_buffer_wraps_and_preserves_order() {
        let mut rec = FlightRecorder::new(3);
        assert!(rec.is_empty());
        assert_eq!(rec.capacity(), 3);

        for t in 1..=5 {
            rec.record(sample(t, t * 1000, t * 500, t * 200));
        }

        assert_eq!(rec.len(), 3);
        let ticks: Vec<u64> = rec.samples().iter().map(|s| s.tick).collect();
        assert_eq!(ticks, vec![3, 4, 5]);

        rec.clear();
        assert!(rec.is_empty());
        assert_eq!(rec.capacity(), 3);
    }

    #[test]
    fn summary_computes_percentiles_counts_and_shares() {
        let mut rec = FlightRecorder::new(100);
        rec.set_budget_ms(50.0);

        for t in 1..=100u64 {
            rec.record(TickSample {
                tick: t,
                total_us: t * 1000,
                physics_us: t * 600,
                nav_us: t * 100,
                anim_us: 0,
                vfx_us: t * 100,
                combat_us: 0,
                camera_us: 0,
                events_us: t * 100,
                scripts_us: t * 100,
                render_us: 0,
                state_revision: t,
                content_revision: String::new(),
                rollback_depth: 0,
                wait_us: 0,
                entity_count: 20,
                contact_count: 6,
                particle_count: 40,
                script_count: 3,
                draw_count: 0,
            });
        }
        // Update render stats on latest sample (tick 100 -> render 10ms, draw 12).
        rec.record_render_stats(10_000, 12);
        // Repeat update to confirm no double counting.
        rec.record_render_stats(10_000, 15);
        assert_eq!(rec.samples().last().unwrap().total_us, 110_000);
        assert_eq!(rec.samples().last().unwrap().draw_count, 15);

        let sum = rec.summary();
        assert_eq!(sum.sample_count, 100);
        assert_eq!(sum.first_tick, Some(1));
        assert_eq!(sum.last_tick, Some(100));
        assert!((sum.target_budget_ms - 50.0).abs() < 1e-6);
        assert!((sum.p50_total_ms - 50.0).abs() < 1e-6);
        assert!((sum.p95_total_ms - 95.0).abs() < 1e-6);
        assert!((sum.p99_total_ms - 99.0).abs() < 1e-6);
        assert!((sum.max_total_ms - 110.0).abs() < 1e-6);
        assert_eq!(sum.over_budget_ticks, 50);
        assert!((sum.avg_entities - 20.0).abs() < 1e-6);
        assert!((sum.avg_contacts - 6.0).abs() < 1e-6);
        assert!((sum.avg_particles - 40.0).abs() < 1e-6);
        assert!((sum.avg_scripts - 3.0).abs() < 1e-6);
        assert!((sum.avg_draws - 0.15).abs() < 1e-6);

        let phys = sum.subsystems.iter().find(|s| s.name == "physics").unwrap();
        assert!(phys.share_pct > 55.0 && phys.share_pct < 62.0);
        let render = sum.subsystems.iter().find(|s| s.name == "render").unwrap();
        assert!((render.max_ms - 10.0).abs() < 1e-6);
    }

    #[test]
    fn why_attributes_spike_root_cause_with_evidence() {
        let mut rec = FlightRecorder::new(16);
        rec.set_budget_ms(16.0);

        for t in 1..=9 {
            rec.record(TickSample {
                tick: t,
                total_us: 4_000,
                physics_us: 1_500,
                scripts_us: 1_500,
                vfx_us: 1_000,
                entity_count: 15,
                contact_count: 3,
                particle_count: 20,
                script_count: 4,
                ..TickSample::default()
            });
        }
        // Single heavy VFX spike on tick 10.
        rec.record(TickSample {
            tick: 10,
            total_us: 28_000,
            physics_us: 2_000,
            scripts_us: 1_000,
            vfx_us: 24_000,
            entity_count: 15,
            contact_count: 3,
            particle_count: 2500,
            script_count: 4,
            ..TickSample::default()
        });

        let report = rec.why(None);
        assert!(!report.ok);
        assert_eq!(report.over_budget_ticks, 1);
        assert_eq!(report.sample_count, 10);
        assert!(!report.causes.is_empty());
        assert_eq!(report.causes[0].subsystem, "vfx");
        assert_eq!(report.causes[0].severity, "critical");
        assert!(report.causes[0].evidence.contains("2500"));
        assert!(!report.causes[0].recommendation.is_empty());
        assert!(report.summary.contains("vfx"));

        // Budget override relaxing budget to 35ms flips report to ok.
        let relaxed = rec.why(Some(35.0));
        assert!(relaxed.ok);
        assert_eq!(relaxed.over_budget_ticks, 0);
        assert!((relaxed.target_budget_ms - 35.0).abs() < 1e-6);
    }

    #[test]
    fn why_handles_empty_recorder() {
        let rec = FlightRecorder::default();
        let report = rec.why(None);
        assert!(report.ok);
        assert_eq!(report.sample_count, 0);
        assert!(report.causes.is_empty());
        assert!(!report.summary.is_empty());
    }

    #[test]
    fn export_trace_json_emits_chrome_trace_schema() {
        let mut rec = FlightRecorder::new(10);
        rec.record(TickSample {
            tick: 1,
            total_us: 5_000,
            physics_us: 2_000,
            nav_us: 500,
            anim_us: 200,
            vfx_us: 300,
            combat_us: 0,
            camera_us: 0,
            events_us: 400,
            scripts_us: 1_000,
            render_us: 600,
            state_revision: 1,
            content_revision: String::new(),
            rollback_depth: 0,
            wait_us: 0,
            entity_count: 12,
            contact_count: 5,
            particle_count: 64,
            script_count: 3,
            draw_count: 9,
        });
        rec.record(TickSample {
            tick: 2,
            total_us: 4_000,
            physics_us: 1_500,
            scripts_us: 500,
            entity_count: 12,
            ..TickSample::default()
        });

        let trace = rec.export_trace_json();
        let events = trace["traceEvents"].as_array().expect("traceEvents array");
        assert_eq!(
            events.len(),
            1 + SUBSYSTEM_NAMES.len() + 2 * SUBSYSTEM_NAMES.len()
        );

        let x_events: Vec<&Value> = events.iter().filter(|e| e["ph"] == "X").collect();
        assert_eq!(x_events.len(), 2 * SUBSYSTEM_NAMES.len());
        assert_eq!(x_events[0]["pid"], 1);
        assert_eq!(x_events[0]["tid"], 1);
        assert_eq!(x_events[0]["name"], "physics");
        assert_eq!(x_events[0]["ts"], 0);
        assert_eq!(x_events[0]["dur"], 2_000);
        assert_eq!(x_events[0]["args"]["contactCount"], 5);

        // Tick 2 starts at cumulative ts = tick 1 total_us (5000).
        let tick2_physics = &x_events[SUBSYSTEM_NAMES.len()];
        assert_eq!(tick2_physics["name"], "physics");
        assert_eq!(tick2_physics["ts"], 5_000);
        assert_eq!(tick2_physics["dur"], 1_500);
        assert_eq!(tick2_physics["args"]["tick"], 2);

        // Distinct tids for all subsystems.
        let tids: BTreeSet<u64> = x_events
            .iter()
            .take(SUBSYSTEM_NAMES.len())
            .map(|e| e["tid"].as_u64().unwrap())
            .collect();
        assert_eq!(tids, (1..=(SUBSYSTEM_NAMES.len() as u64)).collect());
    }

    #[test]
    fn diff_profiles_detects_regression_improvement_and_zero_baseline() {
        let before = ProfileSummary {
            sample_count: 60,
            target_budget_ms: 16.6667,
            mean_total_ms: 10.0,
            p95_total_ms: 12.0,
            p99_total_ms: 14.0,
            subsystems: vec![
                SubsystemStat {
                    name: "physics".to_string(),
                    avg_ms: 6.0,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "scripts".to_string(),
                    avg_ms: 4.0,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "vfx".to_string(),
                    avg_ms: 0.0,
                    ..SubsystemStat::default()
                },
            ],
            ..ProfileSummary::default()
        };

        let after_reg = ProfileSummary {
            mean_total_ms: 13.0,
            p95_total_ms: 15.0,
            p99_total_ms: 18.0,
            subsystems: vec![
                SubsystemStat {
                    name: "physics".to_string(),
                    avg_ms: 6.1,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "scripts".to_string(),
                    avg_ms: 5.9,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "vfx".to_string(),
                    avg_ms: 1.0,
                    ..SubsystemStat::default()
                },
            ],
            ..before.clone()
        };

        let reg = diff_profiles(&before, &after_reg, 5.0);
        assert_eq!(reg.verdict, "regressed");
        assert_eq!(reg.mean_total.status, "regressed");
        assert!((reg.mean_total.pct_change - 30.0).abs() < 1e-6);
        let phys_d = reg.subsystems.iter().find(|s| s.name == "physics").unwrap();
        assert_eq!(phys_d.status, "unchanged");
        let scripts_d = reg.subsystems.iter().find(|s| s.name == "scripts").unwrap();
        assert_eq!(scripts_d.status, "regressed");
        let vfx_d = reg.subsystems.iter().find(|s| s.name == "vfx").unwrap();
        assert_eq!(vfx_d.status, "regressed");
        assert!(vfx_d.pct_change.is_finite());
        assert_eq!(vfx_d.pct_change, 100.0);

        let after_imp = ProfileSummary {
            mean_total_ms: 7.0,
            p95_total_ms: 9.0,
            p99_total_ms: 10.0,
            subsystems: vec![
                SubsystemStat {
                    name: "physics".to_string(),
                    avg_ms: 4.0,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "scripts".to_string(),
                    avg_ms: 3.0,
                    ..SubsystemStat::default()
                },
                SubsystemStat {
                    name: "vfx".to_string(),
                    avg_ms: 0.0,
                    ..SubsystemStat::default()
                },
            ],
            ..before.clone()
        };

        let imp = diff_profiles(&before, &after_imp, 5.0);
        assert_eq!(imp.verdict, "improved");
        assert_eq!(imp.mean_total.status, "improved");
        let vfx_zero = imp.subsystems.iter().find(|s| s.name == "vfx").unwrap();
        assert_eq!(vfx_zero.status, "unchanged");
        assert_eq!(vfx_zero.pct_change, 0.0);
        assert!(!vfx_zero.pct_change.is_nan());

        let same = diff_profiles(&before, &before, 5.0);
        assert_eq!(same.verdict, "unchanged");
        assert_eq!(same.mean_total.status, "unchanged");
        assert_eq!(same.mean_total.delta_ms, 0.0);
    }
}
