//! Typed asset identity, residency tracking, bounded retries, and dependency invalidation
//! for renderer and UI asset caches (`G3`).

use std::collections::{BTreeMap, BTreeSet};

/// Maximum consecutive load/decode/compile attempts before retaining fallback placeholders
/// until the asset is explicitly invalidated or its dependency revision changes.
pub const MAX_ASSET_LOAD_RETRIES: u32 = 3;

/// Default CPU residency byte budget for cached render assets (512 MiB).
pub const DEFAULT_MAX_CPU_RESIDENCY_BYTES: u64 = 512 * 1024 * 1024;
/// Default GPU residency byte budget for cached render assets (1 GiB).
pub const DEFAULT_MAX_GPU_RESIDENCY_BYTES: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetResidencyBudget {
    pub max_cpu_bytes: u64,
    pub max_gpu_bytes: u64,
}

impl AssetResidencyBudget {
    pub const fn new(max_cpu_bytes: u64, max_gpu_bytes: u64) -> Self {
        Self {
            max_cpu_bytes,
            max_gpu_bytes,
        }
    }

    pub const fn unlimited() -> Self {
        Self {
            max_cpu_bytes: u64::MAX,
            max_gpu_bytes: u64::MAX,
        }
    }
}

impl Default for AssetResidencyBudget {
    fn default() -> Self {
        Self {
            max_cpu_bytes: DEFAULT_MAX_CPU_RESIDENCY_BYTES,
            max_gpu_bytes: DEFAULT_MAX_GPU_RESIDENCY_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AssetCacheKind {
    Texture,
    Mesh,
    SkinnedMesh,
    Material,
    Shader,
    Font,
    Lut3d,
    UiImage,
}

impl AssetCacheKind {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Texture => "tex",
            Self::Mesh => "mesh",
            Self::SkinnedMesh => "skmesh",
            Self::Material => "mat",
            Self::Shader => "shader",
            Self::Font => "font",
            Self::Lut3d => "lut3d",
            Self::UiImage => "uiimg",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypedAssetKey {
    pub project_generation: u64,
    pub kind: AssetCacheKind,
    pub resolved_source: String,
    pub import_options: u64,
    pub dependency_revision: u64,
}

impl TypedAssetKey {
    pub fn new(
        project_generation: u64,
        kind: AssetCacheKind,
        resolved_source: &str,
        import_options: u64,
        dependency_revision: u64,
    ) -> Self {
        Self {
            project_generation,
            kind,
            resolved_source: normalize_asset_source(resolved_source),
            import_options,
            dependency_revision,
        }
    }

    pub fn to_cache_id(&self) -> String {
        format!(
            "asset:{}:p{}:{}:o{:016x}:r{}",
            self.kind.tag(),
            self.project_generation,
            self.resolved_source,
            self.import_options,
            self.dependency_revision
        )
    }
}

/// Normalizes a relative asset source path into canonical forward-slash form.
pub fn normalize_asset_source(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(stripped) = s.strip_prefix("./") {
        s = stripped.to_string();
    }
    s
}

/// Returns `true` if a [`TypedAssetKey::to_cache_id`] string (optionally with a `#subN` suffix)
/// belongs to `normalized_source`.
pub fn cache_id_matches_source(cache_id: &str, normalized_source: &str) -> bool {
    let base = cache_id.split('#').next().unwrap_or(cache_id);
    let Some(rest) = base.strip_prefix("asset:") else {
        return false;
    };
    let Some((_, after_kind)) = rest.split_once(':') else {
        return false;
    };
    let Some((_, after_pgen)) = after_kind.split_once(':') else {
        return false;
    };
    let Some((before_rev, _)) = after_pgen.rsplit_once(":r") else {
        return false;
    };
    let Some((source, _)) = before_rev.rsplit_once(":o") else {
        return false;
    };
    source == normalized_source
}

/// Validates that a relative asset path cannot escape the project root.
pub fn is_safe_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.starts_with('\\') {
        return false;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    path.split(['/', '\\']).all(|seg| seg != "..")
}

/// Deterministic 64-bit FNV-1a hash for import options (sRGB, sampler mode, blend mode, etc.).
pub fn hash_import_options(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetResidencyState {
    Pending {
        attempts: u32,
        project_generation: u64,
        scene_generation: u64,
    },
    Resident {
        cpu_bytes: u64,
        gpu_bytes: u64,
        last_used_frame: u64,
    },
    Failed {
        attempts: u32,
        last_error: String,
        last_attempt_frame: u64,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AssetCacheStats {
    pub resident_count: usize,
    pub pending_count: usize,
    pub failed_count: usize,
    pub total_cpu_bytes: u64,
    pub total_gpu_bytes: u64,
    pub stale_completions_discarded: u64,
    pub evicted_count: u64,
    pub evicted_cpu_bytes: u64,
    pub evicted_gpu_bytes: u64,
}

impl AssetCacheStats {
    pub fn combine(self, other: Self) -> Self {
        Self {
            resident_count: self.resident_count + other.resident_count,
            pending_count: self.pending_count + other.pending_count,
            failed_count: self.failed_count + other.failed_count,
            total_cpu_bytes: self.total_cpu_bytes.saturating_add(other.total_cpu_bytes),
            total_gpu_bytes: self.total_gpu_bytes.saturating_add(other.total_gpu_bytes),
            stale_completions_discarded: self
                .stale_completions_discarded
                .saturating_add(other.stale_completions_discarded),
            evicted_count: self.evicted_count.saturating_add(other.evicted_count),
            evicted_cpu_bytes: self
                .evicted_cpu_bytes
                .saturating_add(other.evicted_cpu_bytes),
            evicted_gpu_bytes: self
                .evicted_gpu_bytes
                .saturating_add(other.evicted_gpu_bytes),
        }
    }
}

#[derive(Debug, Default)]
pub struct AssetResidencyTracker {
    entries: BTreeMap<TypedAssetKey, AssetResidencyState>,
    dependency_revisions: BTreeMap<String, u64>,
    script_dependency_revision: u64,
    stale_completions_discarded: u64,
    budget: AssetResidencyBudget,
    access_seq: BTreeMap<TypedAssetKey, u64>,
    next_access_seq: u64,
    evicted_count: u64,
    evicted_cpu_bytes: u64,
    evicted_gpu_bytes: u64,
}

impl AssetResidencyTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_budget(budget: AssetResidencyBudget) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    pub fn set_budget(&mut self, budget: AssetResidencyBudget) {
        self.budget = budget;
    }

    pub fn budget(&self) -> AssetResidencyBudget {
        self.budget
    }

    pub fn dependency_revision(&self, source: &str) -> u64 {
        let norm = normalize_asset_source(source);
        self.dependency_revisions.get(&norm).copied().unwrap_or(0)
    }

    pub fn bump_dependency_revision(&mut self, source: &str) -> u64 {
        let norm = normalize_asset_source(source);
        let rev = self.dependency_revisions.entry(norm).or_insert(0);
        *rev = rev.wrapping_add(1);
        *rev
    }

    pub fn bump_script_revision(&mut self) -> u64 {
        self.script_dependency_revision = self.script_dependency_revision.wrapping_add(1);
        self.script_dependency_revision
    }

    pub fn script_revision(&self) -> u64 {
        self.script_dependency_revision
    }

    pub fn bump_revisions_for_kind(&mut self, kind: AssetCacheKind) -> Vec<String> {
        let mut sources: BTreeSet<String> = BTreeSet::new();
        for key in self.entries.keys() {
            if key.kind == kind {
                sources.insert(key.resolved_source.clone());
            }
        }
        let mut out = Vec::with_capacity(sources.len());
        for src in sources {
            self.bump_dependency_revision(&src);
            out.push(src);
        }
        self.entries.retain(|k, _| k.kind != kind);
        self.access_seq.retain(|k, _| k.kind != kind);
        out
    }

    pub fn state(&self, key: &TypedAssetKey) -> Option<&AssetResidencyState> {
        self.entries.get(key)
    }

    /// Returns `true` if a load/compile attempt may proceed on `frame`.
    /// Rejects already resident/pending assets, same-frame duplicate failures, and keys
    /// whose failed attempts have reached [`MAX_ASSET_LOAD_RETRIES`].
    pub fn can_attempt(&self, key: &TypedAssetKey, frame: u64) -> bool {
        match self.entries.get(key) {
            None => true,
            Some(AssetResidencyState::Resident { .. }) => false,
            Some(AssetResidencyState::Pending { .. }) => false,
            Some(AssetResidencyState::Failed {
                attempts,
                last_attempt_frame,
                ..
            }) => *attempts < MAX_ASSET_LOAD_RETRIES && frame > *last_attempt_frame,
        }
    }

    pub fn mark_pending(
        &mut self,
        key: TypedAssetKey,
        project_generation: u64,
        scene_generation: u64,
    ) {
        let prior_attempts = match self.entries.get(&key) {
            Some(AssetResidencyState::Failed { attempts, .. }) => *attempts,
            Some(AssetResidencyState::Pending { attempts, .. }) => *attempts,
            _ => 0,
        };
        self.access_seq.remove(&key);
        self.entries.insert(
            key,
            AssetResidencyState::Pending {
                attempts: prior_attempts.saturating_add(1),
                project_generation,
                scene_generation,
            },
        );
    }

    pub fn mark_resident(
        &mut self,
        key: TypedAssetKey,
        cpu_bytes: u64,
        gpu_bytes: u64,
        frame: u64,
    ) {
        self.next_access_seq = self.next_access_seq.wrapping_add(1);
        self.access_seq.insert(key.clone(), self.next_access_seq);
        self.entries.insert(
            key,
            AssetResidencyState::Resident {
                cpu_bytes,
                gpu_bytes,
                last_used_frame: frame,
            },
        );
    }

    pub fn touch(&mut self, key: &TypedAssetKey, frame: u64) {
        if let Some(AssetResidencyState::Resident {
            last_used_frame, ..
        }) = self.entries.get_mut(key)
        {
            *last_used_frame = frame;
            self.next_access_seq = self.next_access_seq.wrapping_add(1);
            self.access_seq.insert(key.clone(), self.next_access_seq);
        }
    }

    pub fn mark_failed(&mut self, key: TypedAssetKey, error: impl Into<String>, frame: u64) -> u32 {
        let next_attempts = match self.entries.get(&key) {
            Some(AssetResidencyState::Failed { attempts, .. }) => attempts.saturating_add(1),
            Some(AssetResidencyState::Pending { attempts, .. }) => *attempts,
            _ => 1,
        };
        self.access_seq.remove(&key);
        self.entries.insert(
            key,
            AssetResidencyState::Failed {
                attempts: next_attempts,
                last_error: error.into(),
                last_attempt_frame: frame,
            },
        );
        next_attempts
    }

    pub fn remove(&mut self, key: &TypedAssetKey) -> Option<AssetResidencyState> {
        self.access_seq.remove(key);
        self.entries.remove(key)
    }

    pub fn invalidate_matching(&mut self, predicate: impl Fn(&TypedAssetKey) -> bool) {
        self.entries.retain(|k, _| !predicate(k));
        self.access_seq.retain(|k, _| !predicate(k));
    }

    pub fn clear_project(&mut self, min_project_generation: u64) {
        self.entries
            .retain(|k, _| k.project_generation >= min_project_generation);
        self.access_seq
            .retain(|k, _| k.project_generation >= min_project_generation);
    }

    pub fn clear_all_entries(&mut self) {
        self.entries.clear();
        self.access_seq.clear();
    }

    pub fn record_stale_discarded(&mut self) {
        self.stale_completions_discarded = self.stale_completions_discarded.saturating_add(1);
    }

    /// Evicts least-recently-used resident assets until both CPU and GPU byte totals are within
    /// `self.budget` (optionally sparing `protect_key`), returning the evicted keys in eviction order.
    pub fn enforce_budget(&mut self, protect_key: Option<&TypedAssetKey>) -> Vec<TypedAssetKey> {
        let mut total_cpu = 0u64;
        let mut total_gpu = 0u64;
        let mut resident_count = 0usize;
        for state in self.entries.values() {
            if let AssetResidencyState::Resident {
                cpu_bytes,
                gpu_bytes,
                ..
            } = state
            {
                total_cpu = total_cpu.saturating_add(*cpu_bytes);
                total_gpu = total_gpu.saturating_add(*gpu_bytes);
                resident_count += 1;
            }
        }
        if total_cpu <= self.budget.max_cpu_bytes && total_gpu <= self.budget.max_gpu_bytes {
            return Vec::new();
        }
        if resident_count == 0 {
            return Vec::new();
        }

        let mut candidates: Vec<(u64, u64, TypedAssetKey, u64, u64)> =
            Vec::with_capacity(resident_count);
        for (k, state) in &self.entries {
            if protect_key.is_some_and(|pk| pk == k) {
                continue;
            }
            if let AssetResidencyState::Resident {
                cpu_bytes,
                gpu_bytes,
                last_used_frame,
            } = state
            {
                let seq = self.access_seq.get(k).copied().unwrap_or(0);
                candidates.push((*last_used_frame, seq, k.clone(), *cpu_bytes, *gpu_bytes));
            }
        }
        candidates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut evicted = Vec::new();
        for (_, _, key, cpu_b, gpu_b) in candidates {
            if total_cpu <= self.budget.max_cpu_bytes && total_gpu <= self.budget.max_gpu_bytes {
                break;
            }
            self.entries.remove(&key);
            self.access_seq.remove(&key);
            total_cpu = total_cpu.saturating_sub(cpu_b);
            total_gpu = total_gpu.saturating_sub(gpu_b);
            self.evicted_count = self.evicted_count.saturating_add(1);
            self.evicted_cpu_bytes = self.evicted_cpu_bytes.saturating_add(cpu_b);
            self.evicted_gpu_bytes = self.evicted_gpu_bytes.saturating_add(gpu_b);
            evicted.push(key);
        }
        evicted
    }

    pub fn stats(&self) -> AssetCacheStats {
        let mut out = AssetCacheStats {
            stale_completions_discarded: self.stale_completions_discarded,
            evicted_count: self.evicted_count,
            evicted_cpu_bytes: self.evicted_cpu_bytes,
            evicted_gpu_bytes: self.evicted_gpu_bytes,
            ..AssetCacheStats::default()
        };
        for state in self.entries.values() {
            match state {
                AssetResidencyState::Resident {
                    cpu_bytes,
                    gpu_bytes,
                    ..
                } => {
                    out.resident_count += 1;
                    out.total_cpu_bytes = out.total_cpu_bytes.saturating_add(*cpu_bytes);
                    out.total_gpu_bytes = out.total_gpu_bytes.saturating_add(*gpu_bytes);
                }
                AssetResidencyState::Pending { .. } => {
                    out.pending_count += 1;
                }
                AssetResidencyState::Failed { .. } => {
                    out.failed_count += 1;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_asset_keys_distinguish_project_kind_source_options_and_revision() {
        let k0 = TypedAssetKey::new(0, AssetCacheKind::Texture, "./assets\\hero.png", 1, 0);
        let k1 = TypedAssetKey::new(1, AssetCacheKind::Texture, "assets/hero.png", 1, 0);
        let k2 = TypedAssetKey::new(0, AssetCacheKind::UiImage, "assets/hero.png", 1, 0);
        let k3 = TypedAssetKey::new(0, AssetCacheKind::Texture, "assets/hero.png", 2, 0);
        let k4 = TypedAssetKey::new(0, AssetCacheKind::Texture, "assets/hero.png", 1, 1);

        assert_eq!(k0.resolved_source, "assets/hero.png");
        assert_ne!(k0, k1);
        assert_ne!(k0, k2);
        assert_ne!(k0, k3);
        assert_ne!(k0, k4);
        assert_ne!(k0.to_cache_id(), k1.to_cache_id());
        assert_ne!(k0.to_cache_id(), k2.to_cache_id());
        assert_ne!(k0.to_cache_id(), k3.to_cache_id());
        assert_ne!(k0.to_cache_id(), k4.to_cache_id());
    }

    #[test]
    fn residency_tracker_bounds_retries_and_resets_on_invalidation() {
        let mut tracker = AssetResidencyTracker::new();
        let key = TypedAssetKey::new(0, AssetCacheKind::Mesh, "assets/missing.glb", 0, 0);

        // Attempt 1 on frame 1 fails; same frame cannot immediately retry.
        assert!(tracker.can_attempt(&key, 1));
        assert_eq!(tracker.mark_failed(key.clone(), "not found", 1), 1);
        assert!(!tracker.can_attempt(&key, 1));

        // Attempt 2 on frame 2, Attempt 3 on frame 3.
        assert!(tracker.can_attempt(&key, 2));
        assert_eq!(tracker.mark_failed(key.clone(), "not found", 2), 2);
        assert!(tracker.can_attempt(&key, 3));
        assert_eq!(tracker.mark_failed(key.clone(), "not found", 3), 3);

        // Retry cap reached on frame 4+.
        assert!(!tracker.can_attempt(&key, 4));
        assert!(!tracker.can_attempt(&key, 100));
        assert_eq!(tracker.stats().failed_count, 1);

        // Invalidation bumps revision and evicts old failed entry.
        let next_rev = tracker.bump_dependency_revision("assets/missing.glb");
        tracker.invalidate_matching(|k| k.resolved_source == "assets/missing.glb");
        let repaired =
            TypedAssetKey::new(0, AssetCacheKind::Mesh, "assets/missing.glb", 0, next_rev);
        assert!(tracker.can_attempt(&repaired, 4));
        tracker.mark_resident(repaired.clone(), 512, 1024, 4);

        let st = tracker.stats();
        assert_eq!(st.failed_count, 0);
        assert_eq!(st.resident_count, 1);
        assert_eq!(st.total_cpu_bytes, 512);
        assert_eq!(st.total_gpu_bytes, 1024);
    }

    #[test]
    fn residency_budget_evicts_lru_entries_and_records_telemetry() {
        let mut tracker = AssetResidencyTracker::with_budget(AssetResidencyBudget::new(1000, 2000));
        let k1 = TypedAssetKey::new(0, AssetCacheKind::Texture, "assets/a.png", 0, 0);
        let k2 = TypedAssetKey::new(0, AssetCacheKind::Texture, "assets/b.png", 0, 0);
        let k3 = TypedAssetKey::new(0, AssetCacheKind::Texture, "assets/c.png", 0, 0);

        tracker.mark_resident(k1.clone(), 400, 800, 1);
        tracker.mark_resident(k2.clone(), 400, 800, 2);
        // Touch k1 on frame 3 so k2 becomes the LRU entry.
        tracker.touch(&k1, 3);
        tracker.mark_resident(k3.clone(), 400, 800, 3);

        let evicted = tracker.enforce_budget(Some(&k3));
        assert_eq!(evicted, vec![k2.clone()]);
        assert!(tracker.state(&k2).is_none());
        assert!(tracker.state(&k1).is_some());
        assert!(tracker.state(&k3).is_some());

        let st = tracker.stats();
        assert_eq!(st.resident_count, 2);
        assert_eq!(st.total_cpu_bytes, 800);
        assert_eq!(st.total_gpu_bytes, 1600);
        assert_eq!(st.evicted_count, 1);
        assert_eq!(st.evicted_cpu_bytes, 400);
        assert_eq!(st.evicted_gpu_bytes, 800);
    }
}
