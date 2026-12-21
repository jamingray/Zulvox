use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Deterministic ChaCha8 RNG keyed strictly by `(world_seed, stream_id, tick, draw_index)`.
///
/// Guarantees reproducible draws regardless of entity declaration order or wall-clock time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeterministicRng {
    pub seed: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    fn generator(&self, stream_id: &str, tick: u64, draw_index: u64) -> ChaCha8Rng {
        let mut hasher = Sha256::new();
        hasher.update(self.seed.to_le_bytes());
        hasher.update(stream_id.as_bytes());
        hasher.update(b":");
        hasher.update(tick.to_le_bytes());
        hasher.update(draw_index.to_le_bytes());
        let bytes = hasher.finalize();
        let mut key = [0u8; 32];
        key.copy_from_slice(&bytes[..32]);
        ChaCha8Rng::from_seed(key)
    }

    pub fn next_u64(&self, stream_id: &str, tick: u64, draw_index: u64) -> u64 {
        self.generator(stream_id, tick, draw_index).next_u64()
    }

    /// Returns a deterministic float in `[0.0, 1.0)`.
    pub fn next_f32(&self, stream_id: &str, tick: u64, draw_index: u64) -> f32 {
        let v = self.next_u64(stream_id, tick, draw_index) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    /// Returns a deterministic 53-bit precision float in `[0.0, 1.0)` (for JS `Math.random`).
    pub fn next_f64(&self, stream_id: &str, tick: u64, draw_index: u64) -> f64 {
        let v = self.next_u64(stream_id, tick, draw_index) >> 11;
        (v as f64) / ((1u64 << 53) as f64)
    }
}
