use serde::{Deserialize, Serialize};
use zulvox_contract::SaveSlotDocument;

use crate::world::{AudioCue, AudioDspCommand, RumbleCommand};

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EffectKey {
    pub tick: u64,
    pub source: String,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfirmedAchievement {
    pub seq: u64,
    pub tick: u64,
    pub id: String,
    #[serde(default)]
    pub data: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum IrreversibleEffect {
    SaveWrite {
        slot: String,
        document: SaveSlotDocument,
    },
    SaveDelete {
        slot: String,
    },
    AchievementUnlock {
        id: String,
        data: serde_json::Value,
    },
    AudioCue {
        cue: AudioCue,
    },
    AudioDsp {
        command: AudioDspCommand,
    },
    Haptic {
        command: RumbleCommand,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EffectConfirmationMode {
    /// Non-rollback local execution: effects commit/emit immediately (default, preserves Wave 1 behavior).
    #[default]
    Immediate,
    /// Rollback-enabled execution: irreversible effects buffer per `(tick, source, sequence)`
    /// until `confirm_effects_up_to(confirmed_tick)` is called.
    SpeculativeRollback,
}
