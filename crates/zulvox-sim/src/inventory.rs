//! Deterministic Inventory, Equipment & ChaCha8 Loot Table helpers (`v3.2.0`, `GAP-RPG2`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use zulvox_contract::{InventoryComponent, InventoryStack, ItemDatabaseDocument};

use crate::rng::DeterministicRng;

/// Snapshotted runtime inventory state (hashed under `StateDigest` tag `0xAA`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InventoryRuntimeState {
    pub database: String,
    pub capacity: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<InventoryStack>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub equipped: BTreeMap<String, String>,
}

impl InventoryRuntimeState {
    pub fn from_component(c: &InventoryComponent) -> Self {
        Self {
            database: c.database.clone(),
            capacity: c.capacity.max(1),
            items: c.items.clone(),
            equipped: c.equipped.clone(),
        }
    }

    pub fn count(&self, item_id: &str) -> u32 {
        self.items
            .iter()
            .filter(|s| s.item == item_id)
            .map(|s| s.count)
            .fold(0u32, u32::saturating_add)
    }

    pub fn total_count(&self) -> u32 {
        self.items
            .iter()
            .map(|s| s.count)
            .fold(0u32, u32::saturating_add)
    }

    pub fn add(&mut self, item_id: &str, mut count: u32, db: Option<&ItemDatabaseDocument>) -> u32 {
        if count == 0 || item_id.trim().is_empty() {
            return 0;
        }
        let (stackable, max_stack) = db
            .and_then(|d| d.items.iter().find(|i| i.id == item_id))
            .map(|i| {
                (
                    i.stackable,
                    if i.stackable { i.max_stack.max(1) } else { 1 },
                )
            })
            .unwrap_or((true, 99));

        let mut added = 0u32;
        if stackable {
            for stack in &mut self.items {
                if stack.item == item_id && stack.count < max_stack {
                    let take = (max_stack - stack.count).min(count);
                    stack.count += take;
                    count -= take;
                    added += take;
                    if count == 0 {
                        return added;
                    }
                }
            }
        }
        while count > 0 && (self.items.len() as u32) < self.capacity {
            let take = count.min(max_stack);
            self.items.push(InventoryStack {
                item: item_id.to_string(),
                count: take,
            });
            count -= take;
            added += take;
        }
        added
    }

    pub fn remove(&mut self, item_id: &str, mut count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        let mut removed = 0u32;
        for stack in &mut self.items {
            if stack.item == item_id {
                let take = stack.count.min(count);
                stack.count -= take;
                count -= take;
                removed += take;
                if count == 0 {
                    break;
                }
            }
        }
        self.items.retain(|s| s.count > 0);
        removed
    }

    pub fn stat_bonus(&self, stat_key: &str, db: Option<&ItemDatabaseDocument>) -> f32 {
        let Some(db) = db else {
            return 0.0;
        };
        let mut total = 0.0f32;
        for item_id in self.equipped.values() {
            if let Some(def) = db.items.iter().find(|i| &i.id == item_id)
                && let Some(&bonus) = def.stat_modifiers.get(stat_key)
            {
                total += bonus;
            }
        }
        total
    }
}

/// Deterministically rolls a named loot table from `db` using ChaCha8 RNG.
pub fn roll_loot_table(
    db: &ItemDatabaseDocument,
    table_id: &str,
    rng: &DeterministicRng,
    stream_id: &str,
    tick: u64,
) -> Vec<InventoryStack> {
    let Some(table) = db.loot_tables.iter().find(|t| t.id == table_id) else {
        return Vec::new();
    };
    let valid_entries: Vec<_> = table
        .entries
        .iter()
        .filter(|e| e.weight.is_finite() && e.weight > 0.0 && e.max_count >= e.min_count)
        .collect();
    if valid_entries.is_empty() {
        return Vec::new();
    }
    let total_weight: f32 = valid_entries.iter().map(|e| e.weight).sum();
    if total_weight <= 0.0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut draw = 0u64;
    for _ in 0..table.rolls {
        let target = rng.next_f32(stream_id, tick, draw) * total_weight;
        draw += 1;
        let mut acc = 0.0f32;
        let mut picked = valid_entries.last().copied().unwrap();
        for entry in &valid_entries {
            acc += entry.weight;
            if target <= acc {
                picked = entry;
                break;
            }
        }
        let span = picked.max_count.saturating_sub(picked.min_count);
        let qty = if span == 0 {
            picked.min_count
        } else {
            let r = rng.next_u64(stream_id, tick, draw);
            draw += 1;
            picked.min_count + (r % (span as u64 + 1)) as u32
        };
        out.push(InventoryStack {
            item: picked.item.clone(),
            count: qty.max(1),
        });
    }
    out
}
