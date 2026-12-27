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

    pub fn remove(&mut self, item_id: &str, count: u32) -> u32 {
        self.remove_and_cleanup(item_id, count).0
    }

    /// Removes up to `count` units of `item_id` and unequips any slot holding `item_id`
    /// if the last stack was removed (`count(item_id) == 0`).
    ///
    /// Returns `(removed_count, unequipped_slots)` where `unequipped_slots` contains
    /// `(slot, item_id)` pairs in deterministic slot order.
    pub fn remove_and_cleanup(
        &mut self,
        item_id: &str,
        mut count: u32,
    ) -> (u32, Vec<(String, String)>) {
        if count == 0 {
            return (0, Vec::new());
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
        let mut unequipped = Vec::new();
        if removed > 0 && self.count(item_id) == 0 {
            let slots: Vec<String> = self
                .equipped
                .iter()
                .filter(|&(_, eq_item)| eq_item == item_id)
                .map(|(slot, _)| slot.clone())
                .collect();
            for slot in slots {
                if let Some(eq_item) = self.equipped.remove(&slot) {
                    unequipped.push((slot, eq_item));
                }
            }
        }
        (removed, unequipped)
    }

    /// Returns `true` when `item_id` is currently owned (`count >= 1`) and compatible with `slot`
    /// under `db` (if a database is loaded, `item_id` must exist with `equip_slot == Some(slot)`).
    pub fn can_equip(&self, slot: &str, item_id: &str, db: Option<&ItemDatabaseDocument>) -> bool {
        if slot.trim().is_empty() || item_id.trim().is_empty() {
            return false;
        }
        if self.count(item_id) == 0 {
            return false;
        }
        if let Some(db) = db {
            let Some(def) = db.items.iter().find(|i| i.id == item_id) else {
                return false;
            };
            if def.equip_slot.as_deref() != Some(slot) {
                return false;
            }
        }
        true
    }

    /// Equips an owned `item_id` into `slot` after validating ownership and slot compatibility.
    ///
    /// Equipped items remain in `self.items` (`count >= 1`). Returns `false` without mutating
    /// `self.equipped` if the item is unowned, unknown in `db`, or incompatible with `slot`.
    pub fn equip(&mut self, slot: &str, item_id: &str, db: Option<&ItemDatabaseDocument>) -> bool {
        if !self.can_equip(slot, item_id, db) {
            return false;
        }
        self.equipped.insert(slot.to_string(), item_id.to_string());
        true
    }

    /// Unequips whatever item is currently in `slot`, returning its item ID if present.
    pub fn unequip(&mut self, slot: &str) -> Option<String> {
        self.equipped.remove(slot)
    }

    /// Grants `count.max(1)` of `item_id` (subject to inventory capacity) and then attempts
    /// to equip it into `slot`.
    pub fn grant_and_equip(
        &mut self,
        slot: &str,
        item_id: &str,
        count: u32,
        db: Option<&ItemDatabaseDocument>,
    ) -> bool {
        let _ = self.add(item_id, count.max(1), db);
        self.equip(slot, item_id, db)
    }

    /// Removes any equipped slots whose item currently has `count(item_id) == 0`.
    ///
    /// Returns the removed `(slot, item_id)` pairs in deterministic slot order.
    pub fn prune_unowned_equipped(&mut self) -> Vec<(String, String)> {
        let unowned_slots: Vec<String> = self
            .equipped
            .iter()
            .filter(|&(_, item_id)| self.count(item_id) == 0)
            .map(|(slot, _)| slot.clone())
            .collect();
        let mut removed = Vec::with_capacity(unowned_slots.len());
        for slot in unowned_slots {
            if let Some(item_id) = self.equipped.remove(&slot) {
                removed.push((slot, item_id));
            }
        }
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
