//! Unified terrain preparation and synchronization across sim, physics, and nav (`G5`).

use std::sync::Arc;

use zulvox_contract::{TerrainComponent, TransformDoc};
use zulvox_terrain::{PreparedTerrain, evaluate_terrain, transform_to_mat4};

use crate::world::World;

/// Evaluates `terrain` once into an `Arc<HeightfieldGrid>`, wraps it in a [`PreparedTerrain`]
/// at `world_transform`, updates `world.prepared_terrains` and `world.terrain_grids`, registers
/// the Rapier heightfield via `PhysicsWorld::add_prepared_terrain_entity`, and bumps
/// `nav_revision` via `world.invalidate_nav()`.
pub fn prepare_terrain_entity(
    world: &mut World,
    id: &str,
    world_transform: &TransformDoc,
    terrain: &TerrainComponent,
) -> PreparedTerrain {
    let grid = Arc::new(evaluate_terrain(terrain));
    let prepared = PreparedTerrain::new(grid, world_transform);
    install_prepared_terrain(world, id, prepared.clone());
    prepared
}

/// Rebuilds the transform matrices of an already-prepared terrain entity when its composed
/// `world_transform` changes (e.g., parented/translated/rotated terrain), reusing the existing
/// `Arc<HeightfieldGrid>` when present without re-evaluating terrain noise.
///
/// Returns `true` if the prepared terrain matrix changed and physics/nav were updated.
pub fn sync_terrain_entity_transform(
    world: &mut World,
    id: &str,
    world_transform: &TransformDoc,
    terrain: &TerrainComponent,
) -> bool {
    let target_mat = transform_to_mat4(world_transform);
    if let Some(existing) = world.prepared_terrains.get(id)
        && existing.world_matrix == target_mat
    {
        return false;
    }
    let grid = if let Some(existing) = world.prepared_terrains.get(id) {
        Arc::clone(&existing.grid)
    } else {
        Arc::new(evaluate_terrain(terrain))
    };
    let prepared = PreparedTerrain::new(grid, world_transform);
    install_prepared_terrain(world, id, prepared);
    true
}

fn install_prepared_terrain(world: &mut World, id: &str, prepared: PreparedTerrain) {
    world
        .terrain_grids
        .insert(id.to_string(), (*prepared.grid).clone());
    world.physics.add_prepared_terrain_entity(id, &prepared);
    world.prepared_terrains.insert(id.to_string(), prepared);
    world.invalidate_nav();
}

/// Removes terrain state for `id` from `prepared_terrains` and `terrain_grids`.
pub fn remove_terrain_entity(world: &mut World, id: &str) -> bool {
    let removed_prep = world.prepared_terrains.remove(id).is_some();
    let removed_grid = world.terrain_grids.remove(id).is_some();
    removed_prep || removed_grid
}
