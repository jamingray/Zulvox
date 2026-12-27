//! Reusable prefab (`prefabs/**/*.prefab.json`) storage, extraction, and atomic scene instantiation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use zulvox_contract::{
    Component, EntityDoc, PrefabDocument, SCHEMA_VERSION, apply_scene_patch, canonical_zero_f32,
    instantiate_prefab, is_builtin_asset, parse_prefab_json,
};
use zulvox_critic::{ValidationReport, validate_scene};

use crate::{
    META_DIR, StagedTransaction, StagedWrite, Workspace, WorkspaceError, normalize_rel_path,
};

const PREFABS_DIR: &str = "prefabs";
const PREFAB_SUFFIX: &str = ".prefab.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefabWriteOutcome {
    pub revision_id: String,
    pub path: String,
    pub id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrefabInstantiateOutcome {
    pub revision_id: String,
    pub scene_path: String,
    pub prefab_path: String,
    pub entity_ids: Vec<String>,
    pub inverse_patch: serde_json::Value,
    pub validation: ValidationReport,
}

fn normalize_prefab_path(rel_path: &str) -> Result<String, WorkspaceError> {
    let clean = normalize_rel_path(rel_path)?;
    if clean == META_DIR || clean.starts_with(&format!("{META_DIR}/")) {
        return Err(WorkspaceError::InvalidPath(rel_path.to_string()));
    }
    Ok(clean)
}

fn escape_json_pointer(token: &str) -> String {
    token.replace('~', "~0").replace('/', "~1")
}

fn collect_entity_asset_keys(entity: &EntityDoc, out: &mut BTreeSet<String>) {
    for comp in entity.components.0.values() {
        match comp {
            Component::Mesh(mesh) => {
                out.insert(mesh.asset.clone());
                if let Some(ref mat) = mesh.material {
                    out.insert(mat.clone());
                }
                if let Some(ref shader) = mesh.shader {
                    out.insert(shader.clone());
                }
            }
            Component::Terrain(tc) => {
                for layer in &tc.splat_layers {
                    if let Some(ref a) = layer.albedo_map {
                        out.insert(a.clone());
                    }
                    if let Some(ref n) = layer.normal_map {
                        out.insert(n.clone());
                    }
                }
            }
            Component::GpuParticles(gp) => {
                if let Some(ref tex) = gp.texture {
                    out.insert(tex.clone());
                }
            }
            Component::PostFxVolume(pv) => {
                if let Some(ref lut) = pv.lut_asset {
                    out.insert(lut.clone());
                }
            }
            Component::Sprite(sprite) => {
                if let Some(ref asset) = sprite.asset {
                    out.insert(asset.clone());
                }
                if let Some(ref nm) = sprite.normal_map {
                    out.insert(nm.clone());
                }
            }
            Component::Tilemap(tilemap) => {
                out.insert(tilemap.tileset.clone());
                if let Some(ref nt) = tilemap.normal_tileset {
                    out.insert(nt.clone());
                }
            }
            Component::Audio(audio) => {
                out.insert(audio.asset.clone());
            }
            Component::Vfx(vfx) => {
                if let Some(ref preset) = vfx.preset {
                    out.insert(preset.clone());
                }
            }
            Component::Animator(anim) => {
                if let Some(ref graph) = anim.graph {
                    out.insert(graph.clone());
                }
            }
            Component::Decal(decal) => {
                if let Some(ref tex) = decal.texture {
                    out.insert(tex.clone());
                }
            }
            Component::Sequencer(seq) => {
                out.insert(seq.sequence.clone());
            }
            Component::AdaptiveMusic(music) => {
                for stem in &music.stems {
                    out.insert(stem.asset.clone());
                }
            }
            Component::Behavior(bh) => {
                out.insert(bh.tree.clone());
            }
            Component::Dialogue(dlg) => {
                out.insert(dlg.graph.clone());
            }
            Component::SpriteAnimator(sa) => {
                out.insert(sa.sheet.clone());
            }
            Component::Inventory(inv) => {
                out.insert(inv.database.clone());
            }
            Component::Destructible(d) => {
                if let Some(ref db) = d.loot_database {
                    out.insert(db.clone());
                }
                if let Some(ref sm) = d.shard_mesh {
                    out.insert(sm.clone());
                }
            }
            Component::Stats(_)
            | Component::Hitbox(_)
            | Component::Hurtbox(_)
            | Component::ForceVolume(_)
            | Component::Vehicle(_) => {}
            Component::StreamVolume(_) => {}
            Component::Foliage(fol) => {
                out.insert(fol.asset.clone());
                if let Some(ref mat) = fol.material {
                    out.insert(mat.clone());
                }
            }
            Component::AudioZone(_)
            | Component::Camera(_)
            | Component::Collider(_)
            | Component::RigidBody(_)
            | Component::Controller(_)
            | Component::Light(_)
            | Component::Spawn(_)
            | Component::Goal(_)
            | Component::Trigger(_)
            | Component::Script(_)
            | Component::Hud(_)
            | Component::NavAgent(_)
            | Component::Light2d(_)
            | Component::Parallax2d(_)
            | Component::Joint(_)
            | Component::ReflectionProbe(_)
            | Component::Trail(_)
            | Component::FogVolume(_)
            | Component::NavObstacle(_)
            | Component::NavLink(_)
            | Component::NavCostZone(_)
            | Component::Spline(_)
            | Component::VirtualCamera(_)
            | Component::BoneSocket(_) => {}
        }
    }
}

fn validate_prefab_doc(prefab: &PrefabDocument) -> Result<PrefabDocument, WorkspaceError> {
    let mut doc = prefab.clone();
    if doc.schema_version == 0 {
        doc.schema_version = SCHEMA_VERSION;
    } else if doc.schema_version != SCHEMA_VERSION {
        return Err(WorkspaceError::InvalidPrefab(format!(
            "unsupported prefab schemaVersion {} (expected {SCHEMA_VERSION})",
            doc.schema_version
        )));
    }
    if doc.id.trim().is_empty() {
        return Err(WorkspaceError::InvalidPrefab(
            "prefab id must not be empty".to_string(),
        ));
    }
    if doc.name.trim().is_empty() {
        return Err(WorkspaceError::InvalidPrefab(
            "prefab name must not be empty".to_string(),
        ));
    }
    let mut seen_ids = BTreeSet::new();
    for ent in &doc.entities {
        if !seen_ids.insert(ent.id.as_str()) {
            return Err(WorkspaceError::InvalidPrefab(format!(
                "duplicate entity id '{}' in prefab '{}'",
                ent.id, doc.id
            )));
        }
    }
    let serialized = serde_json::to_string_pretty(&doc)?;
    parse_prefab_json(&serialized)
        .map_err(|e| WorkspaceError::InvalidPrefab(format!("prefab '{}': {e}", doc.id)))?;
    Ok(doc)
}

impl Workspace {
    /// Lists all `prefabs/**/*.prefab.json` files inside the project (POSIX relative paths, sorted).
    pub fn list_prefabs(&self) -> Result<Vec<String>, WorkspaceError> {
        let dir = self.root.join(PREFABS_DIR);
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.walk_prefabs(&dir, &mut out)?;
        out.sort();
        Ok(out)
    }

    fn walk_prefabs(&self, dir: &Path, out: &mut Vec<String>) -> Result<(), WorkspaceError> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let name = entry.file_name();
            if path.is_dir() {
                self.walk_prefabs(&path, out)?;
            } else if let Some(fname) = name.to_str()
                && fname.ends_with(PREFAB_SUFFIX)
                && let Ok(rel) = path.strip_prefix(&self.root)
            {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        Ok(())
    }

    /// Reads and strictly parses a prefab document at a safe project-relative path.
    pub fn read_prefab(&self, rel_path: &str) -> Result<PrefabDocument, WorkspaceError> {
        let clean = normalize_prefab_path(rel_path)?;
        let full = self.root.join(&clean);
        if !full.is_file() {
            return Err(WorkspaceError::PrefabMissing(clean));
        }
        let raw = fs::read_to_string(&full)?;
        parse_prefab_json(&raw).map_err(|e| WorkspaceError::InvalidPrefab(format!("{clean}: {e}")))
    }

    /// Validates and writes a prefab JSON file atomically as a revertible text-file revision.
    pub fn write_prefab(
        &mut self,
        rel_path: &str,
        prefab: &PrefabDocument,
        actor: &str,
        summary: &str,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        self.write_prefab_with_expected(rel_path, prefab, actor, summary, None)
    }

    pub fn write_prefab_with_expected(
        &mut self,
        rel_path: &str,
        prefab: &PrefabDocument,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        let clean = normalize_prefab_path(rel_path)?;
        let validated = validate_prefab_doc(prefab)?;
        let _lock = self.begin_locked_transaction(expected_revision)?;
        self.write_prefab_locked(&clean, &validated, actor, summary)
    }

    fn write_prefab_locked(
        &mut self,
        clean: &str,
        validated: &PrefabDocument,
        actor: &str,
        summary: &str,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        let canonical = serde_json::to_string_pretty(validated)?;
        let full = self.root.join(clean);
        let prev = if full.is_file() {
            Some(fs::read_to_string(&full)?)
        } else {
            None
        };

        let mut prev_files = BTreeMap::new();
        prev_files.insert(clean.to_string(), prev);
        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "prefab.write".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: clean.to_string(),
                new_bytes: format!("{canonical}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: BTreeMap::new(),
            previous_text_files: prev_files,
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;

        Ok(PrefabWriteOutcome {
            revision_id,
            path: clean.to_string(),
            id: validated.id.clone(),
        })
    }

    /// Extracts selected scene entities and their referenced `scene.assets`, rebases child
    /// positions relative to the first entity so the prefab root sits at `[0, 0, 0]`, and writes
    /// the resulting prefab via [`Self::write_prefab`].
    #[allow(clippy::too_many_arguments)]
    pub fn create_prefab_from_entities(
        &mut self,
        id: &str,
        name: &str,
        rel_path: &str,
        entity_ids: &[String],
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        self.create_prefab_from_entities_with_expected(
            id, name, rel_path, entity_ids, scene_path, actor, summary, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_prefab_from_entities_with_expected(
        &mut self,
        id: &str,
        name: &str,
        rel_path: &str,
        entity_ids: &[String],
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        if entity_ids.is_empty() {
            return Err(WorkspaceError::InvalidPrefab(
                "entity_ids must not be empty".to_string(),
            ));
        }
        let clean = normalize_prefab_path(rel_path)?;
        let _lock = self.begin_locked_transaction(expected_revision)?;

        let scene = self.read_scene(scene_path)?;
        let mut selected_ids = BTreeSet::new();
        let mut entities = Vec::with_capacity(entity_ids.len());
        for eid in entity_ids {
            if !selected_ids.insert(eid.as_str()) {
                return Err(WorkspaceError::InvalidPrefab(format!(
                    "duplicate entity id '{eid}' in selection"
                )));
            }
            let ent = scene
                .entity(eid)
                .ok_or_else(|| WorkspaceError::EntityMissing(eid.clone()))?;
            entities.push(ent.clone());
        }

        let root_pos = entities[0].transform.position;
        let mut asset_keys = BTreeSet::new();
        for (idx, ent) in entities.iter_mut().enumerate() {
            collect_entity_asset_keys(ent, &mut asset_keys);
            ent.prefab = None;
            if idx == 0 {
                ent.parent = None;
                ent.transform.position = [0.0, 0.0, 0.0];
            } else {
                if let Some(ref parent) = ent.parent
                    && !selected_ids.contains(parent.as_str())
                {
                    ent.parent = None;
                }
                ent.transform.position = [
                    canonical_zero_f32(ent.transform.position[0] - root_pos[0]),
                    canonical_zero_f32(ent.transform.position[1] - root_pos[1]),
                    canonical_zero_f32(ent.transform.position[2] - root_pos[2]),
                ];
            }
        }

        let mut assets = BTreeMap::new();
        for key in asset_keys {
            if !is_builtin_asset(&key)
                && let Some(decl) = scene.assets.get(&key)
            {
                assets.insert(key, decl.clone());
            }
        }

        let prefab = PrefabDocument {
            schema_version: SCHEMA_VERSION,
            id: id.to_string(),
            name: name.to_string(),
            description: None,
            assets,
            entities,
        };
        let validated = validate_prefab_doc(&prefab)?;
        self.write_prefab_locked(&clean, &validated, actor, summary)
    }

    /// Instantiates a prefab into a scene via an atomic critic-validated RFC 6902 patch revision,
    /// merging any missing declared assets and appending the instantiated entities.
    #[allow(clippy::too_many_arguments)]
    pub fn instantiate_prefab_into_scene(
        &mut self,
        prefab_rel_path: &str,
        instance_prefix: &str,
        position: [f32; 3],
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
        overrides: Option<&BTreeMap<String, serde_json::Value>>,
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
    ) -> Result<PrefabInstantiateOutcome, WorkspaceError> {
        self.instantiate_prefab_into_scene_with_expected(
            prefab_rel_path,
            instance_prefix,
            position,
            rotation,
            scale,
            overrides,
            scene_path,
            actor,
            summary,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn instantiate_prefab_into_scene_with_expected(
        &mut self,
        prefab_rel_path: &str,
        instance_prefix: &str,
        position: [f32; 3],
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
        overrides: Option<&BTreeMap<String, serde_json::Value>>,
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<PrefabInstantiateOutcome, WorkspaceError> {
        if instance_prefix.trim().is_empty() {
            return Err(WorkspaceError::InvalidPrefab(
                "instance_prefix must not be empty".to_string(),
            ));
        }

        let _lock = self.begin_locked_transaction(expected_revision)?;

        let prefab_clean = normalize_prefab_path(prefab_rel_path)?;
        let prefab = self.read_prefab(&prefab_clean)?;
        if prefab.entities.is_empty() {
            return Err(WorkspaceError::InvalidPrefab(format!(
                "prefab '{prefab_clean}' contains no entities"
            )));
        }

        let scene_rel = normalize_rel_path(scene_path.unwrap_or(&self.head.active_scene))?;
        let original = self.read_scene(Some(&scene_rel))?;

        let instantiated = instantiate_prefab(
            &prefab,
            instance_prefix,
            position,
            rotation,
            scale,
            overrides,
            Some(&prefab_clean),
        );

        let mut seen_new_ids = BTreeSet::new();
        for ent in &instantiated.entities {
            if original.entity(&ent.id).is_some() || !seen_new_ids.insert(ent.id.as_str()) {
                return Err(WorkspaceError::EntityExists(ent.id.clone()));
            }
        }

        let mut ops = Vec::new();
        for (key, decl) in &instantiated.assets {
            if !original.assets.contains_key(key) {
                ops.push(serde_json::json!({
                    "op": "add",
                    "path": format!("/assets/{}", escape_json_pointer(key)),
                    "value": decl
                }));
            }
        }
        let mut entity_ids = Vec::with_capacity(instantiated.entities.len());
        for ent in &instantiated.entities {
            entity_ids.push(ent.id.clone());
            ops.push(serde_json::json!({
                "op": "add",
                "path": "/entities/-",
                "value": ent
            }));
        }

        let patch_doc = serde_json::Value::Array(ops);
        let outcome = apply_scene_patch(&original, &patch_doc)?;
        let report = validate_scene(&outcome.scene, Some(&self.root), Some(&self.manifest));
        if !report.ok {
            return Err(WorkspaceError::ValidationRefused(report));
        }

        let canonical = outcome.scene.to_canonical_json()?;
        let mut inv = BTreeMap::new();
        inv.insert(scene_rel.clone(), outcome.inverse_patch.clone());

        let revision_id = self.commit_staged_transaction_locked(StagedTransaction {
            actor: actor.to_string(),
            action: "prefab.instantiate".to_string(),
            summary: summary.to_string(),
            writes: vec![StagedWrite {
                path: scene_rel.clone(),
                new_bytes: format!("{canonical}\n").into_bytes(),
                pre_write_disk_bytes: None,
            }],
            moves: Vec::new(),
            deletes: Vec::new(),
            inverse_patches: inv,
            previous_text_files: BTreeMap::new(),
            reverted_revision: None,
            next_active_scene: None,
            next_manifest: None,
        })?;

        Ok(PrefabInstantiateOutcome {
            revision_id,
            scene_path: scene_rel,
            prefab_path: prefab_clean,
            entity_ids,
            inverse_patch: outcome.inverse_patch,
            validation: report,
        })
    }
}
