//! Async HTTP client for the loopback Zulvox workspace service.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zulvox_contract::{
    AssetGenRequest, AssetGenResult, EntityDoc, ProjectManifest, SceneDocument, TransformDoc,
};
use zulvox_critic::ValidationReport;

use crate::service::{
    AppendNoteRequest, CreatePrefabRequest, EntityAddRequest, EntityDeleteRequest,
    EntitySetComponentRequest, ImportAssetRequest, InstantiatePrefabRequest, PresenceEntry,
    PresenceHeartbeatRequest, PresenceLeaveRequest, RenameAssetRequest, RevertRequest,
    RunAssetGenRequest, ScenePatchRequest, ServiceDiscovery, SetEntityTransformRequest,
    SetStringRequest, WriteBinaryAssetRequest, WriteJsonAssetRequest, WriteScriptRequest,
    discovery_path,
};
use crate::{
    AssetRenameReport, EditOutcome, ImportAssetOptions, ImportAssetResult, JournalEntry, NoteEntry,
    PrefabInstantiateOutcome, PrefabWriteOutcome, RevisionRecord, ScriptWriteOutcome,
    WorkspaceError,
};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);
const DISCOVER_TIMEOUT: Duration = Duration::from_millis(750);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HealthResponse {
    pub ok: bool,
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_revision: Option<String>,
    pub active_scene: String,
    pub project_root: String,
    pub presence_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneResponse {
    pub scene: SceneDocument,
    pub scene_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_revision: Option<String>,
    pub manifest: ProjectManifest,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivityResponse {
    pub entries: Vec<JournalEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_revision: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NotesResponse {
    pub entries: Vec<NoteEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceResponse {
    pub entries: Vec<PresenceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceHeartbeatResponse {
    pub ok: bool,
    pub entry: PresenceEntry,
    pub entries: Vec<PresenceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresenceLeaveResponse {
    pub ok: bool,
    pub removed: bool,
    pub entries: Vec<PresenceEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RevertResponse {
    pub revision_id: String,
    pub reverted_revision: String,
    pub summary: String,
    pub changed_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetStringResponse {
    pub ok: bool,
    pub revision_id: String,
    pub locale: String,
    pub key: String,
    pub value: String,
    pub path: String,
}

#[derive(Debug, Clone)]
pub struct WorkspaceServiceClient {
    http_url: String,
    ws_url: String,
    token: Option<String>,
    http: reqwest::Client,
}

impl WorkspaceServiceClient {
    pub fn from_url(http_url: impl Into<String>) -> Self {
        let http_url = http_url.into().trim_end_matches('/').to_string();
        let ws_url = derive_ws_url(&http_url);
        let http = reqwest::Client::builder()
            .timeout(DEFAULT_TIMEOUT)
            .build()
            .unwrap_or_default();
        Self {
            http_url,
            ws_url,
            token: None,
            http,
        }
    }

    pub async fn discover(project_root: impl AsRef<Path>) -> Option<Self> {
        let disc_path = discovery_path(project_root.as_ref());
        let raw = fs::read_to_string(&disc_path).ok()?;
        let disc: ServiceDiscovery = serde_json::from_str(&raw).ok()?;
        let probe = reqwest::Client::builder()
            .timeout(DISCOVER_TIMEOUT)
            .build()
            .ok()?;
        let health_url = format!("{}/v1/health", disc.http_url.trim_end_matches('/'));
        let resp = probe.get(&health_url).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let health: HealthResponse = resp.json().await.ok()?;
        if !health.ok {
            return None;
        }
        let http = reqwest::Client::builder()
            .timeout(DEFAULT_TIMEOUT)
            .build()
            .ok()?;
        Some(Self {
            http_url: disc.http_url.trim_end_matches('/').to_string(),
            ws_url: disc.ws_url,
            token: Some(disc.token),
            http,
        })
    }

    pub fn http_url(&self) -> &str {
        &self.http_url
    }

    pub fn ws_url(&self) -> &str {
        &self.ws_url
    }

    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.http_url)
    }

    async fn decode<T: DeserializeOwned>(resp: reqwest::Response) -> Result<T, WorkspaceError> {
        let status = resp.status();
        if status.is_success() {
            Ok(resp.json::<T>().await?)
        } else {
            let body = resp.text().await.unwrap_or_default();
            if let Ok(val) = serde_json::from_str::<Value>(&body)
                && let Some(err_obj) = val.get("error")
                && let Some(code) = err_obj.get("code").and_then(|c| c.as_str())
            {
                let msg = err_obj
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("workspace service error")
                    .to_string();
                match code {
                    "conflict" => {
                        let expected = err_obj
                            .get("expectedRevision")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        let actual = err_obj
                            .get("actualRevision")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned);
                        return Err(WorkspaceError::Conflict {
                            expected,
                            actual,
                            detail: msg,
                        });
                    }
                    "scene_missing" => return Err(WorkspaceError::SceneMissing(msg)),
                    "entity_missing" => return Err(WorkspaceError::EntityMissing(msg)),
                    "revision_missing" => return Err(WorkspaceError::RevisionMissing(msg)),
                    "manifest_missing" => return Err(WorkspaceError::ManifestMissing(msg)),
                    "prefab_missing" => return Err(WorkspaceError::PrefabMissing(msg)),
                    "entity_exists" => return Err(WorkspaceError::EntityExists(msg)),
                    "cannot_revert" => return Err(WorkspaceError::CannotRevert(msg)),
                    "invalid_path" => return Err(WorkspaceError::InvalidPath(msg)),
                    "invalid_prefab" => return Err(WorkspaceError::InvalidPrefab(msg)),
                    "invalid_locale" => return Err(WorkspaceError::InvalidLocale(msg)),
                    "asset_gen_disabled" => return Err(WorkspaceError::AssetGenDisabled(msg)),
                    "asset_gen_provider_missing" => {
                        return Err(WorkspaceError::AssetGenProviderMissing(msg));
                    }
                    "asset_gen_failed" => return Err(WorkspaceError::AssetGenFailed(msg)),
                    "import_tool_missing" => return Err(WorkspaceError::ImportToolMissing(msg)),
                    "import_failed" => return Err(WorkspaceError::ImportFailed(msg)),
                    "validation_refused" => {
                        if let Some(v) = val.get("validation")
                            && let Ok(report) =
                                serde_json::from_value::<ValidationReport>(v.clone())
                        {
                            return Err(WorkspaceError::ValidationRefused(report));
                        }
                    }
                    _ => {}
                }
            }
            Err(WorkspaceError::Service(format!("HTTP {status}: {body}")))
        }
    }

    pub async fn health(&self) -> Result<HealthResponse, WorkspaceError> {
        let resp = self.http.get(self.url("/v1/health")).send().await?;
        Self::decode(resp).await
    }

    pub async fn scene(&self, scene: Option<&str>) -> Result<SceneResponse, WorkspaceError> {
        let url = match scene {
            Some(scene) => format!(
                "{}?scene={}",
                self.url("/v1/scene"),
                encode_query_component(scene)
            ),
            None => self.url("/v1/scene"),
        };
        let resp = self.http.get(url).send().await?;
        Self::decode(resp).await
    }

    pub async fn presence(&self) -> Result<PresenceResponse, WorkspaceError> {
        let resp = self.http.get(self.url("/v1/presence")).send().await?;
        Self::decode(resp).await
    }

    pub async fn heartbeat(
        &self,
        req: &PresenceHeartbeatRequest,
    ) -> Result<PresenceHeartbeatResponse, WorkspaceError> {
        let resp = self
            .http
            .post(self.url("/v1/presence/heartbeat"))
            .json(req)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn leave(&self, client_id: &str) -> Result<PresenceLeaveResponse, WorkspaceError> {
        let body = PresenceLeaveRequest {
            client_id: client_id.to_string(),
        };
        let resp = self
            .http
            .post(self.url("/v1/presence/leave"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn activity(&self, limit: usize) -> Result<ActivityResponse, WorkspaceError> {
        let resp = self
            .http
            .get(format!("{}?limit={limit}", self.url("/v1/activity")))
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn revision(&self, revision_id: &str) -> Result<RevisionRecord, WorkspaceError> {
        let resp = self
            .http
            .get(self.url(&format!("/v1/revision/{revision_id}")))
            .send()
            .await?;
        if resp.status().as_u16() == 404 {
            return Err(WorkspaceError::RevisionMissing(revision_id.to_string()));
        }
        Self::decode(resp).await
    }

    pub async fn patch_scene(
        &self,
        scene: Option<&str>,
        ops: &Value,
        actor: &str,
        summary: &str,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.patch_scene_with_expected(scene, ops, actor, summary, None, None)
            .await
    }

    pub async fn patch_scene_with_expected(
        &self,
        scene: Option<&str>,
        ops: &Value,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
        expected_entity_id: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let body = ScenePatchRequest {
            ops: ops.clone(),
            actor: actor.to_string(),
            summary: summary.to_string(),
            scene: scene.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
            expected_entity_id: expected_entity_id.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/scene/patch"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn set_entity_transform(
        &self,
        scene: Option<&str>,
        id: &str,
        transform: TransformDoc,
        actor: &str,
        summary: &str,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.set_entity_transform_with_expected(scene, id, transform, actor, summary, None)
            .await
    }

    pub async fn set_entity_transform_with_expected(
        &self,
        scene: Option<&str>,
        id: &str,
        transform: TransformDoc,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let body = SetEntityTransformRequest {
            id: id.to_string(),
            transform,
            actor: actor.to_string(),
            summary: Some(summary.to_string()),
            scene: scene.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/entity/set_transform"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn entity_add(
        &self,
        scene: Option<&str>,
        entity: &EntityDoc,
        actor: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_add_with_expected(scene, entity, actor, summary, None)
            .await
    }

    pub async fn entity_add_with_expected(
        &self,
        scene: Option<&str>,
        entity: &EntityDoc,
        actor: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let body = EntityAddRequest {
            entity: entity.clone(),
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/entity/add"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn entity_delete(
        &self,
        scene: Option<&str>,
        id: &str,
        actor: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_delete_with_expected(scene, id, actor, summary, None)
            .await
    }

    pub async fn entity_delete_with_expected(
        &self,
        scene: Option<&str>,
        id: &str,
        actor: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let body = EntityDeleteRequest {
            id: id.to_string(),
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/entity/delete"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn entity_set_component(
        &self,
        scene: Option<&str>,
        id: &str,
        component: &str,
        value: Value,
        actor: &str,
        summary: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        self.entity_set_component_with_expected(scene, id, component, value, actor, summary, None)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn entity_set_component_with_expected(
        &self,
        scene: Option<&str>,
        id: &str,
        component: &str,
        value: Value,
        actor: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<EditOutcome, WorkspaceError> {
        let body = EntitySetComponentRequest {
            id: id.to_string(),
            component: component.to_string(),
            value,
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/entity/set_component"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn write_script(
        &self,
        actor: &str,
        path: &str,
        content: &str,
        summary: Option<&str>,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let body = WriteScriptRequest {
            path: path.to_string(),
            content: content.to_string(),
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/script/write"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn write_json_asset(
        &self,
        path: &str,
        json_text: &str,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let body = WriteJsonAssetRequest {
            path: path.to_string(),
            json_text: json_text.to_string(),
            actor: actor.to_string(),
            summary: summary.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/asset/json/write"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn rename_asset(
        &self,
        actor: &str,
        old_path: &str,
        new_path: &str,
        expected_revision: Option<&str>,
    ) -> Result<AssetRenameReport, WorkspaceError> {
        let body = RenameAssetRequest {
            old_path: old_path.to_string(),
            new_path: new_path.to_string(),
            actor: actor.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/asset/rename"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn write_binary_asset(
        &self,
        path: &str,
        bytes: &[u8],
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<ScriptWriteOutcome, WorkspaceError> {
        let body = WriteBinaryAssetRequest {
            path: path.to_string(),
            data_hex: hex::encode(bytes),
            actor: actor.to_string(),
            summary: summary.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/asset/binary/write"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn create_prefab_from_entities(
        &self,
        id: &str,
        name: &str,
        rel_path: &str,
        entity_ids: &[String],
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<PrefabWriteOutcome, WorkspaceError> {
        let body = CreatePrefabRequest {
            id: id.to_string(),
            name: name.to_string(),
            path: rel_path.to_string(),
            entity_ids: entity_ids.to_vec(),
            scene: scene_path.map(ToOwned::to_owned),
            actor: actor.to_string(),
            summary: Some(summary.to_string()),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/prefab/create"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn instantiate_prefab(
        &self,
        prefab_rel_path: &str,
        instance_prefix: &str,
        position: [f32; 3],
        rotation: Option<[f32; 4]>,
        scale: Option<[f32; 3]>,
        overrides: Option<&BTreeMap<String, Value>>,
        scene_path: Option<&str>,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<PrefabInstantiateOutcome, WorkspaceError> {
        let body = InstantiatePrefabRequest {
            prefab_path: prefab_rel_path.to_string(),
            instance_prefix: instance_prefix.to_string(),
            position,
            rotation,
            scale,
            overrides: overrides.cloned(),
            scene: scene_path.map(ToOwned::to_owned),
            actor: actor.to_string(),
            summary: Some(summary.to_string()),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/prefab/instantiate"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn set_string(
        &self,
        locale: &str,
        key: &str,
        value: &str,
        actor: &str,
        summary: &str,
        expected_revision: Option<&str>,
    ) -> Result<SetStringResponse, WorkspaceError> {
        let body = SetStringRequest {
            locale: locale.to_string(),
            key: key.to_string(),
            value: value.to_string(),
            actor: actor.to_string(),
            summary: Some(summary.to_string()),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/strings/set"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn run_asset_gen_hook(
        &self,
        req: &AssetGenRequest,
        provider_id: Option<&str>,
        actor: &str,
        expected_revision: Option<&str>,
    ) -> Result<AssetGenResult, WorkspaceError> {
        let body = RunAssetGenRequest {
            request: req.clone(),
            provider_id: provider_id.map(ToOwned::to_owned),
            actor: actor.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/asset/generate"))
            .timeout(Duration::from_secs(300))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn import_asset(
        &self,
        opts: &ImportAssetOptions,
        actor: &str,
        expected_revision: Option<&str>,
    ) -> Result<ImportAssetResult, WorkspaceError> {
        let body = ImportAssetRequest {
            source_path: opts.source_path.to_string_lossy().into_owned(),
            out_path: opts.out_path.clone(),
            backend: opts.backend,
            scale: opts.scale,
            ground_y: opts.ground_y,
            center_xz: opts.center_xz,
            register_asset_key: opts.register_asset_key.clone(),
            scene: opts.scene_rel.clone(),
            timeout_s: opts.timeout_s,
            actor: actor.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/asset/import"))
            .timeout(Duration::from_secs(opts.timeout_s.max(30)))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn revert(
        &self,
        revision_id: &str,
        actor: &str,
    ) -> Result<RevertResponse, WorkspaceError> {
        self.revert_with_expected(revision_id, actor, None, false)
            .await
    }

    pub async fn revert_with_expected(
        &self,
        revision_id: &str,
        actor: &str,
        expected_revision: Option<&str>,
        force: bool,
    ) -> Result<RevertResponse, WorkspaceError> {
        let body = RevertRequest {
            revision_id: revision_id.to_string(),
            actor: actor.to_string(),
            expected_revision: expected_revision.map(ToOwned::to_owned),
            force,
        };
        let resp = self
            .http
            .post(self.url("/v1/revert"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn notes(&self, limit: usize) -> Result<NotesResponse, WorkspaceError> {
        let resp = self
            .http
            .get(format!("{}?limit={limit}", self.url("/v1/notes")))
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn append_note(&self, actor: &str, note: &str) -> Result<NoteEntry, WorkspaceError> {
        let body = AppendNoteRequest {
            actor: actor.to_string(),
            note: note.to_string(),
        };
        let resp = self
            .http
            .post(self.url("/v1/notes"))
            .json(&body)
            .send()
            .await?;
        Self::decode(resp).await
    }

    pub async fn shutdown(&self) -> Result<(), WorkspaceError> {
        let resp = self.http.post(self.url("/v1/shutdown")).send().await?;
        let _: Value = Self::decode(resp).await?;
        Ok(())
    }
}

fn derive_ws_url(http_url: &str) -> String {
    if let Some(rest) = http_url.strip_prefix("https://") {
        format!("wss://{rest}/v1/ws")
    } else if let Some(rest) = http_url.strip_prefix("http://") {
        format!("ws://{rest}/v1/ws")
    } else {
        format!("ws://{http_url}/v1/ws")
    }
}

fn encode_query_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            let _ = write!(out, "{byte:02X}");
        }
    }
    out
}
