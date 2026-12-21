//! Async HTTP client for the loopback Zulvox workspace service.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use zulvox_contract::{EntityDoc, ProjectManifest, SceneDocument, TransformDoc};

use crate::service::{
    AppendNoteRequest, EntityAddRequest, EntityDeleteRequest, EntitySetComponentRequest,
    PresenceEntry, PresenceHeartbeatRequest, PresenceLeaveRequest, RevertRequest,
    ScenePatchRequest, ServiceDiscovery, SetEntityTransformRequest, discovery_path,
};
use crate::{EditOutcome, JournalEntry, NoteEntry, RevisionRecord, WorkspaceError};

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
        let body = ScenePatchRequest {
            ops: ops.clone(),
            actor: actor.to_string(),
            summary: summary.to_string(),
            scene: scene.map(ToOwned::to_owned),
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
        let body = SetEntityTransformRequest {
            id: id.to_string(),
            transform,
            actor: actor.to_string(),
            summary: Some(summary.to_string()),
            scene: scene.map(ToOwned::to_owned),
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
        let body = EntityAddRequest {
            entity: entity.clone(),
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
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
        let body = EntityDeleteRequest {
            id: id.to_string(),
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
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
        let body = EntitySetComponentRequest {
            id: id.to_string(),
            component: component.to_string(),
            value,
            actor: actor.to_string(),
            summary: summary.map(ToOwned::to_owned),
            scene: scene.map(ToOwned::to_owned),
        };
        let resp = self
            .http
            .post(self.url("/v1/entity/set_component"))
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
        let body = RevertRequest {
            revision_id: revision_id.to_string(),
            actor: actor.to_string(),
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
