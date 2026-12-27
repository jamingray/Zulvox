//! Visual Node Graph dock for Behavior Trees (`*.bt.json`), Dialogue Graphs (`*.dialogue.json`),
//! and Animation State Machines (`*.anim.json`) (`v3.4.0`, `GAP-E4`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use serde_json::Value;
use zulvox_contract::{
    AnimGraphDocument, AnimStateDef, AnimTransitionDef, BehaviorTreeDocument, BtNode,
    DialogueChoice, DialogueDocument, DialogueNode, parse_anim_graph_json,
    parse_behavior_tree_json, parse_dialogue_json,
};
use zulvox_workspace::{
    validate_anim_graph_asset_doc, validate_behavior_tree_asset_doc, validate_dialogue_asset_doc,
};

use crate::theme::{
    ACCENT, AMBER, BG_BASE, BG_CARD, BG_CARD_ALT, BORDER_SUBTLE, FONT_SM, FONT_XS, GREEN, PURPLE,
    RED, TEAL, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeGraphKind {
    BehaviorTree,
    Dialogue,
    AnimStateMachine,
}

#[derive(Debug, Clone)]
pub enum TypedGraphDoc {
    Behavior(BehaviorTreeDocument),
    Dialogue(DialogueDocument),
    Anim(AnimGraphDocument),
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: String,
    pub label: String,
    pub kind_tag: String,
    pub pos: [f32; 2],
    pub color: Color32,
    pub has_error: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub label: Option<String>,
    pub color: Color32,
}

#[derive(Debug, Clone)]
pub struct NodeGraphDocument {
    pub rel_path: String,
    pub kind: NodeGraphKind,
    pub title: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub unreachable_nodes: BTreeSet<String>,
    pub typed: TypedGraphDoc,
    pub raw_json: Value,
    pub dirty: bool,
}

impl NodeGraphDocument {
    pub fn has_node_id(&self, id: &str) -> bool {
        match &self.typed {
            TypedGraphDoc::Behavior(bt) => bt_find_node(&bt.root, id).is_some(),
            TypedGraphDoc::Dialogue(dlg) => dlg.nodes.iter().any(|n| n.id == id),
            TypedGraphDoc::Anim(anim) => anim.states.contains_key(id),
        }
    }

    fn rebuild_visuals(&mut self) {
        let (nodes, edges, unreachable_nodes, title, raw_json) = match &self.typed {
            TypedGraphDoc::Behavior(bt) => {
                let (n, e, u) = build_behavior_tree_visuals(bt);
                let raw = serde_json::to_value(bt).unwrap_or(Value::Null);
                (n, e, u, bt.name.clone(), raw)
            }
            TypedGraphDoc::Dialogue(dlg) => {
                let (n, e, u) = build_dialogue_visuals(dlg);
                let raw = serde_json::to_value(dlg).unwrap_or(Value::Null);
                (n, e, u, dlg.name.clone(), raw)
            }
            TypedGraphDoc::Anim(anim) => {
                let (n, e, u) = build_anim_visuals(anim);
                let raw = serde_json::to_value(anim).unwrap_or(Value::Null);
                (n, e, u, anim.id.clone(), raw)
            }
        };
        self.nodes = nodes;
        self.edges = edges;
        self.unreachable_nodes = unreachable_nodes;
        self.title = title;
        self.raw_json = raw_json;
    }
}

#[derive(Debug, Clone)]
pub struct NodeGraphState {
    pub doc: Option<NodeGraphDocument>,
    pub selected_node: Option<String>,
    pub pan: Vec2,
    pub zoom: f32,
    pub live_running_nodes: BTreeSet<String>,
    pub status_msg: Option<(String, bool)>,
    pub next_seq: usize,
}

impl Default for NodeGraphState {
    fn default() -> Self {
        Self {
            doc: None,
            selected_node: None,
            pan: Vec2::new(36.0, 28.0),
            zoom: 1.0,
            live_running_nodes: BTreeSet::new(),
            status_msg: None,
            next_seq: 1,
        }
    }
}

pub fn infer_graph_kind(rel_path: &str) -> Option<NodeGraphKind> {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".bt.json") {
        Some(NodeGraphKind::BehaviorTree)
    } else if lower.ends_with(".dialogue.json") {
        Some(NodeGraphKind::Dialogue)
    } else if lower.ends_with(".anim.json") {
        Some(NodeGraphKind::AnimStateMachine)
    } else {
        None
    }
}

fn compute_initial_next_seq(nodes: &[GraphNode]) -> usize {
    let mut max_suffix = 0usize;
    for n in nodes {
        if let Some(rest) = n.id.strip_prefix("node_")
            && let Ok(num) = rest.parse::<usize>()
        {
            max_suffix = max_suffix.max(num);
        }
    }
    max_suffix.saturating_add(1).max(nodes.len() + 1)
}

impl NodeGraphState {
    pub fn load_json(&mut self, rel_path: &str, json_text: &str) -> Result<(), String> {
        let kind = infer_graph_kind(rel_path)
            .ok_or_else(|| format!("unsupported node graph file '{rel_path}'"))?;

        let typed = match kind {
            NodeGraphKind::BehaviorTree => {
                let bt = parse_behavior_tree_json(json_text)
                    .map_err(|e| format!("failed to parse behavior tree '{rel_path}': {e}"))?;
                TypedGraphDoc::Behavior(bt)
            }
            NodeGraphKind::Dialogue => {
                let dlg = parse_dialogue_json(json_text)
                    .map_err(|e| format!("failed to parse dialogue '{rel_path}': {e}"))?;
                TypedGraphDoc::Dialogue(dlg)
            }
            NodeGraphKind::AnimStateMachine => {
                let anim = parse_anim_graph_json(json_text)
                    .map_err(|e| format!("failed to parse anim graph '{rel_path}': {e}"))?;
                TypedGraphDoc::Anim(anim)
            }
        };

        let mut doc = NodeGraphDocument {
            rel_path: rel_path.to_string(),
            kind,
            title: String::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            unreachable_nodes: BTreeSet::new(),
            typed,
            raw_json: Value::Null,
            dirty: false,
        };
        doc.rebuild_visuals();
        if doc.title.is_empty() {
            doc.title = rel_path.to_string();
        }

        self.next_seq = compute_initial_next_seq(&doc.nodes);
        self.selected_node = doc.nodes.first().map(|n| n.id.clone());
        self.pan = Vec2::new(36.0, 28.0);
        self.zoom = 1.0;
        self.doc = Some(doc);
        self.status_msg = Some((format!("Loaded {rel_path}"), false));
        Ok(())
    }

    /// Reloads canonical JSON from disk while preserving `selected_node` (if still present),
    /// viewport pan/zoom, and monotonic `next_seq` counter.
    pub fn load_json_preserving_selection(
        &mut self,
        rel_path: &str,
        json_text: &str,
    ) -> Result<(), String> {
        let prev_sel = self.selected_node.clone();
        let prev_pan = self.pan;
        let prev_zoom = self.zoom;
        let prev_seq = self.next_seq;
        self.load_json(rel_path, json_text)?;
        self.pan = prev_pan;
        self.zoom = prev_zoom;
        self.next_seq = self.next_seq.max(prev_seq);
        if let Some(sel) = prev_sel
            && self.doc.as_ref().is_some_and(|d| d.has_node_id(&sel))
        {
            self.selected_node = Some(sel);
        }
        Ok(())
    }

    fn allocate_unique_id(&mut self) -> String {
        let mut seq = self.next_seq.max(1);
        loop {
            let cand = format!("node_{seq}");
            seq += 1;
            let exists = self.doc.as_ref().is_some_and(|d| d.has_node_id(&cand));
            if !exists {
                self.next_seq = seq;
                return cand;
            }
        }
    }

    /// Computes BFS reachability for dialogue graphs (`unreachable_nodes` are flagged with error badges).
    pub fn recompute_dialogue_reachability(&mut self) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if doc.kind != NodeGraphKind::Dialogue {
            return;
        }
        doc.rebuild_visuals();
    }

    pub fn validate(&self) -> Result<(), String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no node graph loaded".to_string());
        };
        let res = match &doc.typed {
            TypedGraphDoc::Behavior(bt) => validate_behavior_tree_asset_doc(bt, &doc.rel_path),
            TypedGraphDoc::Dialogue(dlg) => validate_dialogue_asset_doc(dlg, &doc.rel_path),
            TypedGraphDoc::Anim(anim) => validate_anim_graph_asset_doc(anim, &doc.rel_path),
        };
        res.map_err(|report| {
            report
                .findings
                .iter()
                .map(|f| format!("[{}] {}", f.code, f.message))
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    pub fn serialize_pretty(&self) -> Result<String, String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no node graph loaded".to_string());
        };
        self.validate()?;
        let mut out = match &doc.typed {
            TypedGraphDoc::Behavior(bt) => serde_json::to_string_pretty(bt),
            TypedGraphDoc::Dialogue(dlg) => serde_json::to_string_pretty(dlg),
            TypedGraphDoc::Anim(anim) => serde_json::to_string_pretty(anim),
        }
        .map_err(|e| format!("{e}"))?;
        out.push('\n');
        Ok(out)
    }

    pub fn add_node_stub(&mut self) -> Result<String, String> {
        let Some(kind) = self.doc.as_ref().map(|d| d.kind) else {
            return Err("no node graph loaded".to_string());
        };

        // Pre-validate BehaviorTree target parent BEFORE allocating an ID or mutating anything.
        let bt_parent_id = if kind == NodeGraphKind::BehaviorTree {
            let doc = self.doc.as_ref().unwrap();
            let TypedGraphDoc::Behavior(ref bt) = doc.typed else {
                unreachable!();
            };
            let target_id = self
                .selected_node
                .clone()
                .unwrap_or_else(|| bt.root.id().to_string());
            let target = bt_find_node(&bt.root, &target_id)
                .ok_or_else(|| format!("selected behavior node '{target_id}' not found"))?;
            ensure_bt_can_accept_child(target)?;
            Some(target_id)
        } else {
            None
        };

        let id = self.allocate_unique_id();
        let doc = self.doc.as_mut().unwrap();
        match &mut doc.typed {
            TypedGraphDoc::Behavior(bt) => {
                let parent_id = bt_parent_id.as_deref().unwrap();
                let child = BtNode::Wait {
                    id: id.clone(),
                    duration_s: 0.5,
                };
                bt_push_child(&mut bt.root, parent_id, child)?;
            }
            TypedGraphDoc::Dialogue(dlg) => {
                dlg.nodes.push(DialogueNode {
                    id: id.clone(),
                    speaker_key: "dlg.speaker".to_string(),
                    line_key: "dlg.line".to_string(),
                    next: None,
                    choices: Vec::new(),
                    effects: Vec::new(),
                    end: true,
                });
            }
            TypedGraphDoc::Anim(anim) => {
                anim.states.insert(
                    id.clone(),
                    AnimStateDef {
                        clip: Some("idle".to_string()),
                        blend_tree: None,
                        looped: true,
                        speed: 1.0,
                        events: Vec::new(),
                    },
                );
            }
        }
        doc.rebuild_visuals();
        doc.dirty = true;
        self.selected_node = Some(id.clone());
        Ok(id)
    }

    /// Appends a typed [`BtNode`] child under `parent_id` if `parent_id` is a composite
    /// (`Selector`, `Sequence`, `Parallel`) and all IDs in `child` are globally unique.
    pub fn add_behavior_child(&mut self, parent_id: &str, child: BtNode) -> Result<String, String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let TypedGraphDoc::Behavior(ref mut bt) = doc.typed else {
            return Err("active graph is not a behavior tree".to_string());
        };

        let mut incoming_ids = BTreeSet::new();
        bt_collect_ids(&child, &mut incoming_ids)?;
        for cid in &incoming_ids {
            if cid.trim().is_empty() {
                return Err("behavior tree node id must not be empty".to_string());
            }
            if bt_find_node(&bt.root, cid).is_some() {
                return Err(format!("duplicate behavior node id '{cid}'"));
            }
        }

        let parent = bt_find_node(&bt.root, parent_id)
            .ok_or_else(|| format!("parent behavior node '{parent_id}' not found"))?;
        ensure_bt_can_accept_child(parent)?;

        let child_id = child.id().to_string();
        bt_push_child(&mut bt.root, parent_id, child)?;
        doc.rebuild_visuals();
        doc.dirty = true;
        self.selected_node = Some(child_id.clone());
        Ok(child_id)
    }

    /// Reparents `node_id` under `new_parent_id` in a Behavior Tree, enforcing cycle prevention,
    /// leaf rejection, and single-child decorator arity.
    pub fn reparent_behavior_node(
        &mut self,
        node_id: &str,
        new_parent_id: &str,
    ) -> Result<(), String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let TypedGraphDoc::Behavior(ref mut bt) = doc.typed else {
            return Err("active graph is not a behavior tree".to_string());
        };
        if node_id == bt.root.id() {
            return Err("cannot reparent behavior tree root".to_string());
        }
        if node_id == new_parent_id {
            return Err(format!("cannot reparent '{node_id}' to itself"));
        }
        let subtree = bt_find_node(&bt.root, node_id)
            .ok_or_else(|| format!("behavior node '{node_id}' not found"))?;
        if bt_find_node(subtree, new_parent_id).is_some() {
            return Err(format!(
                "cycle rejected: '{new_parent_id}' is a descendant of '{node_id}'"
            ));
        }
        let new_parent = bt_find_node(&bt.root, new_parent_id)
            .ok_or_else(|| format!("target parent '{new_parent_id}' not found"))?;
        ensure_bt_can_accept_child(new_parent)?;
        if bt_is_sole_child_of_decorator(&bt.root, node_id) {
            return Err(format!(
                "cannot detach '{node_id}' because its parent is a single-child decorator"
            ));
        }

        let moved = bt_remove_child(&mut bt.root, node_id)
            .ok_or_else(|| format!("failed to detach '{node_id}'"))?;
        bt_push_child(&mut bt.root, new_parent_id, moved)?;
        doc.rebuild_visuals();
        doc.dirty = true;
        Ok(())
    }

    /// Adds a dialogue node and returns its unique ID.
    pub fn add_dialogue_node(
        &mut self,
        id: Option<String>,
        speaker_key: &str,
        line_key: &str,
        end: bool,
    ) -> Result<String, String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no node graph loaded".to_string());
        };
        if !matches!(doc.typed, TypedGraphDoc::Dialogue(_)) {
            return Err("active graph is not a dialogue graph".to_string());
        }
        if speaker_key.trim().is_empty() || line_key.trim().is_empty() {
            return Err("speakerKey and lineKey must not be empty".to_string());
        }
        let node_id = match id {
            Some(explicit) => {
                if explicit.trim().is_empty() {
                    return Err("dialogue node id must not be empty".to_string());
                }
                if doc.has_node_id(&explicit) {
                    return Err(format!("duplicate dialogue node id '{explicit}'"));
                }
                explicit
            }
            None => self.allocate_unique_id(),
        };

        let doc = self.doc.as_mut().unwrap();
        let TypedGraphDoc::Dialogue(ref mut dlg) = doc.typed else {
            unreachable!();
        };
        dlg.nodes.push(DialogueNode {
            id: node_id.clone(),
            speaker_key: speaker_key.to_string(),
            line_key: line_key.to_string(),
            next: None,
            choices: Vec::new(),
            effects: Vec::new(),
            end,
        });
        doc.rebuild_visuals();
        doc.dirty = true;
        self.selected_node = Some(node_id.clone());
        Ok(node_id)
    }

    /// Connects two existing dialogue nodes via `next` or a new `DialogueChoice`.
    pub fn add_dialogue_edge(
        &mut self,
        from_id: &str,
        to_id: &str,
        choice_id: Option<&str>,
        text_key: Option<&str>,
    ) -> Result<(), String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let TypedGraphDoc::Dialogue(ref mut dlg) = doc.typed else {
            return Err("active graph is not a dialogue graph".to_string());
        };
        if !dlg.nodes.iter().any(|n| n.id == to_id) {
            return Err(format!("target dialogue node '{to_id}' does not exist"));
        }
        let from_node = dlg
            .nodes
            .iter_mut()
            .find(|n| n.id == from_id)
            .ok_or_else(|| format!("source dialogue node '{from_id}' does not exist"))?;

        if let Some(cid) = choice_id {
            if cid.trim().is_empty() {
                return Err("dialogue choice id must not be empty".to_string());
            }
            if from_node.choices.iter().any(|c| c.id == cid) {
                return Err(format!(
                    "dialogue node '{from_id}' already has choice '{cid}'"
                ));
            }
            from_node.choices.push(DialogueChoice {
                id: cid.to_string(),
                text_key: text_key.unwrap_or("dlg.choice").to_string(),
                next: Some(to_id.to_string()),
                condition: None,
                effects: Vec::new(),
            });
            from_node.end = false;
        } else {
            from_node.next = Some(to_id.to_string());
            from_node.end = false;
        }
        doc.rebuild_visuals();
        doc.dirty = true;
        Ok(())
    }

    /// Adds a new state to an animation state machine.
    pub fn add_anim_state(
        &mut self,
        name: Option<String>,
        clip: &str,
        looped: bool,
        speed: f32,
    ) -> Result<String, String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no node graph loaded".to_string());
        };
        if !matches!(doc.typed, TypedGraphDoc::Anim(_)) {
            return Err("active graph is not an animation state machine".to_string());
        }
        if clip.trim().is_empty() || !speed.is_finite() || speed <= 0.0 {
            return Err("anim state requires non-empty clip and finite positive speed".to_string());
        }
        let state_id = match name {
            Some(explicit) => {
                if explicit.trim().is_empty() {
                    return Err("anim state name must not be empty".to_string());
                }
                if doc.has_node_id(&explicit) {
                    return Err(format!("duplicate anim state '{explicit}'"));
                }
                explicit
            }
            None => self.allocate_unique_id(),
        };

        let doc = self.doc.as_mut().unwrap();
        let TypedGraphDoc::Anim(ref mut anim) = doc.typed else {
            unreachable!();
        };
        anim.states.insert(
            state_id.clone(),
            AnimStateDef {
                clip: Some(clip.to_string()),
                blend_tree: None,
                looped,
                speed,
                events: Vec::new(),
            },
        );
        doc.rebuild_visuals();
        doc.dirty = true;
        self.selected_node = Some(state_id.clone());
        Ok(state_id)
    }

    /// Adds a transition to an animation state machine, rejecting unknown states, self-loops,
    /// and duplicate unguarded transitions.
    pub fn add_anim_transition(
        &mut self,
        from: &str,
        to: &str,
        crossfade_s: f32,
    ) -> Result<(), String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let TypedGraphDoc::Anim(ref mut anim) = doc.typed else {
            return Err("active graph is not an animation state machine".to_string());
        };
        if !crossfade_s.is_finite() || crossfade_s < 0.0 {
            return Err(format!("invalid crossfadeS {crossfade_s}"));
        }
        if from != "*" && !anim.states.contains_key(from) {
            return Err(format!("source anim state '{from}' does not exist"));
        }
        if !anim.states.contains_key(to) {
            return Err(format!("target anim state '{to}' does not exist"));
        }
        if from == to {
            return Err(format!("self-transition '{from}' -> '{to}' is disallowed"));
        }
        if anim
            .transitions
            .iter()
            .any(|t| t.from == from && t.to == to && t.conditions.is_empty())
        {
            return Err(format!("duplicate transition '{from}' -> '{to}'"));
        }
        anim.transitions.push(AnimTransitionDef {
            from: from.to_string(),
            to: to.to_string(),
            crossfade_s,
            exit_time: None,
            priority: 0,
            conditions: Vec::new(),
        });
        doc.rebuild_visuals();
        doc.dirty = true;
        Ok(())
    }

    /// Connects two existing nodes in the active graph (reparenting for Behavior Trees,
    /// `next` link for Dialogue, or transition for Animation State Machines).
    pub fn add_edge(&mut self, from_id: &str, to_id: &str) -> Result<(), String> {
        let Some(kind) = self.doc.as_ref().map(|d| d.kind) else {
            return Err("no node graph loaded".to_string());
        };
        match kind {
            NodeGraphKind::BehaviorTree => self.reparent_behavior_node(to_id, from_id),
            NodeGraphKind::Dialogue => self.add_dialogue_edge(from_id, to_id, None, None),
            NodeGraphKind::AnimStateMachine => self.add_anim_transition(from_id, to_id, 0.15),
        }
    }

    /// Deletes a node from the active graph without decrementing the monotonic ID sequence.
    pub fn delete_node(&mut self, node_id: &str) -> Result<(), String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let fallback_sel = match &mut doc.typed {
            TypedGraphDoc::Behavior(bt) => {
                if node_id == bt.root.id() {
                    return Err("cannot delete behavior tree root".to_string());
                }
                if bt_find_node(&bt.root, node_id).is_none() {
                    return Err(format!("behavior node '{node_id}' not found"));
                }
                if bt_is_sole_child_of_decorator(&bt.root, node_id) {
                    return Err(format!(
                        "cannot delete sole child '{node_id}' of a single-child decorator"
                    ));
                }
                bt_remove_child(&mut bt.root, node_id)
                    .ok_or_else(|| format!("failed to delete behavior node '{node_id}'"))?;
                Some(bt.root.id().to_string())
            }
            TypedGraphDoc::Dialogue(dlg) => {
                if node_id == dlg.entry_node {
                    return Err(format!("cannot delete dialogue entryNode '{node_id}'"));
                }
                let Some(pos) = dlg.nodes.iter().position(|n| n.id == node_id) else {
                    return Err(format!("dialogue node '{node_id}' not found"));
                };
                dlg.nodes.remove(pos);
                for n in &mut dlg.nodes {
                    if n.next.as_deref() == Some(node_id) {
                        n.next = None;
                    }
                    for ch in &mut n.choices {
                        if ch.next.as_deref() == Some(node_id) {
                            ch.next = None;
                        }
                    }
                }
                Some(dlg.entry_node.clone())
            }
            TypedGraphDoc::Anim(anim) => {
                if node_id == anim.default_state {
                    return Err(format!("cannot delete defaultState '{node_id}'"));
                }
                if anim.states.remove(node_id).is_none() {
                    return Err(format!("anim state '{node_id}' not found"));
                }
                anim.transitions
                    .retain(|t| t.from != node_id && t.to != node_id);
                Some(anim.default_state.clone())
            }
        };
        doc.rebuild_visuals();
        doc.dirty = true;
        if self
            .selected_node
            .as_deref()
            .is_some_and(|sel| !doc.has_node_id(sel))
        {
            self.selected_node = fallback_sel;
        }
        Ok(())
    }

    pub fn draw(&mut self, ui: &mut Ui) -> Option<(String, String)> {
        let mut save_request: Option<(String, String)> = None;
        let mut do_add_stub = false;
        let mut do_reset_view = false;
        let mut do_recheck = false;
        let mut do_save = false;

        ui.horizontal(|ui| {
            if let Some(doc) = &self.doc {
                let kind_lbl = match doc.kind {
                    NodeGraphKind::BehaviorTree => "BT",
                    NodeGraphKind::Dialogue => "DLG",
                    NodeGraphKind::AnimStateMachine => "ANIM",
                };
                ui.label(
                    RichText::new(format!("[{kind_lbl}] {}", doc.title))
                        .color(TEXT_PRIMARY)
                        .strong()
                        .size(FONT_SM),
                );
                if doc.dirty {
                    ui.label(RichText::new("● modified").color(AMBER).size(FONT_XS));
                }
                if doc.kind == NodeGraphKind::Dialogue && !doc.unreachable_nodes.is_empty() {
                    ui.label(
                        RichText::new(format!("⚠ {} unreachable", doc.unreachable_nodes.len()))
                            .color(RED)
                            .strong()
                            .size(FONT_XS),
                    );
                }
                if !self.live_running_nodes.is_empty() {
                    ui.label(
                        RichText::new(format!("▶ {} live", self.live_running_nodes.len()))
                            .color(GREEN)
                            .size(FONT_XS),
                    );
                }
                if ui.small_button("+ Node").clicked() {
                    do_add_stub = true;
                }
                if doc.kind == NodeGraphKind::Dialogue && ui.small_button("Check Links").clicked() {
                    do_recheck = true;
                }
                if ui.small_button("Reset View").clicked() {
                    do_reset_view = true;
                }
                if ui.small_button(RichText::new("Save").color(GREEN)).clicked() {
                    do_save = true;
                }
            } else {
                ui.label(
                    RichText::new(
                        "Select a .bt.json, .dialogue.json, or .anim.json asset in Assets & Prefabs and click Graph.",
                    )
                    .color(TEXT_MUTED)
                    .size(FONT_SM),
                );
            }
            if let Some((ref msg, is_err)) = self.status_msg {
                ui.label(
                    RichText::new(msg)
                        .color(if is_err { RED } else { TEXT_DIM })
                        .size(FONT_XS),
                );
            }
        });

        if do_reset_view {
            self.pan = Vec2::new(36.0, 28.0);
            self.zoom = 1.0;
        }
        if do_add_stub {
            match self.add_node_stub() {
                Ok(id) => self.status_msg = Some((format!("Added node '{id}'"), false)),
                Err(e) => self.status_msg = Some((e, true)),
            }
        }
        if do_recheck {
            self.recompute_dialogue_reachability();
        }
        if do_save && let Some(rel) = self.doc.as_ref().map(|d| d.rel_path.clone()) {
            match self.serialize_pretty() {
                Ok(json_text) => save_request = Some((rel, json_text)),
                Err(e) => self.status_msg = Some((e, true)),
            }
        }

        let avail = ui.available_size();
        let canvas_size = Vec2::new(avail.x.max(200.0), avail.y.max(120.0));
        let (rect, resp) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, BG_BASE);
        painter.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, BORDER_SUBTLE),
            egui::StrokeKind::Inside,
        );

        // Subtle grid background.
        let step = (24.0 * self.zoom).max(10.0);
        let ox = self.pan.x.rem_euclid(step);
        let oy = self.pan.y.rem_euclid(step);
        let grid_col = Color32::from_rgba_unmultiplied(148, 163, 184, 18);
        let mut gx = rect.min.x + ox;
        while gx < rect.max.x {
            painter.line_segment(
                [Pos2::new(gx, rect.min.y), Pos2::new(gx, rect.max.y)],
                Stroke::new(1.0, grid_col),
            );
            gx += step;
        }
        let mut gy = rect.min.y + oy;
        while gy < rect.max.y {
            painter.line_segment(
                [Pos2::new(rect.min.x, gy), Pos2::new(rect.max.x, gy)],
                Stroke::new(1.0, grid_col),
            );
            gy += step;
        }

        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.zoom = (self.zoom * (1.0 + scroll * 0.002)).clamp(0.45, 2.0);
            }
        }

        let Some(doc) = &self.doc else {
            return save_request;
        };

        let node_w = 148.0 * self.zoom;
        let node_h = 48.0 * self.zoom;
        let to_screen = |p: [f32; 2]| -> Pos2 {
            Pos2::new(
                rect.min.x + self.pan.x + p[0] * self.zoom,
                rect.min.y + self.pan.y + p[1] * self.zoom,
            )
        };
        let pos_map: BTreeMap<&str, [f32; 2]> =
            doc.nodes.iter().map(|n| (n.id.as_str(), n.pos)).collect();

        // Draw edges first.
        for edge in &doc.edges {
            if let (Some(&fp), Some(&tp)) = (
                pos_map.get(edge.from.as_str()),
                pos_map.get(edge.to.as_str()),
            ) {
                let a = to_screen(fp) + Vec2::new(node_w * 0.5, node_h);
                let b = to_screen(tp) + Vec2::new(node_w * 0.5, 0.0);
                painter.line_segment([a, b], Stroke::new(1.8, edge.color));
                if let Some(ref lbl) = edge.label {
                    let mid = Pos2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5 - 6.0);
                    painter.text(
                        mid,
                        egui::Align2::CENTER_CENTER,
                        lbl,
                        egui::FontId::monospace((9.5 * self.zoom).clamp(7.0, 12.0)),
                        TEXT_MUTED,
                    );
                }
            }
        }

        // Draw nodes.
        let click_pos = if resp.clicked() {
            resp.interact_pointer_pos()
        } else {
            None
        };
        for node in &doc.nodes {
            let min = to_screen(node.pos);
            let nrect = Rect::from_min_size(min, Vec2::new(node_w, node_h));
            if let Some(cp) = click_pos
                && nrect.contains(cp)
            {
                self.selected_node = Some(node.id.clone());
            }
            let is_live = self.live_running_nodes.contains(&node.id);
            let is_sel = self.selected_node.as_deref() == Some(node.id.as_str());
            let fill = if is_live {
                Color32::from_rgb(24, 58, 42)
            } else if is_sel {
                BG_CARD_ALT
            } else {
                BG_CARD
            };
            let stroke_col = if node.has_error {
                RED
            } else if is_live {
                GREEN
            } else if is_sel {
                ACCENT
            } else {
                node.color
            };
            let stroke_w = if is_live || node.has_error || is_sel {
                2.2
            } else {
                1.2
            };
            painter.rect_filled(nrect, CornerRadius::same(5), fill);
            painter.rect_stroke(
                nrect,
                CornerRadius::same(5),
                Stroke::new(stroke_w, stroke_col),
                egui::StrokeKind::Inside,
            );
            let title_font = egui::FontId::proportional((11.0 * self.zoom).clamp(8.0, 14.0));
            let sub_font = egui::FontId::monospace((9.0 * self.zoom).clamp(7.0, 11.0));
            painter.text(
                nrect.min + Vec2::new(7.0, 6.0),
                egui::Align2::LEFT_TOP,
                &node.label,
                title_font,
                TEXT_PRIMARY,
            );
            let badge = if node.has_error {
                "ERR: unreachable"
            } else if is_live {
                "RUNNING"
            } else {
                node.kind_tag.as_str()
            };
            let badge_col = if node.has_error {
                RED
            } else if is_live {
                GREEN
            } else {
                node.color
            };
            painter.text(
                nrect.min + Vec2::new(7.0, 26.0 * self.zoom),
                egui::Align2::LEFT_TOP,
                badge,
                sub_font,
                badge_col,
            );
        }

        save_request
    }
}

fn bt_kind_tag(node: &BtNode) -> &'static str {
    match node {
        BtNode::Selector { .. } => "selector",
        BtNode::Sequence { .. } => "sequence",
        BtNode::Parallel { .. } => "parallel",
        BtNode::Inverter { .. } => "inverter",
        BtNode::Repeat { .. } => "repeat",
        BtNode::Cooldown { .. } => "cooldown",
        BtNode::CheckBlackboard { .. } => "check-blackboard",
        BtNode::SetBlackboard { .. } => "set-blackboard",
        BtNode::MoveTo { .. } => "move-to",
        BtNode::Wait { .. } => "wait",
        BtNode::EmitEvent { .. } => "emit-event",
        BtNode::ScriptLeaf { .. } => "script-leaf",
    }
}

fn bt_kind_color(kind: &str) -> Color32 {
    match kind {
        "selector" => PURPLE,
        "sequence" | "parallel" => ACCENT,
        "inverter" | "repeat" | "cooldown" => AMBER,
        "move-to" => TEAL,
        "wait" => AMBER,
        "emit-event" => GREEN,
        "check-blackboard" | "set-blackboard" => YELLOW,
        _ => TEXT_MUTED,
    }
}

fn ensure_bt_can_accept_child(node: &BtNode) -> Result<(), String> {
    match node {
        BtNode::Selector { .. } | BtNode::Sequence { .. } | BtNode::Parallel { .. } => Ok(()),
        BtNode::Inverter { id, .. } | BtNode::Repeat { id, .. } | BtNode::Cooldown { id, .. } => {
            Err(format!(
                "single-child decorator '{id}' ({}) already has a child",
                bt_kind_tag(node)
            ))
        }
        BtNode::CheckBlackboard { id, .. }
        | BtNode::SetBlackboard { id, .. }
        | BtNode::MoveTo { id, .. }
        | BtNode::Wait { id, .. }
        | BtNode::EmitEvent { id, .. }
        | BtNode::ScriptLeaf { id, .. } => Err(format!(
            "cannot add child to leaf node '{id}' ({})",
            bt_kind_tag(node)
        )),
    }
}

fn bt_collect_ids(node: &BtNode, seen: &mut BTreeSet<String>) -> Result<(), String> {
    let nid = node.id();
    if !seen.insert(nid.to_string()) {
        return Err(format!("duplicate behavior node id '{nid}'"));
    }
    match node {
        BtNode::Selector { children, .. }
        | BtNode::Sequence { children, .. }
        | BtNode::Parallel { children, .. } => {
            for c in children {
                bt_collect_ids(c, seen)?;
            }
        }
        BtNode::Inverter { child, .. }
        | BtNode::Repeat { child, .. }
        | BtNode::Cooldown { child, .. } => bt_collect_ids(child, seen)?,
        _ => {}
    }
    Ok(())
}

fn bt_find_node<'a>(node: &'a BtNode, id: &str) -> Option<&'a BtNode> {
    if node.id() == id {
        return Some(node);
    }
    match node {
        BtNode::Selector { children, .. }
        | BtNode::Sequence { children, .. }
        | BtNode::Parallel { children, .. } => {
            for c in children {
                if let Some(found) = bt_find_node(c, id) {
                    return Some(found);
                }
            }
            None
        }
        BtNode::Inverter { child, .. }
        | BtNode::Repeat { child, .. }
        | BtNode::Cooldown { child, .. } => bt_find_node(child, id),
        _ => None,
    }
}

fn bt_is_sole_child_of_decorator(node: &BtNode, target_id: &str) -> bool {
    match node {
        BtNode::Selector { children, .. }
        | BtNode::Sequence { children, .. }
        | BtNode::Parallel { children, .. } => children
            .iter()
            .any(|c| bt_is_sole_child_of_decorator(c, target_id)),
        BtNode::Inverter { child, .. }
        | BtNode::Repeat { child, .. }
        | BtNode::Cooldown { child, .. } => {
            child.id() == target_id || bt_is_sole_child_of_decorator(child, target_id)
        }
        _ => false,
    }
}

fn bt_push_child(node: &mut BtNode, parent_id: &str, child_to_add: BtNode) -> Result<(), String> {
    if node.id() == parent_id {
        match node {
            BtNode::Selector { children, .. }
            | BtNode::Sequence { children, .. }
            | BtNode::Parallel { children, .. } => {
                children.push(child_to_add);
                return Ok(());
            }
            other => return ensure_bt_can_accept_child(other),
        }
    }
    match node {
        BtNode::Selector { children, .. }
        | BtNode::Sequence { children, .. }
        | BtNode::Parallel { children, .. } => {
            for c in children {
                if bt_find_node(c, parent_id).is_some() {
                    return bt_push_child(c, parent_id, child_to_add);
                }
            }
            Err(format!("parent behavior node '{parent_id}' not found"))
        }
        BtNode::Inverter { child, .. }
        | BtNode::Repeat { child, .. }
        | BtNode::Cooldown { child, .. } => bt_push_child(child, parent_id, child_to_add),
        _ => Err(format!("parent behavior node '{parent_id}' not found")),
    }
}

fn bt_remove_child(node: &mut BtNode, target_id: &str) -> Option<BtNode> {
    match node {
        BtNode::Selector { children, .. }
        | BtNode::Sequence { children, .. }
        | BtNode::Parallel { children, .. } => {
            if let Some(pos) = children.iter().position(|c| c.id() == target_id) {
                return Some(children.remove(pos));
            }
            for c in children {
                if let Some(removed) = bt_remove_child(c, target_id) {
                    return Some(removed);
                }
            }
            None
        }
        BtNode::Inverter { child, .. }
        | BtNode::Repeat { child, .. }
        | BtNode::Cooldown { child, .. } => bt_remove_child(child, target_id),
        _ => None,
    }
}

fn build_behavior_tree_visuals(
    bt: &BehaviorTreeDocument,
) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut row_counts: BTreeMap<usize, usize> = BTreeMap::new();

    fn walk(
        node: &BtNode,
        depth: usize,
        parent: Option<&str>,
        row_counts: &mut BTreeMap<usize, usize>,
        nodes: &mut Vec<GraphNode>,
        edges: &mut Vec<GraphEdge>,
    ) {
        let kind = bt_kind_tag(node);
        let id = node.id().to_string();
        let col = *row_counts.get(&depth).unwrap_or(&0);
        *row_counts.entry(depth).or_insert(0) += 1;
        let x = col as f32 * 168.0;
        let y = depth as f32 * 78.0;
        let color = bt_kind_color(kind);
        nodes.push(GraphNode {
            id: id.clone(),
            label: id.clone(),
            kind_tag: kind.to_string(),
            pos: [x, y],
            color,
            has_error: false,
            detail: kind.to_string(),
        });
        if let Some(p) = parent {
            edges.push(GraphEdge {
                from: p.to_string(),
                to: id.clone(),
                label: None,
                color: BORDER_SUBTLE,
            });
        }
        match node {
            BtNode::Selector { children, .. }
            | BtNode::Sequence { children, .. }
            | BtNode::Parallel { children, .. } => {
                for c in children {
                    walk(c, depth + 1, Some(&id), row_counts, nodes, edges);
                }
            }
            BtNode::Inverter { child, .. }
            | BtNode::Repeat { child, .. }
            | BtNode::Cooldown { child, .. } => {
                walk(child, depth + 1, Some(&id), row_counts, nodes, edges);
            }
            _ => {}
        }
    }

    walk(&bt.root, 0, None, &mut row_counts, &mut nodes, &mut edges);
    (nodes, edges, BTreeSet::new())
}

fn build_dialogue_visuals(
    dlg: &DialogueDocument,
) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let entry = dlg.entry_node.as_str();

    for (idx, n) in dlg.nodes.iter().enumerate() {
        let is_entry = n.id == entry;
        let col = idx % 4;
        let row = idx / 4;
        let kind_tag = if is_entry {
            "entry"
        } else if n.end {
            "end"
        } else {
            "dialogue"
        };
        let color = if is_entry {
            GREEN
        } else if n.end {
            AMBER
        } else {
            ACCENT
        };
        nodes.push(GraphNode {
            id: n.id.clone(),
            label: n.id.clone(),
            kind_tag: kind_tag.to_string(),
            pos: [col as f32 * 188.0, row as f32 * 92.0],
            color,
            has_error: false,
            detail: n.line_key.clone(),
        });
        if let Some(ref next) = n.next {
            edges.push(GraphEdge {
                from: n.id.clone(),
                to: next.clone(),
                label: Some("next".to_string()),
                color: ACCENT,
            });
        }
        for ch in &n.choices {
            if let Some(ref next) = ch.next {
                edges.push(GraphEdge {
                    from: n.id.clone(),
                    to: next.clone(),
                    label: Some(ch.id.clone()),
                    color: PURPLE,
                });
            }
        }
    }

    let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for e in &edges {
        adj.entry(e.from.clone()).or_default().push(e.to.clone());
    }
    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    if !entry.is_empty() && nodes.iter().any(|n| n.id == entry) {
        visited.insert(entry.to_string());
        q.push_back(entry.to_string());
    }
    while let Some(cur) = q.pop_front() {
        if let Some(nexts) = adj.get(&cur) {
            for nxt in nexts {
                if visited.insert(nxt.clone()) {
                    q.push_back(nxt.clone());
                }
            }
        }
    }
    let mut unreachable = BTreeSet::new();
    for n in &mut nodes {
        if !visited.contains(&n.id) {
            n.has_error = true;
            unreachable.insert(n.id.clone());
        }
    }
    (nodes, edges, unreachable)
}

fn build_anim_visuals(
    anim: &AnimGraphDocument,
) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for (idx, (name, st)) in anim.states.iter().enumerate() {
        let is_def = name == &anim.default_state;
        let tag = if st.blend_tree.is_some() {
            "blendTree"
        } else {
            st.clip.as_deref().unwrap_or("clip")
        };
        nodes.push(GraphNode {
            id: name.clone(),
            label: name.clone(),
            kind_tag: if is_def {
                format!("default:{tag}")
            } else {
                tag.to_string()
            },
            pos: [(idx % 4) as f32 * 188.0, (idx / 4) as f32 * 96.0],
            color: if is_def { GREEN } else { TEAL },
            has_error: false,
            detail: tag.to_string(),
        });
    }
    for tr in &anim.transitions {
        edges.push(GraphEdge {
            from: tr.from.clone(),
            to: tr.to.clone(),
            label: Some(format!("{:.2}s", tr.crossfade_s)),
            color: TEAL,
        });
    }
    (nodes, edges, BTreeSet::new())
}
