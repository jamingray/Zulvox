//! Visual Node Graph dock for Behavior Trees (`*.bt.json`), Dialogue Graphs (`*.dialogue.json`),
//! and Animation State Machines (`*.anim.json`) (`v3.4.0`, `GAP-E4`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2};
use serde_json::Value;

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
    pub raw_json: Value,
    pub dirty: bool,
}

#[derive(Debug, Clone)]
pub struct NodeGraphState {
    pub doc: Option<NodeGraphDocument>,
    pub selected_node: Option<String>,
    pub pan: Vec2,
    pub zoom: f32,
    pub live_running_nodes: BTreeSet<String>,
    pub status_msg: Option<(String, bool)>,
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

impl NodeGraphState {
    pub fn load_json(&mut self, rel_path: &str, json_text: &str) -> Result<(), String> {
        let kind = infer_graph_kind(rel_path)
            .ok_or_else(|| format!("unsupported node graph file '{rel_path}'"))?;
        let raw_json: Value = serde_json::from_str(json_text)
            .map_err(|e| format!("failed to parse '{rel_path}': {e}"))?;
        let title = raw_json
            .get("name")
            .or_else(|| raw_json.get("id"))
            .and_then(Value::as_str)
            .unwrap_or(rel_path)
            .to_string();

        let (nodes, edges, unreachable_nodes) = match kind {
            NodeGraphKind::BehaviorTree => parse_behavior_tree(&raw_json),
            NodeGraphKind::Dialogue => parse_dialogue_graph(&raw_json),
            NodeGraphKind::AnimStateMachine => parse_anim_state_machine(&raw_json),
        };

        self.selected_node = nodes.first().map(|n| n.id.clone());
        self.pan = Vec2::new(36.0, 28.0);
        self.zoom = 1.0;
        self.doc = Some(NodeGraphDocument {
            rel_path: rel_path.to_string(),
            kind,
            title,
            nodes,
            edges,
            unreachable_nodes,
            raw_json,
            dirty: false,
        });
        self.status_msg = Some((format!("Loaded {rel_path}"), false));
        Ok(())
    }

    /// Computes BFS reachability for dialogue graphs (`unreachable_nodes` are flagged with error badges).
    pub fn recompute_dialogue_reachability(&mut self) {
        let Some(doc) = self.doc.as_mut() else {
            return;
        };
        if doc.kind != NodeGraphKind::Dialogue {
            return;
        }
        let entry = doc
            .raw_json
            .get("entryNode")
            .and_then(Value::as_str)
            .unwrap_or("");
        let mut adj: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in &doc.edges {
            adj.entry(e.from.clone()).or_default().push(e.to.clone());
        }
        let mut visited = BTreeSet::new();
        let mut q = VecDeque::new();
        if !entry.is_empty() && doc.nodes.iter().any(|n| n.id == entry) {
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
        doc.unreachable_nodes.clear();
        for n in &mut doc.nodes {
            let unreach = !visited.contains(&n.id);
            n.has_error = unreach;
            if unreach {
                doc.unreachable_nodes.insert(n.id.clone());
            }
        }
    }

    pub fn serialize_pretty(&self) -> Result<String, String> {
        let Some(doc) = self.doc.as_ref() else {
            return Err("no node graph loaded".to_string());
        };
        let mut out = serde_json::to_string_pretty(&doc.raw_json).map_err(|e| format!("{e}"))?;
        out.push('\n');
        Ok(out)
    }

    pub fn add_node_stub(&mut self) -> Result<String, String> {
        let Some(doc) = self.doc.as_mut() else {
            return Err("no node graph loaded".to_string());
        };
        let idx = doc.nodes.len() + 1;
        let id = format!("node_{idx}");
        let pos = [180.0 + (idx as f32 % 4.0) * 180.0, 220.0];
        match doc.kind {
            NodeGraphKind::BehaviorTree => {
                if let Some(children) = doc
                    .raw_json
                    .get_mut("root")
                    .and_then(|r| r.get_mut("children"))
                    .and_then(Value::as_array_mut)
                {
                    children.push(serde_json::json!({
                        "kind": "wait",
                        "id": id,
                        "durationS": 0.5
                    }));
                }
            }
            NodeGraphKind::Dialogue => {
                if let Some(nodes) = doc.raw_json.get_mut("nodes").and_then(Value::as_array_mut) {
                    nodes.push(serde_json::json!({
                        "id": id,
                        "speakerKey": "dlg.speaker",
                        "lineKey": "dlg.line",
                        "end": true
                    }));
                }
            }
            NodeGraphKind::AnimStateMachine => {
                if let Some(states) = doc
                    .raw_json
                    .get_mut("states")
                    .and_then(Value::as_object_mut)
                {
                    states.insert(
                        id.clone(),
                        serde_json::json!({
                            "clip": "idle",
                            "loop": true,
                            "speed": 1.0
                        }),
                    );
                }
            }
        }
        doc.nodes.push(GraphNode {
            id: id.clone(),
            label: id.clone(),
            kind_tag: "stub".to_string(),
            pos,
            color: TEAL,
            has_error: doc.kind == NodeGraphKind::Dialogue,
            detail: "added in Node Graph".to_string(),
        });
        if doc.kind == NodeGraphKind::Dialogue {
            doc.unreachable_nodes.insert(id.clone());
        }
        doc.dirty = true;
        self.selected_node = Some(id.clone());
        Ok(id)
    }

    pub fn draw(&mut self, ui: &mut Ui) -> Option<(String, String)> {
        let mut save_request: Option<(String, String)> = None;
        let mut do_add_stub = false;
        let mut do_reset_view = false;
        let mut do_recheck = false;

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
                    if let Ok(json_text) = self.serialize_pretty() {
                        save_request = Some((doc.rel_path.clone(), json_text));
                    }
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

fn bt_kind_color(kind: &str) -> Color32 {
    match kind {
        "selector" => PURPLE,
        "sequence" => ACCENT,
        "move-to" => TEAL,
        "wait" => AMBER,
        "emit-event" => GREEN,
        "check-blackboard" | "set-blackboard" => YELLOW,
        _ => TEXT_MUTED,
    }
}

fn parse_behavior_tree(raw: &Value) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut row_counts: BTreeMap<usize, usize> = BTreeMap::new();

    fn walk(
        v: &Value,
        depth: usize,
        parent: Option<&str>,
        row_counts: &mut BTreeMap<usize, usize>,
        nodes: &mut Vec<GraphNode>,
        edges: &mut Vec<GraphEdge>,
    ) {
        let kind = v.get("kind").and_then(Value::as_str).unwrap_or("node");
        let id = v
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("{kind}_{}", nodes.len()));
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
        if let Some(children) = v.get("children").and_then(Value::as_array) {
            for c in children {
                walk(c, depth + 1, Some(&id), row_counts, nodes, edges);
            }
        }
    }

    if let Some(root) = raw.get("root") {
        walk(root, 0, None, &mut row_counts, &mut nodes, &mut edges);
    }
    (nodes, edges, BTreeSet::new())
}

fn parse_dialogue_graph(raw: &Value) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let entry = raw.get("entryNode").and_then(Value::as_str).unwrap_or("");
    let raw_nodes = raw
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    for (idx, n) in raw_nodes.iter().enumerate() {
        let id = n
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let is_entry = id == entry;
        let is_end = n.get("end").and_then(Value::as_bool).unwrap_or(false);
        let col = idx % 4;
        let row = idx / 4;
        let kind_tag = if is_entry {
            "entry"
        } else if is_end {
            "end"
        } else {
            "dialogue"
        };
        let color = if is_entry {
            GREEN
        } else if is_end {
            AMBER
        } else {
            ACCENT
        };
        nodes.push(GraphNode {
            id: id.clone(),
            label: id.clone(),
            kind_tag: kind_tag.to_string(),
            pos: [col as f32 * 188.0, row as f32 * 92.0],
            color,
            has_error: false,
            detail: n
                .get("lineKey")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        });
        if let Some(next) = n.get("next").and_then(Value::as_str) {
            edges.push(GraphEdge {
                from: id.clone(),
                to: next.to_string(),
                label: Some("next".to_string()),
                color: ACCENT,
            });
        }
        if let Some(choices) = n.get("choices").and_then(Value::as_array) {
            for ch in choices {
                if let Some(next) = ch.get("next").and_then(Value::as_str) {
                    edges.push(GraphEdge {
                        from: id.clone(),
                        to: next.to_string(),
                        label: ch.get("id").and_then(Value::as_str).map(str::to_string),
                        color: PURPLE,
                    });
                }
            }
        }
    }

    // BFS reachability from entryNode.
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

fn parse_anim_state_machine(raw: &Value) -> (Vec<GraphNode>, Vec<GraphEdge>, BTreeSet<String>) {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let default_state = raw
        .get("defaultState")
        .and_then(Value::as_str)
        .unwrap_or("");
    if let Some(states) = raw.get("states").and_then(Value::as_object) {
        for (idx, (name, val)) in states.iter().enumerate() {
            let is_def = name == default_state;
            let tag = if val.get("blendTree").is_some() {
                "blendTree"
            } else {
                val.get("clip").and_then(Value::as_str).unwrap_or("clip")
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
    }
    if let Some(trans) = raw.get("transitions").and_then(Value::as_array) {
        for tr in trans {
            if let (Some(from), Some(to)) = (
                tr.get("from").and_then(Value::as_str),
                tr.get("to").and_then(Value::as_str),
            ) {
                let cf = tr.get("crossfadeS").and_then(Value::as_f64).unwrap_or(0.0);
                edges.push(GraphEdge {
                    from: from.to_string(),
                    to: to.to_string(),
                    label: Some(format!("{cf:.2}s")),
                    color: TEAL,
                });
            }
        }
    }
    (nodes, edges, BTreeSet::new())
}
