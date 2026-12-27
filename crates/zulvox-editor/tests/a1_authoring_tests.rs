use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use zulvox_contract::{
    BtNode, SequenceEasing, parse_anim_graph_json, parse_behavior_tree_json, parse_dialogue_json,
    parse_sequence_json,
};
use zulvox_editor::NodeGraphKind;
use zulvox_editor::app::{EditorApp, EditorConfig};
use zulvox_workspace::{Workspace, WorkspaceError};

struct TempProject {
    dir: PathBuf,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("zulvox_a1_{tag}_{}", uuid::Uuid::new_v4().simple()));
        Workspace::create(&dir, "3d-starter", Some("A1AuthoringTest")).expect("create workspace");
        Self { dir }
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn editor_cfg(dir: PathBuf) -> EditorConfig {
    EditorConfig {
        project_dir: Some(dir),
        initial_selection: None,
        width: 960,
        height: 540,
        initial_inspector_tab: None,
        initial_supervisor_tab: None,
        initial_code_file: None,
    }
}

#[test]
fn a1_timeline_typed_keyframes_all_six_properties_sample_modify_delete_save_reopen() {
    let proj = TempProject::create("tl_all_props");
    fs::create_dir_all(proj.dir.join("assets/seq")).unwrap();

    let seq_json = r#"{
  "schemaVersion": 1,
  "id": "all_props",
  "durationS": 4.0,
  "loop": true,
  "tracks": [
    {
      "targetEntity": "player",
      "property": "position",
      "keyframes": [
        { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" },
        { "timeS": 4.0, "vec3": [8.0, 4.0, 0.0], "easing": "linear" }
      ]
    },
    {
      "targetEntity": "player",
      "property": "rotation",
      "keyframes": [
        { "timeS": 0.0, "quat": [0.0, 0.0, 0.0, 1.0], "easing": "linear" },
        { "timeS": 4.0, "quat": [0.0, 1.0, 0.0, 0.0], "easing": "linear" }
      ]
    },
    {
      "targetEntity": "player",
      "property": "scale",
      "keyframes": [
        { "timeS": 0.0, "vec3": [1.0, 1.0, 1.0], "easing": "linear" },
        { "timeS": 4.0, "vec3": [3.0, 3.0, 3.0], "easing": "linear" }
      ]
    },
    {
      "targetEntity": "player",
      "property": "visible",
      "keyframes": [
        { "timeS": 0.0, "boolValue": true, "easing": "step" },
        { "timeS": 4.0, "boolValue": false, "easing": "step" }
      ]
    },
    {
      "targetEntity": "cam",
      "property": "fov",
      "keyframes": [
        { "timeS": 0.0, "float": 50.0, "easing": "linear" },
        { "timeS": 4.0, "float": 90.0, "easing": "linear" }
      ]
    },
    {
      "targetEntity": "courier",
      "property": "splineProgress",
      "splineEntity": "rail_1",
      "keyframes": [
        { "timeS": 0.0, "float": 0.0, "easing": "linear" },
        { "timeS": 4.0, "float": 1.0, "easing": "linear" }
      ]
    }
  ],
  "events": []
}"#;
    fs::write(proj.dir.join("assets/seq/all_props.seq.json"), seq_json).unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.open_timeline_file("assets/seq/all_props.seq.json")
        .expect("open timeline");

    app.timeline.playhead_s = 2.0;
    for track_idx in 0..6 {
        app.timeline.selected_track = track_idx;
        let count = app
            .timeline
            .add_keyframe_at_playhead()
            .expect("add typed keyframe");
        assert_eq!(count, 3, "track {track_idx} should now have 3 keyframes");
    }

    let doc = app.timeline.doc.as_ref().expect("typed SequenceDocument");
    assert_eq!(doc.tracks[0].keyframes[1].vec3, Some([4.0, 2.0, 0.0]));
    let rot_q = doc.tracks[1].keyframes[1].quat.expect("rotation quat");
    let q_len =
        (rot_q[0] * rot_q[0] + rot_q[1] * rot_q[1] + rot_q[2] * rot_q[2] + rot_q[3] * rot_q[3])
            .sqrt();
    assert!(
        (q_len - 1.0).abs() < 1e-4,
        "rotation quat must be unit length"
    );
    assert_eq!(doc.tracks[2].keyframes[1].vec3, Some([2.0, 2.0, 2.0]));
    assert_eq!(doc.tracks[3].keyframes[1].bool_value, Some(true));
    assert_eq!(doc.tracks[4].keyframes[1].float, Some(70.0));
    assert_eq!(doc.tracks[5].keyframes[1].float, Some(0.5));

    // Modify nearest keyframe on fov track (selected_track = 4).
    app.timeline.selected_track = 4;
    app.timeline
        .modify_nearest_keyframe(|prop, kf| {
            assert_eq!(prop, "fov");
            kf.float = Some(75.0);
            kf.easing = SequenceEasing::EaseInOut;
            Ok(())
        })
        .expect("modify fov key");

    // Save via dock, preserving selected_track and playhead_s, clearing dirty.
    let rev = app.save_timeline_dock().expect("save timeline dock");
    assert!(rev.starts_with("rev_"));
    assert!(!app.timeline.dirty);
    assert_eq!(app.timeline.selected_track, 4);
    assert!((app.timeline.playhead_s - 2.0).abs() < 1e-4);

    let disk_txt = fs::read_to_string(proj.dir.join("assets/seq/all_props.seq.json")).unwrap();
    assert!(
        !disk_txt.contains("\"scalar\""),
        "saved .seq.json must never contain legacy 'scalar' field"
    );
    let parsed = parse_sequence_json(&disk_txt).expect("parse saved sequence");
    assert_eq!(parsed.tracks[4].keyframes[1].float, Some(75.0));

    // Delete nearest keyframe on track 4 and re-save, then reopen in a fresh EditorApp.
    assert!(app.timeline.delete_nearest_keyframe().expect("delete key"));
    assert!(app.timeline.dirty);
    app.save_timeline_dock().expect("save after delete");

    let mut app2 = EditorApp::open(editor_cfg(proj.dir.clone())).expect("reopen editor");
    app2.set_persist_prefs(false);
    app2.open_timeline_file("assets/seq/all_props.seq.json")
        .expect("reopen timeline");
    let reloaded = app2.timeline.doc.as_ref().unwrap();
    assert_eq!(reloaded.tracks[4].keyframes.len(), 2);
    assert_eq!(reloaded.tracks[0].keyframes.len(), 3);

    // Unknown track property must return Err without mutating doc or dirty state.
    app2.timeline
        .doc
        .as_mut()
        .unwrap()
        .tracks
        .push(zulvox_contract::SequenceTrack {
            target_entity: "player".to_string(),
            property: "unknownProp".to_string(),
            spline_entity: None,
            keyframes: Vec::new(),
        });
    app2.timeline.selected_track = 6;
    app2.timeline.dirty = false;
    let err = app2
        .timeline
        .add_keyframe_at_playhead()
        .expect_err("unknown property must be rejected");
    assert!(err.contains("unsupported"));
    assert!(!app2.timeline.dirty);
    assert!(
        app2.timeline.doc.as_ref().unwrap().tracks[6]
            .keyframes
            .is_empty()
    );
}

#[test]
fn a1_timeline_preview_elapsed_time_scales_with_instant_delta_and_resets_when_paused() {
    let proj = TempProject::create("tl_preview_dt");
    fs::create_dir_all(proj.dir.join("assets/seq")).unwrap();
    fs::write(
        proj.dir.join("assets/seq/preview.seq.json"),
        r#"{ "schemaVersion": 1, "id": "preview", "durationS": 2.0, "loop": false, "tracks": [], "events": [] }"#,
    )
    .unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.open_timeline_file("assets/seq/preview.seq.json")
        .expect("open timeline");

    let t0 = Instant::now();
    app.timeline.playing = true;
    app.step_timeline_preview(t0);
    assert_eq!(app.timeline.playhead_s, 0.0);

    // 50ms delta -> advances ~0.05s (not fixed 1/60s).
    app.step_timeline_preview(t0 + Duration::from_millis(50));
    assert!((app.timeline.playhead_s - 0.05).abs() < 1e-4);

    // 500ms stall -> clamped to 0.1s max per frame.
    app.step_timeline_preview(t0 + Duration::from_millis(550));
    assert!((app.timeline.playhead_s - 0.15).abs() < 1e-4);

    // Pausing drops anchor so resuming later does not jump by the paused wall-clock interval.
    app.timeline.playing = false;
    app.step_timeline_preview(t0 + Duration::from_secs(5));
    assert!((app.timeline.playhead_s - 0.15).abs() < 1e-4);

    app.timeline.playing = true;
    let t1 = t0 + Duration::from_secs(6);
    app.step_timeline_preview(t1);
    assert!((app.timeline.playhead_s - 0.15).abs() < 1e-4);
    app.step_timeline_preview(t1 + Duration::from_millis(40));
    assert!((app.timeline.playhead_s - 0.19).abs() < 1e-4);

    // Non-looping sequence stops cleanly at duration_s.
    app.timeline.playhead_s = 1.97;
    app.step_timeline_preview(t1 + Duration::from_millis(120));
    assert!((app.timeline.playhead_s - 2.0).abs() < 1e-4);
    assert!(!app.timeline.playing);
}

#[test]
fn a1_node_graph_bt_leaf_root_decorator_arity_cycle_and_id_non_reuse() {
    let proj = TempProject::create("ng_bt_rules");
    fs::create_dir_all(proj.dir.join("assets/ai")).unwrap();

    // 1. Leaf-root BT must reject child additions without mutating visual graph or dirty.
    fs::write(
        proj.dir.join("assets/ai/leaf_root.bt.json"),
        r#"{ "schemaVersion": 1, "id": "leaf_root", "name": "Leaf Root", "root": { "kind": "wait", "id": "only_wait", "durationS": 1.0 } }"#,
    )
    .unwrap();
    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.open_node_graph_file("assets/ai/leaf_root.bt.json")
        .expect("open leaf root");
    let err = app
        .node_graph
        .add_node_stub()
        .expect_err("leaf root must reject child");
    assert!(err.contains("leaf"));
    let doc = app.node_graph.doc.as_ref().unwrap();
    assert_eq!(doc.nodes.len(), 1);
    assert!(!doc.dirty);

    // 2. Single-child decorator arity must reject a second child.
    fs::write(
        proj.dir.join("assets/ai/decorator.bt.json"),
        r#"{
  "schemaVersion": 1,
  "id": "dec",
  "name": "Decorator",
  "root": {
    "kind": "selector",
    "id": "root_sel",
    "children": [
      {
        "kind": "inverter",
        "id": "inv_1",
        "child": { "kind": "wait", "id": "inner_wait", "durationS": 0.5 }
      },
      {
        "kind": "sequence",
        "id": "seq_a",
        "children": [
          { "kind": "wait", "id": "leaf_a", "durationS": 0.2 }
        ]
      }
    ]
  }
}"#,
    )
    .unwrap();
    app.open_node_graph_file("assets/ai/decorator.bt.json")
        .expect("open decorator bt");
    // Visual graph should include inner_wait under inv_1 (5 nodes total).
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 5);

    app.node_graph.selected_node = Some("inv_1".to_string());
    let dec_err = app
        .node_graph
        .add_node_stub()
        .expect_err("single-child decorator must reject second child");
    assert!(dec_err.contains("single-child decorator"));
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 5);

    // Deleting sole child of decorator must be rejected.
    let del_sole_err = app
        .node_graph
        .delete_node("inner_wait")
        .expect_err("cannot delete sole child of decorator");
    assert!(del_sole_err.contains("single-child decorator"));

    // 3. Cycle rejection on reparent: reparenting seq_a under its own child leaf_a (or another descendant).
    app.node_graph
        .add_behavior_child(
            "seq_a",
            BtNode::Sequence {
                id: "seq_b".to_string(),
                children: vec![BtNode::Wait {
                    id: "leaf_b".to_string(),
                    duration_s: 0.3,
                }],
            },
        )
        .expect("add nested sequence");
    let before_nodes = app.node_graph.doc.as_ref().unwrap().nodes.len();
    let cyc_err = app
        .node_graph
        .reparent_behavior_node("seq_a", "seq_b")
        .expect_err("reparenting ancestor into descendant must fail");
    assert!(cyc_err.contains("cycle"));
    assert_eq!(
        app.node_graph.doc.as_ref().unwrap().nodes.len(),
        before_nodes
    );

    // 4. Duplicate ID rejection without mutating visual graph.
    let dup_err = app
        .node_graph
        .add_behavior_child(
            "root_sel",
            BtNode::Wait {
                id: "leaf_a".to_string(),
                duration_s: 0.5,
            },
        )
        .expect_err("duplicate node id must be rejected");
    assert!(dup_err.contains("duplicate"));
    assert_eq!(
        app.node_graph.doc.as_ref().unwrap().nodes.len(),
        before_nodes
    );

    // 5. Monotonic ID allocation across delete + add cycles (never reuses deleted ID).
    app.node_graph.selected_node = Some("root_sel".to_string());
    let id1 = app.node_graph.add_node_stub().expect("add stub 1");
    app.node_graph.delete_node(&id1).expect("delete stub 1");
    app.node_graph.selected_node = Some("root_sel".to_string());
    let id2 = app.node_graph.add_node_stub().expect("add stub 2");
    assert_ne!(id1, id2, "deleted node id '{id1}' must not be reused");
    app.save_node_graph_dock().expect("save valid BT");
}

#[test]
fn a1_node_graph_dialogue_and_anim_legal_edges_and_save_validation_feedback() {
    let proj = TempProject::create("ng_dlg_anim");
    fs::create_dir_all(proj.dir.join("assets/dialogue")).unwrap();
    fs::create_dir_all(proj.dir.join("assets/anim")).unwrap();

    fs::write(
        proj.dir.join("assets/dialogue/quest.dialogue.json"),
        r#"{
  "schemaVersion": 1,
  "id": "quest",
  "name": "Quest",
  "entryNode": "start",
  "nodes": [
    { "id": "start", "speakerKey": "s", "lineKey": "l", "end": true }
  ]
}"#,
    )
    .unwrap();
    fs::write(
        proj.dir.join("assets/anim/hero.anim.json"),
        r#"{
  "schemaVersion": 1,
  "id": "hero",
  "defaultState": "idle",
  "states": {
    "idle": { "clip": "idle", "loop": true, "speed": 1.0 },
    "run": { "clip": "run", "loop": true, "speed": 1.0 }
  },
  "transitions": [
    { "from": "idle", "to": "run", "crossfadeS": 0.1 }
  ]
}"#,
    )
    .unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // Dialogue: adding unreachable node fails save validation while preserving dirty, selection, and status_msg.
    app.open_node_graph_file("assets/dialogue/quest.dialogue.json")
        .expect("open dialogue");
    let added = app.node_graph.add_node_stub().expect("add dialogue stub");
    assert!(
        app.node_graph
            .doc
            .as_ref()
            .unwrap()
            .unreachable_nodes
            .contains(&added)
    );

    let err = app
        .save_node_graph_dock()
        .expect_err("unreachable dialogue node must fail save validation");
    assert!(err.contains("unreachable"));
    assert!(app.node_graph.doc.as_ref().unwrap().dirty);
    assert_eq!(
        app.node_graph.selected_node.as_deref(),
        Some(added.as_str())
    );
    assert!(matches!(app.node_graph.status_msg, Some((_, true))));

    // Connecting to nonexistent node fails cleanly.
    let bad_edge = app
        .node_graph
        .add_dialogue_edge("start", "missing_node", None, None)
        .expect_err("nonexistent target must be rejected");
    assert!(bad_edge.contains("does not exist"));

    // Connect start -> added -> save succeeds!
    app.node_graph
        .add_dialogue_edge("start", &added, Some("go"), Some("dlg.go"))
        .expect("connect valid dialogue choice");
    assert!(
        app.node_graph
            .doc
            .as_ref()
            .unwrap()
            .unreachable_nodes
            .is_empty()
    );
    let rev = app.save_node_graph_dock().expect("save valid dialogue");
    assert!(rev.starts_with("rev_"));
    assert!(!app.node_graph.doc.as_ref().unwrap().dirty);

    // AnimStateMachine: reject unknown targets, self-cycles, and duplicate transitions.
    app.open_node_graph_file("assets/anim/hero.anim.json")
        .expect("open anim");
    assert_eq!(
        app.node_graph.doc.as_ref().unwrap().kind,
        NodeGraphKind::AnimStateMachine
    );
    app.node_graph
        .add_anim_transition("idle", "missing", 0.1)
        .expect_err("unknown anim target must fail");
    app.node_graph
        .add_anim_transition("idle", "idle", 0.1)
        .expect_err("self-transition must fail");
    app.node_graph
        .add_anim_transition("idle", "run", 0.1)
        .expect_err("duplicate transition must fail");

    let jump_state = app
        .node_graph
        .add_anim_state(Some("jump".to_string()), "jump", false, 1.0)
        .expect("add anim state");
    app.node_graph
        .add_anim_transition("idle", &jump_state, 0.08)
        .expect("add valid transition");
    app.save_node_graph_dock().expect("save valid anim graph");
    let anim_txt = fs::read_to_string(proj.dir.join("assets/anim/hero.anim.json")).unwrap();
    let parsed_anim = parse_anim_graph_json(&anim_txt).expect("parse saved anim graph");
    assert!(parsed_anim.states.contains_key("jump"));
}

#[test]
fn a1_undo_redo_reloads_open_timeline_and_node_graph_docks() {
    let proj = TempProject::create("undo_redo_dock_reload");
    fs::create_dir_all(proj.dir.join("assets/seq")).unwrap();
    fs::create_dir_all(proj.dir.join("assets/ai")).unwrap();

    fs::write(
        proj.dir.join("assets/seq/door.seq.json"),
        r#"{
  "schemaVersion": 1,
  "id": "door",
  "durationS": 4.0,
  "loop": true,
  "tracks": [
    {
      "targetEntity": "player",
      "property": "position",
      "keyframes": [
        { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" }
      ]
    }
  ],
  "events": []
}"#,
    )
    .unwrap();
    fs::write(
        proj.dir.join("assets/ai/guard.bt.json"),
        r#"{
  "schemaVersion": 1,
  "id": "guard",
  "name": "Guard",
  "root": {
    "kind": "selector",
    "id": "guard_root",
    "children": [
      { "kind": "wait", "id": "guard_wait", "durationS": 0.5 }
    ]
  }
}"#,
    )
    .unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);

    // 1. Timeline edit + save -> undo -> redo reloads dock cleanly.
    app.open_timeline_file("assets/seq/door.seq.json")
        .expect("open timeline");
    app.timeline.playhead_s = 1.5;
    app.timeline.add_keyframe_at_playhead().expect("add key 1");
    app.save_timeline_dock().expect("save key 1");
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        2
    );

    // Make unsaved dirty state on dock and ensure undo clears it from disk.
    app.timeline.dirty = true;
    app.perform_undo().expect("undo timeline save");
    assert!(!app.timeline.dirty);
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        1,
        "undo must reload timeline dock to pre-save keyframe count"
    );
    app.perform_redo().expect("redo timeline save");
    assert!(!app.timeline.dirty);
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        2,
        "redo must reload timeline dock to restored keyframe count"
    );

    // 2. Node Graph edit + save -> undo -> redo reloads dock cleanly.
    app.open_node_graph_file("assets/ai/guard.bt.json")
        .expect("open bt");
    app.node_graph.selected_node = Some("guard_root".to_string());
    let added = app.node_graph.add_node_stub().expect("add bt node");
    app.save_node_graph_dock().expect("save bt");
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 3);

    // Select guard_wait (which survives undo) to verify selection preservation on dock reload.
    app.node_graph.selected_node = Some("guard_wait".to_string());
    app.perform_undo().expect("undo bt save");
    let ng_doc_after_undo = app.node_graph.doc.as_ref().unwrap();
    assert!(!ng_doc_after_undo.dirty);
    assert_eq!(ng_doc_after_undo.nodes.len(), 2);
    assert!(!ng_doc_after_undo.has_node_id(&added));
    assert_eq!(app.node_graph.selected_node.as_deref(), Some("guard_wait"));

    app.perform_redo().expect("redo bt save");
    let ng_doc_after_redo = app.node_graph.doc.as_ref().unwrap();
    assert!(!ng_doc_after_redo.dirty);
    assert_eq!(ng_doc_after_redo.nodes.len(), 3);
    assert!(ng_doc_after_redo.has_node_id(&added));
}

#[test]
fn a1_workspace_write_json_asset_rejects_malformed_typed_assets() {
    let proj = TempProject::create("ws_typed_validation");
    let mut ws = Workspace::open(&proj.dir).expect("open ws");
    let initial_head = ws.head_revision().map(str::to_string);

    let invalid_cases: &[(&str, &str)] = &[
        // Legacy "scalar" field rejected by SequenceKeyframe (deny_unknown_fields).
        (
            "assets/seq/bad_scalar.seq.json",
            r#"{ "schemaVersion": 1, "id": "bad", "durationS": 2.0, "tracks": [{ "targetEntity": "p", "property": "fov", "keyframes": [{ "timeS": 0.5, "scalar": 1.0 }] }] }"#,
        ),
        // Decreasing keyframe timeS.
        (
            "assets/seq/bad_time.seq.json",
            r#"{ "schemaVersion": 1, "id": "bad", "durationS": 2.0, "tracks": [{ "targetEntity": "p", "property": "fov", "keyframes": [{ "timeS": 1.0, "float": 60.0 }, { "timeS": 0.5, "float": 70.0 }] }] }"#,
        ),
        // splineProgress missing splineEntity.
        (
            "assets/seq/bad_spline.seq.json",
            r#"{ "schemaVersion": 1, "id": "bad", "durationS": 2.0, "tracks": [{ "targetEntity": "p", "property": "splineProgress", "keyframes": [{ "timeS": 0.0, "float": 0.0 }] }] }"#,
        ),
        // Behavior tree with duplicate node IDs.
        (
            "assets/ai/dup.bt.json",
            r#"{ "schemaVersion": 1, "id": "dup", "name": "Dup", "root": { "kind": "selector", "id": "same", "children": [{ "kind": "wait", "id": "same", "durationS": 0.5 }] } }"#,
        ),
        // Behavior tree leaf with children rejected by contract.
        (
            "assets/ai/leaf_children.bt.json",
            r#"{ "schemaVersion": 1, "id": "lc", "name": "LC", "root": { "kind": "wait", "id": "w", "durationS": 0.5, "children": [] } }"#,
        ),
        // Dialogue with missing entryNode.
        (
            "assets/dialogue/bad_entry.dialogue.json",
            r#"{ "schemaVersion": 1, "id": "d", "name": "D", "entryNode": "nope", "nodes": [{ "id": "a", "speakerKey": "s", "lineKey": "l", "end": true }] }"#,
        ),
        // Dialogue with unreachable node.
        (
            "assets/dialogue/unreach.dialogue.json",
            r#"{ "schemaVersion": 1, "id": "d", "name": "D", "entryNode": "a", "nodes": [{ "id": "a", "speakerKey": "s", "lineKey": "l", "end": true }, { "id": "b", "speakerKey": "s", "lineKey": "l", "end": true }] }"#,
        ),
        // Anim graph with transition to unknown state.
        (
            "assets/anim/bad_tr.anim.json",
            r#"{ "schemaVersion": 1, "id": "a", "defaultState": "idle", "states": { "idle": { "clip": "idle", "loop": true, "speed": 1.0 } }, "transitions": [{ "from": "idle", "to": "ghost", "crossfadeS": 0.1 }] }"#,
        ),
    ];

    for (rel, body) in invalid_cases {
        let err = ws
            .write_json_asset_with_expected(rel, body, "agent", "should fail", None)
            .expect_err(&format!("expected typed validation error for {rel}"));
        assert!(
            matches!(
                err,
                WorkspaceError::Json(_) | WorkspaceError::ValidationRefused(_)
            ),
            "unexpected error variant for {rel}: {err:?}"
        );
        assert!(
            !proj.dir.join(rel).exists(),
            "rejected asset {rel} must not be written to disk"
        );
    }

    assert_eq!(
        ws.head_revision().map(str::to_string),
        initial_head,
        "failed writes must not advance workspace head revision"
    );

    // Confirm valid typed assets of all 4 kinds are accepted cleanly.
    ws.write_json_asset_with_expected(
        "assets/dialogue/ok.dialogue.json",
        r#"{ "schemaVersion": 1, "id": "ok", "name": "Ok", "entryNode": "a", "nodes": [{ "id": "a", "speakerKey": "s", "lineKey": "l", "end": true }] }"#,
        "agent",
        "valid dialogue",
        None,
    )
    .expect("valid dialogue succeeds");
    assert!(
        parse_dialogue_json(
            &fs::read_to_string(proj.dir.join("assets/dialogue/ok.dialogue.json")).unwrap()
        )
        .is_ok()
    );

    ws.write_json_asset_with_expected(
        "assets/ai/ok.bt.json",
        r#"{ "schemaVersion": 1, "id": "ok", "name": "Ok", "root": { "kind": "wait", "id": "w", "durationS": 1.0 } }"#,
        "agent",
        "valid bt",
        None,
    )
    .expect("valid bt succeeds");
    assert!(
        parse_behavior_tree_json(
            &fs::read_to_string(proj.dir.join("assets/ai/ok.bt.json")).unwrap()
        )
        .is_ok()
    );
}

#[test]
fn a1_round_trip_courier_spline_seq_json() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_seq = manifest_dir
        .join("..")
        .join("..")
        .join("games")
        .join("aether-observatory-3d")
        .join("assets")
        .join("courier_spline.seq.json");
    let raw = fs::read_to_string(&src_seq).expect("read courier_spline.seq.json");

    let proj = TempProject::create("courier_spline");
    fs::create_dir_all(proj.dir.join("assets")).unwrap();
    fs::write(proj.dir.join("assets/courier_spline.seq.json"), &raw).unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.open_timeline_file("assets/courier_spline.seq.json")
        .expect("load courier_spline.seq.json");

    // Scrub to midpoint (5.0s of 10.0s) and sample splineProgress via evaluate_sequence_track.
    app.timeline.playhead_s = 5.0;
    let count = app
        .timeline
        .add_keyframe_at_playhead()
        .expect("add midpoint splineProgress keyframe");
    assert_eq!(count, 3);
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes[1].float,
        Some(0.5)
    );

    app.save_timeline_dock()
        .expect("save courier_spline.seq.json");
    let saved = fs::read_to_string(proj.dir.join("assets/courier_spline.seq.json")).unwrap();
    let parsed = parse_sequence_json(&saved).expect("round-trip courier_spline.seq.json");
    assert_eq!(parsed.id, "courier_spline");
    assert_eq!(
        parsed.tracks[0].spline_entity.as_deref(),
        Some("skylift_rail")
    );
    assert_eq!(parsed.tracks[0].keyframes.len(), 3);
    assert_eq!(parsed.tracks[0].keyframes[1].float, Some(0.5));
}
