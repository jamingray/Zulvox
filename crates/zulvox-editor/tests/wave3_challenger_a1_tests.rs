use std::fs;
use std::path::PathBuf;

use zulvox_contract::{BtNode, parse_sequence_json};
use zulvox_editor::app::{EditorApp, EditorConfig};
use zulvox_editor::{NodeGraphState, TimelineState};
use zulvox_workspace::{Workspace, WorkspaceError};

struct TempProject {
    dir: PathBuf,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_ch_a1_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        Workspace::create(&dir, "3d-starter", Some("ChallengerA1")).expect("create workspace");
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
fn challenger_a1_corrupt_scalar_seq_preserves_prior_state_and_rejects_write() {
    let valid_seq = r#"{
  "schemaVersion": 1,
  "id": "valid_seq",
  "durationS": 4.0,
  "loop": false,
  "tracks": [
    {
      "targetEntity": "player",
      "property": "fov",
      "keyframes": [
        { "timeS": 0.0, "float": 55.0, "easing": "linear" },
        { "timeS": 4.0, "float": 85.0, "easing": "linear" }
      ]
    }
  ],
  "events": []
}"#;
    let corrupt_scalar_seq = r#"{
  "schemaVersion": 1,
  "id": "bad_scalar",
  "durationS": 4.0,
  "loop": false,
  "tracks": [
    {
      "targetEntity": "player",
      "property": "fov",
      "keyframes": [
        { "timeS": 1.0, "scalar": 70.0, "easing": "linear" }
      ]
    }
  ],
  "events": []
}"#;

    let mut tl = TimelineState::default();
    tl.load_json("assets/seq/valid.seq.json", valid_seq)
        .expect("load valid seq");
    tl.playhead_s = 1.75;
    tl.dirty = true;

    let err = tl
        .load_json("assets/seq/corrupt.seq.json", corrupt_scalar_seq)
        .expect_err("corrupt .seq.json with 'scalar' field must be rejected");
    assert!(
        err.contains("scalar") || err.contains("unknown field"),
        "unexpected error: {err}"
    );
    // Prior valid state must be completely untouched on failed load.
    assert_eq!(tl.rel_path.as_deref(), Some("assets/seq/valid.seq.json"));
    assert!((tl.playhead_s - 1.75).abs() < 1e-6);
    assert!(tl.dirty);
    assert_eq!(tl.doc.as_ref().unwrap().id, "valid_seq");

    // Workspace write boundary also rejects corrupt scalar seq without advancing head.
    let proj = TempProject::create("scalar_ws");
    let mut ws = Workspace::open(&proj.dir).expect("open ws");
    let head_before = ws.head_revision().map(str::to_string);
    let ws_err = ws
        .write_json_asset_with_expected(
            "assets/seq/corrupt.seq.json",
            corrupt_scalar_seq,
            "challenger",
            "write corrupt scalar seq",
            None,
        )
        .expect_err("workspace must reject scalar field in .seq.json");
    assert!(matches!(
        ws_err,
        WorkspaceError::Json(_) | WorkspaceError::ValidationRefused(_)
    ));
    assert!(!proj.dir.join("assets/seq/corrupt.seq.json").exists());
    assert_eq!(ws.head_revision().map(str::to_string), head_before);

    // Semantic validation rejects wrong typed field for property (e.g. vec3 on fov or zero quat on rotation).
    tl.doc.as_mut().unwrap().tracks[0].keyframes[0].vec3 = Some([1.0, 2.0, 3.0]);
    let sem_err = tl
        .serialize_pretty()
        .expect_err("fov keyframe with extra vec3 must fail validate/serialize");
    assert!(sem_err.contains("sequence-invalid") || sem_err.contains("float"));
}

#[test]
fn challenger_a1_leaf_root_bt_and_id_collision_and_cycles() {
    // 1. Every leaf variant as root must reject child addition without mutating next_seq or dirty.
    for (kind_name, root_json) in [
        ("wait", r#"{ "kind": "wait", "id": "r", "durationS": 1.0 }"#),
        (
            "move-to",
            r#"{ "kind": "move-to", "id": "r", "position": [1,0,1], "stopDistance": 0.5 }"#,
        ),
        (
            "emit-event",
            r#"{ "kind": "emit-event", "id": "r", "event": "ping" }"#,
        ),
        (
            "check-blackboard",
            r#"{ "kind": "check-blackboard", "id": "r", "key": "k" }"#,
        ),
        (
            "set-blackboard",
            r#"{ "kind": "set-blackboard", "id": "r", "key": "k", "value": true }"#,
        ),
        (
            "script-leaf",
            r#"{ "kind": "script-leaf", "id": "r", "action": "onTick" }"#,
        ),
    ] {
        let bt_json = format!(
            r#"{{ "schemaVersion": 1, "id": "leaf_{kind_name}", "name": "Leaf", "root": {root_json} }}"#
        );
        let mut ng = NodeGraphState::default();
        ng.load_json("assets/ai/leaf.bt.json", &bt_json)
            .expect("load leaf root bt");
        let seq_before = ng.next_seq;
        let err = ng.add_node_stub().expect_err(&format!(
            "leaf root '{kind_name}' must reject add_node_stub"
        ));
        assert!(
            err.contains("leaf"),
            "unexpected err for {kind_name}: {err}"
        );
        assert_eq!(
            ng.next_seq, seq_before,
            "failed add must not advance next_seq"
        );
        assert!(!ng.doc.as_ref().unwrap().dirty);
        assert_eq!(ng.doc.as_ref().unwrap().nodes.len(), 1);
    }

    // 2. Delete + add node ID collision across multiple deletions and explicit IDs.
    let bt_ids_json = r#"{
  "schemaVersion": 1,
  "id": "ids",
  "name": "IDs",
  "root": {
    "kind": "selector",
    "id": "root_sel",
    "children": [
      { "kind": "wait", "id": "node_1", "durationS": 0.2 },
      { "kind": "wait", "id": "node_2", "durationS": 0.2 },
      { "kind": "wait", "id": "node_3", "durationS": 0.2 }
    ]
  }
}"#;
    let mut ng = NodeGraphState::default();
    ng.load_json("assets/ai/ids.bt.json", bt_ids_json)
        .expect("load ids bt");
    ng.delete_node("node_2").expect("delete middle node_2");
    ng.delete_node("node_3").expect("delete highest node_3");
    ng.selected_node = Some("root_sel".to_string());
    let new_a = ng.add_node_stub().expect("add stub A");
    assert_ne!(new_a, "node_1");
    assert_ne!(new_a, "node_2");
    assert_ne!(new_a, "node_3");
    assert_eq!(new_a, "node_5");

    // Pre-occupy node_6 via add_behavior_child, then add_node_stub must skip to node_7.
    ng.add_behavior_child(
        "root_sel",
        BtNode::Wait {
            id: "node_6".to_string(),
            duration_s: 0.4,
        },
    )
    .expect("add explicit node_6");
    ng.selected_node = Some("root_sel".to_string());
    let new_b = ng.add_node_stub().expect("add stub B");
    assert_eq!(
        new_b, "node_7",
        "must skip occupied node_6 without collision"
    );

    // Subtree with internal duplicate ID must be rejected by add_behavior_child.
    let dup_subtree = BtNode::Sequence {
        id: "sub_x".to_string(),
        children: vec![BtNode::Wait {
            id: "sub_x".to_string(),
            duration_s: 0.1,
        }],
    };
    let dup_err = ng
        .add_behavior_child("root_sel", dup_subtree)
        .expect_err("self-duplicate subtree must be rejected");
    assert!(dup_err.contains("duplicate"));

    // 3. Cyclic graph probes: self-reparent, ancestor-under-descendant, add_edge cycle, unreachable dialogue cycle.
    let cyc_bt = r#"{
  "schemaVersion": 1,
  "id": "cyc",
  "name": "Cycle",
  "root": {
    "kind": "selector",
    "id": "root",
    "children": [
      {
        "kind": "sequence",
        "id": "anc",
        "children": [
          {
            "kind": "sequence",
            "id": "mid",
            "children": [
              { "kind": "wait", "id": "leaf", "durationS": 0.5 }
            ]
          }
        ]
      }
    ]
  }
}"#;
    ng.load_json("assets/ai/cyc.bt.json", cyc_bt)
        .expect("load cyc bt");
    assert!(ng.reparent_behavior_node("anc", "anc").is_err());
    assert!(ng.reparent_behavior_node("root", "mid").is_err());
    assert!(ng.reparent_behavior_node("anc", "mid").is_err());
    assert!(ng.reparent_behavior_node("anc", "leaf").is_err());
    assert!(ng.add_edge("mid", "anc").is_err());
    assert!(ng.add_edge("leaf", "anc").is_err());

    // Dialogue unreachable 2-node cycle must be flagged unreachable and fail validation.
    let cyc_dlg = r#"{
  "schemaVersion": 1,
  "id": "cyc_dlg",
  "name": "CycDlg",
  "entryNode": "start",
  "nodes": [
    { "id": "start", "speakerKey": "s", "lineKey": "l", "end": true },
    { "id": "iso_a", "speakerKey": "s", "lineKey": "l", "next": "iso_b", "end": false },
    { "id": "iso_b", "speakerKey": "s", "lineKey": "l", "next": "iso_a", "end": false }
  ]
}"#;
    ng.load_json("assets/dialogue/cyc.dialogue.json", cyc_dlg)
        .expect("load cyc dlg");
    assert!(ng.doc.as_ref().unwrap().unreachable_nodes.contains("iso_a"));
    assert!(ng.doc.as_ref().unwrap().unreachable_nodes.contains("iso_b"));
    assert!(ng.validate().is_err());
}

#[test]
fn challenger_a1_undo_redo_interleaved_and_new_file_reverts_open_docks() {
    let proj = TempProject::create("interleaved_undo");
    fs::create_dir_all(proj.dir.join("assets/seq")).unwrap();
    fs::create_dir_all(proj.dir.join("assets/ai")).unwrap();

    fs::write(
        proj.dir.join("assets/seq/cam.seq.json"),
        r#"{
  "schemaVersion": 1,
  "id": "cam",
  "durationS": 4.0,
  "loop": false,
  "tracks": [
    {
      "targetEntity": "player",
      "property": "fov",
      "keyframes": [{ "timeS": 0.0, "float": 60.0, "easing": "linear" }]
    }
  ],
  "events": []
}"#,
    )
    .unwrap();
    fs::write(
        proj.dir.join("assets/ai/patrol.bt.json"),
        r#"{
  "schemaVersion": 1,
  "id": "patrol",
  "name": "Patrol",
  "root": {
    "kind": "selector",
    "id": "root_sel",
    "children": [{ "kind": "wait", "id": "w1", "durationS": 0.5 }]
  }
}"#,
    )
    .unwrap();

    let mut app = EditorApp::open(editor_cfg(proj.dir.clone())).expect("open editor");
    app.set_persist_prefs(false);
    app.open_timeline_file("assets/seq/cam.seq.json")
        .expect("open timeline");
    app.open_node_graph_file("assets/ai/patrol.bt.json")
        .expect("open node graph");

    // Rev 1: Timeline edit + save
    app.timeline.playhead_s = 2.0;
    app.timeline.add_keyframe_at_playhead().expect("add key");
    app.save_timeline_dock().expect("save timeline rev1");
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        2
    );

    // Rev 2: NodeGraph edit + save
    app.node_graph.selected_node = Some("root_sel".to_string());
    let added_node = app.node_graph.add_node_stub().expect("add bt node");
    app.save_node_graph_dock().expect("save bt rev2");
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 3);

    // Undo Rev 2 -> NodeGraph reverts to 2 nodes, Timeline remains at 2 keyframes.
    app.perform_undo().expect("undo rev2");
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 2);
    assert!(
        !app.node_graph
            .doc
            .as_ref()
            .unwrap()
            .has_node_id(&added_node)
    );
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        2
    );

    // Undo Rev 1 -> Timeline reverts to 1 keyframe, preserving playhead_s=2.0.
    app.perform_undo().expect("undo rev1");
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        1
    );
    assert!((app.timeline.playhead_s - 2.0).abs() < 1e-4);

    // Redo Rev 1 & Rev 2 -> both docks reload back to saved states.
    app.perform_redo().expect("redo rev1");
    assert_eq!(
        app.timeline.doc.as_ref().unwrap().tracks[0].keyframes.len(),
        2
    );
    app.perform_redo().expect("redo rev2");
    assert_eq!(app.node_graph.doc.as_ref().unwrap().nodes.len(), 3);
    assert!(
        app.node_graph
            .doc
            .as_ref()
            .unwrap()
            .has_node_id(&added_node)
    );

    // Also test reverting a brand-new .seq.json file created via save_json_asset_from_dock:
    // undo deletes the file and clears the open dock cleanly instead of leaving stale dirty data.
    let new_seq_txt = r#"{
  "schemaVersion": 1,
  "id": "brand_new",
  "durationS": 2.0,
  "loop": false,
  "tracks": [],
  "events": []
}
"#;
    app.save_json_asset_from_dock(
        "assets/seq/brand_new.seq.json",
        new_seq_txt,
        "create new seq",
    )
    .expect("save brand new seq");
    app.open_timeline_file("assets/seq/brand_new.seq.json")
        .expect("open brand new seq");
    app.timeline.dirty = true;
    app.perform_undo().expect("undo brand new seq creation");
    assert!(!proj.dir.join("assets/seq/brand_new.seq.json").exists());
    assert!(app.timeline.doc.is_none());
    assert!(app.timeline.rel_path.is_none());
    assert!(!app.timeline.dirty);
    let _ = parse_sequence_json(new_seq_txt).unwrap();
}
