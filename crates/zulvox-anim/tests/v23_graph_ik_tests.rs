use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};
use zulvox_anim::{
    AnimGraphState, AnimParamValue, JointDef, RiggedCharacterSpec, SkinnedAsset,
    evaluate_anim_graph_pose, generate_rigged_character_glb, load_skinned_glb_bytes, rest_pose,
    skin_mesh_vertices, solve_two_bone_ik, step_anim_graph,
};
use zulvox_contract::{IkChainSpec, parse_anim_graph_json};

fn make_3joint_leg_rig() -> SkinnedAsset {
    // hip (0, 2, 0) -> knee (0, 1, 0) -> ankle (0, 0, 0)
    let j0 = JointDef {
        name: "hip".to_string(),
        parent: None,
        rest_translation: [0.0, 2.0, 0.0],
        rest_rotation: [0.0, 0.0, 0.0, 1.0],
        rest_scale: [1.0, 1.0, 1.0],
        inverse_bind: Mat4::from_translation(Vec3::new(0.0, -2.0, 0.0)).to_cols_array_2d(),
    };
    let j1 = JointDef {
        name: "knee".to_string(),
        parent: Some(0),
        rest_translation: [0.0, -1.0, 0.0],
        rest_rotation: [0.0, 0.0, 0.0, 1.0],
        rest_scale: [1.0, 1.0, 1.0],
        inverse_bind: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)).to_cols_array_2d(),
    };
    let j2 = JointDef {
        name: "ankle".to_string(),
        parent: Some(1),
        rest_translation: [0.0, -1.0, 0.0],
        rest_rotation: [0.0, 0.0, 0.0, 1.0],
        rest_scale: [1.0, 1.0, 1.0],
        inverse_bind: Mat4::IDENTITY.to_cols_array_2d(),
    };
    SkinnedAsset {
        joints: vec![j0, j1, j2],
        vertices: vec![zulvox_anim::SkinnedVertex {
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color: [1.0; 4],
            joints: [2, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }],
        indices: vec![0, 0, 0],
        clips: BTreeMap::new(),
        base_color: [1.0; 4],
        metallic: 0.0,
        roughness: 0.5,
        emissive_factor: [0.0; 3],
        emissive_strength: 1.0,
        submeshes: Vec::new(),
        textures: Vec::new(),
    }
}

#[test]
fn anim_graph_blend_trees_transitions_and_events_are_deterministic() {
    let spec = RiggedCharacterSpec::preset("hero", 42);
    let asset = load_skinned_glb_bytes(&generate_rigged_character_glb(&spec).unwrap()).unwrap();
    let graph_json = r#"{
        "schemaVersion": 1,
        "id": "loco",
        "defaultState": "locomotion",
        "parameters": {
            "speed": { "type": "float", "default": 0.0 },
            "grounded": { "type": "bool", "default": true }
        },
        "states": {
            "locomotion": {
                "blendTree": {
                    "kind": "1d",
                    "param": "speed",
                    "children": [
                        { "clip": "idle", "threshold": 0.0 },
                        { "clip": "walk", "threshold": 2.0 }
                    ]
                },
                "loop": true,
                "events": [
                    { "name": "footstep", "timeNorm": 0.25, "data": { "foot": "left" } },
                    { "name": "footstep", "timeNorm": 0.75, "data": { "foot": "right" } }
                ]
            },
            "jump": { "clip": "jump", "loop": false },
            "strafe": {
                "blendTree": {
                    "kind": "2d",
                    "paramX": "speed",
                    "paramY": "speed",
                    "children": [
                        { "clip": "idle", "position": [0.0, 0.0] },
                        { "clip": "walk", "position": [2.0, 2.0] }
                    ]
                },
                "loop": true
            }
        },
        "transitions": [
            {
                "from": "locomotion",
                "to": "jump",
                "crossfadeS": 0.1,
                "priority": 5,
                "conditions": [{ "param": "grounded", "op": "eq", "boolValue": false }]
            },
            {
                "from": "jump",
                "to": "locomotion",
                "crossfadeS": 0.15,
                "exitTime": 0.5,
                "conditions": [{ "param": "grounded", "op": "eq", "boolValue": true }]
            }
        ]
    }"#;
    let graph = parse_anim_graph_json(graph_json).unwrap();
    let clip_durs: BTreeMap<String, f32> = asset
        .clips
        .iter()
        .map(|(k, v)| (k.clone(), v.duration_s))
        .collect();

    let mut st = AnimGraphState::from_graph(&graph);
    st.set_float("speed", 1.0);
    assert_eq!(st.params["speed"], AnimParamValue::Float(1.0));

    let mut footsteps = 0usize;
    for _ in 0..120 {
        let evs = step_anim_graph(&graph, &mut st, 1.0 / 60.0, &clip_durs);
        footsteps += evs.iter().filter(|e| e.name == "footstep").count();
    }
    assert!(
        footsteps >= 2,
        "expected >= 2 footstep events across loop wraps, got {footsteps}"
    );

    let blended_pose = evaluate_anim_graph_pose(&asset, &graph, &st);
    assert_eq!(blended_pose.locals.len(), asset.joints.len());

    // Transition to jump when ungrounded.
    st.set_bool("grounded", false);
    step_anim_graph(&graph, &mut st, 1.0 / 60.0, &clip_durs);
    assert_eq!(st.current_state, "jump");
    assert_eq!(st.prev_state.as_deref(), Some("locomotion"));

    // Respect exitTime on return to locomotion.
    st.set_bool("grounded", true);
    step_anim_graph(&graph, &mut st, 1.0 / 60.0, &clip_durs);
    assert_eq!(st.current_state, "jump");
    for _ in 0..60 {
        step_anim_graph(&graph, &mut st, 1.0 / 60.0, &clip_durs);
    }
    assert_eq!(st.current_state, "locomotion");

    // 2D blend tree evaluation stays finite and normalized.
    st.current_state = "strafe".to_string();
    st.set_float("speed", 1.0);
    let p2d = evaluate_anim_graph_pose(&asset, &graph, &st);
    assert!(p2d.locals.iter().all(|l| l.r.is_normalized()));
}

#[test]
fn analytical_two_bone_ik_converges_and_hero_fallback_works() {
    let rig = make_3joint_leg_rig();
    let mut pose = rest_pose(&rig);
    let target = [0.0, 0.75, 0.65];
    let chain = IkChainSpec {
        name: "leg".to_string(),
        root_joint: "hip".to_string(),
        mid_joint: Some("knee".to_string()),
        tip_joint: "ankle".to_string(),
        tip_offset: None,
        pole_vector: Some([0.0, 1.0, 2.0]),
        target: Some(target),
        weight: 1.0,
        enabled: true,
    };
    assert!(solve_two_bone_ik(
        &rig,
        &mut pose,
        Mat4::IDENTITY,
        &chain,
        None
    ));
    let verts = skin_mesh_vertices(&rig, &pose);
    let tip_world = Vec3::from_array(verts[0].0);
    let err = tip_world.distance(Vec3::from_array(target));
    assert!(
        err < 1e-3,
        "expected 2-bone IK tip error < 1e-3, got {err} (tip={tip_world:?}, target={target:?})"
    );
    // Knee should bend toward +Z pole vector.
    let knee_local_z = (pose.locals[0].r * Vec3::NEG_Y).z;
    assert!(knee_local_z > 0.0, "expected knee bent forward toward +Z");

    // 1-bone tipOffset fallback on procedural 7-joint hero rig.
    let hero_bytes =
        generate_rigged_character_glb(&RiggedCharacterSpec::preset("hero", 7)).unwrap();
    let hero = load_skinned_glb_bytes(&hero_bytes).unwrap();
    let mut hpose = rest_pose(&hero);
    let orig_r = hpose.locals[5].r;
    let foot_chain = IkChainSpec {
        name: "foot_l".to_string(),
        root_joint: "leg_l".to_string(),
        mid_joint: None,
        tip_joint: "leg_l".to_string(),
        tip_offset: Some([0.0, -0.80, 0.0]),
        pole_vector: Some([0.0, 0.0, 1.0]),
        target: Some([-0.105, 0.25, 0.35]),
        weight: 0.75,
        enabled: true,
    };
    assert!(solve_two_bone_ik(
        &hero,
        &mut hpose,
        Mat4::IDENTITY,
        &foot_chain,
        None
    ));
    assert!(Quat::angle_between(orig_r, hpose.locals[5].r) > 0.05);
}
