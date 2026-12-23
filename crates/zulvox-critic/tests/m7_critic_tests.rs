use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, MeshComponent, PrefabDocument, ProjectTemplate,
    RuleSeverity, SceneDocument, StringsCatalog, generate_template, list_shader_templates,
    shader_template_source,
};
use zulvox_critic::{validate_prefab, validate_scene, validate_wgsl_source};

fn base_3d() -> SceneDocument {
    generate_template(ProjectTemplate::ThreeDStarter, "M7 Test").scene
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zulvox-m7-critic-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn valid_magenta_shader() -> &'static str {
    r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#
}

#[test]
fn all_builtin_shader_templates_pass_validation() {
    let templates = list_shader_templates();
    assert_eq!(templates.len(), 4);
    for meta in templates {
        let src = shader_template_source(meta.name).expect("template source");
        let rep = validate_wgsl_source(src, Some(meta.name));
        assert!(
            rep.ok,
            "template '{}' failed: {:?}",
            meta.name, rep.findings
        );
        assert_eq!(rep.errors, 0);
        assert_eq!(rep.warnings, 0);
        assert!(rep.has_shade_surface);
        assert!(rep.expression_count > 0);
        assert!(rep.expression_count <= 2048);
    }
}

#[test]
fn comments_with_forbidden_tokens_are_ignored() {
    let src = r#"
// @compute @group(0) @binding(0) var<storage> loop {
/* outer comment @vertex
   /* nested comment atomic<u32> texture_storage_2d */
   var<workgroup> loop
   {
*/
fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    return vec4<f32>(in.base_color.rgb, 1.0);
}
"#;
    let rep = validate_wgsl_source(src, Some("shaders/commented.shader.wgsl"));
    assert!(rep.ok, "unexpected findings: {:?}", rep.findings);
    assert!(rep.has_shade_surface);
}

#[test]
fn shader_syntax_error_and_wrong_signature_report_shader_invalid() {
    let bad_syntax =
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(1.0, +); }";
    let rep_syntax = validate_wgsl_source(bad_syntax, Some("bad.wgsl"));
    assert!(!rep_syntax.ok);
    assert!(rep_syntax.has_code("shader-invalid"));

    let wrong_ret = r#"fn shade_surface(in: SurfaceInput) -> vec3<f32> {
    return in.base_color.rgb;
}
"#;
    let rep_ret = validate_wgsl_source(wrong_ret, None);
    assert!(!rep_ret.ok);
    assert!(rep_ret.has_code("shader-invalid"));
    assert!(!rep_ret.has_shade_surface);

    let wrong_arg = r#"fn shade_surface(in: vec4<f32>) -> vec4<f32> {
    return in;
}
"#;
    let rep_arg = validate_wgsl_source(wrong_arg, None);
    assert!(!rep_arg.ok);
    assert!(rep_arg.has_code("shader-invalid"));
    assert!(!rep_arg.has_shade_surface);

    let missing_fn = "fn helper(x: f32) -> f32 { return x * 2.0; }";
    let rep_missing = validate_wgsl_source(missing_fn, None);
    assert!(!rep_missing.ok);
    assert!(rep_missing.has_code("shader-invalid"));
    assert!(!rep_missing.has_shade_surface);
}

#[test]
fn shader_sandbox_rejects_oversize_forbidden_tokens_recursion_and_expr_budget() {
    let oversized = format!(
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> {{\n// {}\nreturn in.base_color;\n}}\n",
        "a".repeat(33 * 1024)
    );
    let rep_size = validate_wgsl_source(&oversized, None);
    assert!(!rep_size.ok);
    assert!(rep_size.has_code("shader-sandbox-violation"));

    let forbidden_cases = [
        ("@compute", "@compute @workgroup_size(1) fn cs() {}"),
        (
            "@vertex",
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        ),
        (
            "@fragment",
            "@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }",
        ),
        ("@group", "@group(1) var<uniform> x: f32;"),
        ("@binding", "@binding(3) var s: sampler;"),
        ("var<storage", "var<storage, read> buf: array<f32>;"),
        ("var<uniform", "var<uniform> u: vec4<f32>;"),
        ("var<workgroup", "var<workgroup> wg: f32;"),
        (
            "texture_storage_",
            "var t: texture_storage_2d<rgba8unorm, write>;",
        ),
        ("atomic<", "var<private> a: atomic<u32>;"),
        (
            "loop {",
            "fn shade_surface(in: SurfaceInput) -> vec4<f32> { loop { break; } return in.base_color; }",
        ),
        (
            "loop\\n{",
            "fn shade_surface(in: SurfaceInput) -> vec4<f32> { loop\n{\n break; } return in.base_color; }",
        ),
    ];
    for (label, snippet) in forbidden_cases {
        let rep = validate_wgsl_source(snippet, Some(label));
        assert!(
            !rep.ok && rep.has_code("shader-sandbox-violation"),
            "case '{label}' did not trigger shader-sandbox-violation: {:?}",
            rep.findings
        );
    }

    // Direct recursion
    let self_rec = r#"fn boom(x: f32) -> f32 {
    return boom(x * 0.5);
}
fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let v = boom(1.0);
    return vec4<f32>(v, 0.0, 0.0, 1.0);
}
"#;
    let rep_self = validate_wgsl_source(self_rec, Some("self_rec.wgsl"));
    assert!(!rep_self.ok);
    assert!(
        rep_self.has_code("shader-sandbox-violation"),
        "expected sandbox violation for direct recursion: {:?}",
        rep_self.findings
    );

    // Mutual recursion
    let mutual_rec = r#"fn a(x: f32) -> f32 { return b(x); }
fn b(x: f32) -> f32 { return a(x); }
fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let v = a(1.0);
    return vec4<f32>(v, 0.0, 0.0, 1.0);
}
"#;
    let rep_mut = validate_wgsl_source(mutual_rec, Some("mutual_rec.wgsl"));
    assert!(!rep_mut.ok);
    assert!(
        rep_mut.has_code("shader-sandbox-violation"),
        "expected sandbox violation for mutual recursion: {:?}",
        rep_mut.findings
    );

    // Expression budget (> 2048 expressions)
    let mut big =
        String::from("fn shade_surface(in: SurfaceInput) -> vec4<f32> {\n    var acc = 0.0;\n");
    for i in 0..700 {
        big.push_str(&format!("    acc = acc + f32({i}) * 0.001;\n"));
    }
    big.push_str("    return vec4<f32>(acc, 0.0, 1.0, 1.0);\n}\n");
    assert!(
        big.len() < 32 * 1024,
        "test shader should stay under byte cap"
    );
    let rep_big = validate_wgsl_source(&big, Some("big.wgsl"));
    assert!(!rep_big.ok);
    assert!(
        rep_big.has_code("shader-sandbox-violation"),
        "expected expression budget sandbox violation: {:?}",
        rep_big.findings
    );
}

#[test]
fn scene_validates_shader_refs_and_asset_files_on_disk() {
    let dir = temp_dir("scene-shader");
    fs::create_dir_all(dir.join("shaders")).unwrap();
    fs::write(dir.join("shaders/ok.shader.wgsl"), valid_magenta_shader()).unwrap();
    fs::write(
        dir.join("shaders/bad.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { loop { break; } return in.base_color; }",
    )
    .unwrap();

    // Valid declared + referenced shader passes cleanly.
    let mut ok_scene = base_3d();
    ok_scene.assets.insert(
        "sh_ok".to_string(),
        AssetDecl {
            kind: AssetKind::Shader,
            path: "shaders/ok.shader.wgsl".to_string(),
        },
    );
    ok_scene.entities.push(
        EntityDoc::new("box_ok", "Box").with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#ff00ff".to_string()),
            cast_shadow: true,
            receive_shadow: true,
            shader: Some("sh_ok".to_string()),
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        })),
    );
    let rep_ok = validate_scene(&ok_scene, Some(&dir), None);
    assert!(rep_ok.ok, "unexpected findings: {:?}", rep_ok.findings);

    // Declared bad shader (even unreferenced) is validated and flagged.
    let mut bad_asset_scene = base_3d();
    bad_asset_scene.assets.insert(
        "sh_bad".to_string(),
        AssetDecl {
            kind: AssetKind::Shader,
            path: "shaders/bad.shader.wgsl".to_string(),
        },
    );
    let rep_bad_asset = validate_scene(&bad_asset_scene, Some(&dir), None);
    assert!(!rep_bad_asset.ok);
    assert!(rep_bad_asset.has_code("shader-sandbox-violation"));

    // Undeclared mesh.shader -> dangling-asset; wrong AssetKind -> shader-invalid.
    let mut ref_err_scene = base_3d();
    ref_err_scene.assets.insert(
        "not_shader".to_string(),
        AssetDecl {
            kind: AssetKind::Mesh,
            path: "builtin:box".to_string(),
        },
    );
    ref_err_scene.entities.push(
        EntityDoc::new("m_missing", "M1").with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: None,
            cast_shadow: true,
            receive_shadow: true,
            shader: Some("no_such_shader".to_string()),
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        })),
    );
    ref_err_scene.entities.push(
        EntityDoc::new("m_wrong", "M2").with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: None,
            cast_shadow: true,
            receive_shadow: true,
            shader: Some("not_shader".to_string()),
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
            normal_scale: None,
            emissive: None,
            emissive_strength: None,
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        })),
    );
    let rep_ref = validate_scene(&ref_err_scene, Some(&dir), None);
    assert!(rep_ref.has_code("dangling-asset"));
    assert!(rep_ref.has_code("shader-invalid"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prefab_validation_checks_duplicates_dangling_parents_missing_and_cycles() {
    let mut p_ok = PrefabDocument {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        id: "lamp".to_string(),
        name: "Lamp".to_string(),
        description: None,
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("base", "Base"),
            EntityDoc::new("bulb", "Bulb"),
        ],
    };
    p_ok.entities[1].parent = Some("base".to_string());
    assert!(validate_prefab(&p_ok).ok);

    let mut p_bad = p_ok;
    let mut dup = EntityDoc::new("base", "Dup");
    dup.parent = Some("ghost".to_string());
    p_bad.entities.push(dup);
    let mut a = EntityDoc::new("a", "A");
    a.parent = Some("b".to_string());
    let mut b = EntityDoc::new("b", "B");
    b.parent = Some("a".to_string());
    p_bad.entities.push(a);
    p_bad.entities.push(b);
    let rep_bad = validate_prefab(&p_bad);
    assert!(!rep_bad.ok);
    assert!(rep_bad.has_code("duplicate-entity-id"));
    assert!(rep_bad.has_code("dangling-parent"));
    assert!(rep_bad.has_code("prefab-cycle"));

    // Disk-based prefab-missing & cross-file prefab-cycle.
    let dir = temp_dir("prefab-disk");
    fs::create_dir_all(dir.join("prefabs")).unwrap();
    let mut pa = PrefabDocument {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        id: "a".to_string(),
        name: "A".to_string(),
        description: None,
        assets: BTreeMap::new(),
        entities: vec![EntityDoc::new("root_a", "RootA")],
    };
    pa.entities[0].prefab = Some("prefabs/b.prefab.json".to_string());
    let mut pb = PrefabDocument {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        id: "b".to_string(),
        name: "B".to_string(),
        description: None,
        assets: BTreeMap::new(),
        entities: vec![EntityDoc::new("root_b", "RootB")],
    };
    pb.entities[0].prefab = Some("prefabs/a.prefab.json".to_string());
    fs::write(
        dir.join("prefabs/a.prefab.json"),
        serde_json::to_string_pretty(&pa).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("prefabs/b.prefab.json"),
        serde_json::to_string_pretty(&pb).unwrap(),
    )
    .unwrap();

    let mut scene = base_3d();
    let mut missing_ent = EntityDoc::new("p_missing", "Missing");
    missing_ent.prefab = Some("prefabs/nope.prefab.json".to_string());
    let mut cycle_ent = EntityDoc::new("p_cycle", "Cycle");
    cycle_ent.prefab = Some("prefabs/a.prefab.json".to_string());
    scene.entities.push(missing_ent);
    scene.entities.push(cycle_ent);

    let rep_scene = validate_scene(&scene, Some(&dir), None);
    assert!(rep_scene.has_code("prefab-missing"));
    assert!(rep_scene.has_code("prefab-cycle"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn strings_missing_locale_key_emits_warning() {
    let dir = temp_dir("strings");
    fs::create_dir_all(dir.join("strings")).unwrap();

    let mut scene = base_3d();
    scene
        .meta
        .strings
        .insert("hud.greeting".to_string(), "Hello".to_string());

    let mut en_entries = BTreeMap::new();
    en_entries.insert("hud.greeting".to_string(), "Hello".to_string());
    en_entries.insert("menu.play".to_string(), "Play".to_string());
    for (k, v) in &scene.meta.strings {
        en_entries.insert(k.clone(), v.clone());
    }
    let en = StringsCatalog {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        locale: "en".to_string(),
        entries: en_entries,
    };

    let mut es_entries = BTreeMap::new();
    es_entries.insert("hud.greeting".to_string(), "Hola".to_string());
    let es = StringsCatalog {
        schema_version: zulvox_contract::SCHEMA_VERSION,
        locale: "es".to_string(),
        entries: es_entries,
    };

    fs::write(
        dir.join("strings/en.strings.json"),
        serde_json::to_string_pretty(&en).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("strings/es.strings.json"),
        serde_json::to_string_pretty(&es).unwrap(),
    )
    .unwrap();

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(
        rep.ok,
        "warning must not fail validation: {:?}",
        rep.findings
    );
    let warn = rep
        .findings
        .iter()
        .find(|f| f.code == "strings-missing-locale-key" && f.message.contains("menu.play"))
        .unwrap_or_else(|| {
            panic!(
                "expected strings-missing-locale-key warning for menu.play, got: {:?}",
                rep.findings
            )
        });
    assert_eq!(warn.severity, RuleSeverity::Warning);

    let _ = fs::remove_dir_all(&dir);
}
