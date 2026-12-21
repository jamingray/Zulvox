use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum RuleSeverity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RuleMeta {
    pub code: &'static str,
    pub severity: RuleSeverity,
    pub summary: &'static str,
    pub remediation: &'static str,
    pub since: &'static str,
}

static RULES: &[RuleMeta] = &[
    RuleMeta {
        code: "schema-shape",
        severity: RuleSeverity::Error,
        summary: "Document does not match the canonical Zulvox JSON schema (unknown field, unknown component, or wrong type).",
        remediation: "Check `explain.component` or `zulvox://docs/for-ai` and remove unknown fields or fix value types.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "empty-entity-id",
        severity: RuleSeverity::Error,
        summary: "An entity has an empty or whitespace-only `id`.",
        remediation: "Assign a unique, non-empty stable string ID such as \"player\" or \"crate_01\".",
        since: "0.0.1",
    },
    RuleMeta {
        code: "duplicate-entity-id",
        severity: RuleSeverity::Error,
        summary: "Two or more entities share the same `id`.",
        remediation: "Rename duplicate entity IDs so every entity in the scene has a unique stable `id`.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "dangling-parent",
        severity: RuleSeverity::Error,
        summary: "An entity's `parent` references an entity ID that does not exist in the scene.",
        remediation: "Set `parent` to an existing entity ID or `null` to make it a root entity.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "parent-cycle",
        severity: RuleSeverity::Error,
        summary: "An entity's parent hierarchy loops back onto itself.",
        remediation: "Break the cycle by reparenting one entity in the loop to `null` or a non-descendant.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "dangling-asset",
        severity: RuleSeverity::Error,
        summary: "A component references an asset key that is not declared in `scene.assets` (and is not a valid `builtin:` asset).",
        remediation: "Add the missing asset entry to `scene.assets` or reference a valid `builtin:<name>` asset.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "dangling-target",
        severity: RuleSeverity::Error,
        summary: "A `camera.target` references an entity ID that does not exist in the scene.",
        remediation: "Point `camera.target` to an existing entity ID or omit it.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "asset-path-not-relative",
        severity: RuleSeverity::Error,
        summary: "An `assets[*].path` is absolute, specifies a drive letter, or escapes the project root with `..`.",
        remediation: "Use a clean project-relative POSIX path (e.g. `assets/crate.glb`) or a `builtin:<name>` asset.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "asset-builtin-unknown",
        severity: RuleSeverity::Error,
        summary: "An asset path starts with `builtin:` but does not match a built-in primitive.",
        remediation: "Use one of: builtin:box, builtin:sphere, builtin:capsule, builtin:cylinder, builtin:plane, builtin:quad, builtin:pixel.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "asset-file-missing",
        severity: RuleSeverity::Error,
        summary: "A project-relative asset file declared in `scene.assets` does not exist on disk.",
        remediation: "Create or import the file at the declared relative path, or update the asset declaration.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "transform-not-finite",
        severity: RuleSeverity::Error,
        summary: "An entity transform contains NaN or infinite values.",
        remediation: "Replace non-finite numbers in position, rotation, or scale with finite floats.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "scale-zero",
        severity: RuleSeverity::Error,
        summary: "An entity has a zero axis in `transform.scale`.",
        remediation: "Use non-zero scale values on all axes (default `[1, 1, 1]`).",
        since: "0.0.1",
    },
    RuleMeta {
        code: "rotation-not-unit",
        severity: RuleSeverity::Error,
        summary: "An entity's `transform.rotation` quaternion is not unit length (|q| deviates from 1.0 by more than 0.001).",
        remediation: "Normalize the quaternion `[x, y, z, w]` so `x² + y² + z² + w² = 1` (identity is `[0, 0, 0, 1]`).",
        since: "0.0.1",
    },
    RuleMeta {
        code: "primary-camera",
        severity: RuleSeverity::Error,
        summary: "The scene must have exactly one `camera` component with `primary: true`.",
        remediation: "Ensure exactly one entity carries a `camera` component marked `\"primary\": true`.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "camera-projection-invalid",
        severity: RuleSeverity::Error,
        summary: "A camera specifies an invalid `fov`, `orthoSize`, `near`, `far`, or `pixelsPerUnit` value.",
        remediation: "Use `0 < fov < 180`, `orthoSize > 0`, `pixelsPerUnit > 0`, `near > 0`, and `far > near`.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "player-spawn",
        severity: RuleSeverity::Error,
        summary: "The scene has no entity carrying a `spawn` component with `for: \"player\"`.",
        remediation: "Add a `spawn` component `{ \"for\": \"player\" }` to the player entity or a spawn marker.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "missing-collider",
        severity: RuleSeverity::Error,
        summary: "A dynamic `rigidbody` or `trigger` entity has no `collider` component.",
        remediation: "Attach a `collider` component matching the entity's shape and scene dimension (`3d` or `2d`).",
        since: "0.0.1",
    },
    RuleMeta {
        code: "trigger-needs-trigger-collider",
        severity: RuleSeverity::Error,
        summary: "An entity with a `trigger` component has a collider with `isTrigger: false`.",
        remediation: "Set `\"isTrigger\": true` on the entity's `collider` component.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "collider-shape-invalid",
        severity: RuleSeverity::Error,
        summary: "A `collider` component has missing or non-positive dimensions (size, radius, or height), or invalid friction/restitution.",
        remediation: "Provide positive finite `size` (box/rect2d), `radius` (sphere/circle2d/capsule/cylinder), and `height` (capsule/cylinder).",
        since: "0.0.1",
    },
    RuleMeta {
        code: "collider-dimension-mismatch",
        severity: RuleSeverity::Error,
        summary: "A collider shape does not match `meta.space` (e.g. `rect2d` in a `3d` scene or `box` in a `2d` scene).",
        remediation: "Use `box|sphere|capsule|cylinder|trimesh|heightfield` in `3d` scenes and `rect2d|circle2d|capsule2d` in `2d` scenes.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "controller-invalid",
        severity: RuleSeverity::Error,
        summary: "A `controller` has invalid parameters (negative speed/jump/gravity) or mismatches `meta.space`.",
        remediation: "Use `character3d` in `3d` scenes and `character2d|topdown2d` in `2d` scenes, with non-negative speeds.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "out-of-bounds",
        severity: RuleSeverity::Error,
        summary: "An entity's position lies outside `meta.bounds`.",
        remediation: "Move the entity inside `meta.bounds` or expand `meta.bounds` to enclose the playable area.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "goal-order",
        severity: RuleSeverity::Error,
        summary: "Goals specifying `order` do not form a strict consecutive sequence `1..=n`.",
        remediation: "Number ordered goals sequentially starting at 1 with no gaps or duplicates.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "tick-rate-invalid",
        severity: RuleSeverity::Error,
        summary: "The effective simulation `tickRate` is outside the supported range `1..=240` Hz.",
        remediation: "Set `tickRate` between `1` and `240` Hz (default `60`). Rendering FPS remains unlocked regardless.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "input-conflict",
        severity: RuleSeverity::Error,
        summary: "Two actions in the same input context bind the same keyboard key.",
        remediation: "Assign distinct key bindings to each action within the same context.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "missing-string",
        severity: RuleSeverity::Error,
        summary: "A `goal.labelKey` or `hud.textKey` references a key missing from `meta.strings`.",
        remediation: "Add the missing key and localized display text to `scene.meta.strings`.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "script-module-missing",
        severity: RuleSeverity::Error,
        summary: "A `script.module` references a module file that does not exist inside the project.",
        remediation: "Create the TypeScript/JavaScript behaviour file under the project folder or fix `script.module`.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "unlit",
        severity: RuleSeverity::Warning,
        summary: "A `3d` scene contains mesh entities but no `light` component.",
        remediation: "Add at least one directional, point, or spot `light` component so meshes are illuminated.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "tick-rate-low",
        severity: RuleSeverity::Warning,
        summary: "Simulation `tickRate` is below 15 Hz, which can degrade physics stability and collision accuracy.",
        remediation: "Increase `tickRate` to 30–120 Hz (60 Hz default) unless a slow turn-based simulation is intended.",
        since: "0.0.1",
    },
    RuleMeta {
        code: "ui-duplicate-id",
        severity: RuleSeverity::Error,
        summary: "Two or more UI nodes in `scene.ui` share the same `id`.",
        remediation: "Assign a unique stable string `id` to every node in the UI tree.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-missing-text-key",
        severity: RuleSeverity::Error,
        summary: "A UI node's `textKey` references a key missing from `meta.strings`.",
        remediation: "Add the missing localization key and display text to `scene.meta.strings`.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-offscreen",
        severity: RuleSeverity::Error,
        summary: "A visible UI node lays out partially or fully outside the viewport bounds.",
        remediation: "Adjust position, size, margins, or parent flex layout so the node stays inside the viewport.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-overlap",
        severity: RuleSeverity::Error,
        summary: "Two sibling visible UI leaf nodes overlap unintentionally.",
        remediation: "Use flex layout (`gap`, `direction`) or adjust absolute offsets so interactive and text nodes do not collide.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-tiny-hit-target",
        severity: RuleSeverity::Warning,
        summary: "An interactive UI node (e.g. `button`) is smaller than the minimum recommended hit target size.",
        remediation: "Increase `width`/`height` or `minWidth`/`minHeight` (and padding) so buttons are easy to click or tap.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-text-overflow",
        severity: RuleSeverity::Warning,
        summary: "A UI node's text content exceeds its laid-out bounding box.",
        remediation: "Widen the container, reduce `fontSize`, or shorten the localized text string.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-low-contrast",
        severity: RuleSeverity::Warning,
        summary: "A UI node's foreground `color` has insufficient contrast against its effective `background`.",
        remediation: "Adjust `color` or `background` hex values to meet WCAG contrast readability guidelines.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "ui-zero-size",
        severity: RuleSeverity::Warning,
        summary: "A visible UI node resolved to zero width or zero height during layout.",
        remediation: "Provide explicit `width`/`height`, `flexGrow`, content, or non-zero parent bounds.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "playtest-no-player",
        severity: RuleSeverity::Error,
        summary: "Automated playtesting could not locate a controllable player entity in the scene.",
        remediation: "Add an entity with a `controller` component and a `spawn` component marked `\"for\": \"player\"`.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "playtest-goal-unreachable",
        severity: RuleSeverity::Error,
        summary: "Automated playtesting could not reach one or more scene goals within the time/tick budget.",
        remediation: "Verify collider geometry, jump/step heights, movement speed, and goal trigger placement.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "playtest-softlock-stuck",
        severity: RuleSeverity::Error,
        summary: "The simulated player stopped making positional progress and became soft-locked or wedged.",
        remediation: "Clear tight collider seams, increase doorway/step clearances, or adjust controller slope limits.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "playtest-fell-out",
        severity: RuleSeverity::Error,
        summary: "The simulated player fell below `meta.bounds.min[1]` during playtesting.",
        remediation: "Extend floor geometry, add guard rails/kill-plane respawns, or expand playable bounds appropriately.",
        since: "0.4.0",
    },
    RuleMeta {
        code: "playtest-script-error",
        severity: RuleSeverity::Error,
        summary: "One or more QuickJS gameplay script runtime errors occurred during automated playtesting.",
        remediation: "Inspect the reported script error stack/module, fix the exception or budget overrun, and re-run playtesting.",
        since: "0.4.0",
    },
];

pub fn all_rules() -> &'static [RuleMeta] {
    RULES
}

pub fn find_rule(code: &str) -> Option<&'static RuleMeta> {
    RULES.iter().find(|r| r.code == code)
}
