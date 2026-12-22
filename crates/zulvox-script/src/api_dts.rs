use std::fs;
use std::path::{Path, PathBuf};

/// Canonical TypeScript declaration file for Zulvox gameplay scripts (`@zulvox/api`).
///
/// Scripts are checked strictly against ES2020 stdlib ONLY (zero DOM / Node globals).
pub const ZULVOX_API_DTS: &str = r#"// Auto-generated Zulvox @zulvox/api declarations.
// Do not edit manually; synced by `zulvox build` and `zulvox-mcp`.

declare module "@zulvox/api" {
  export type Vec2 = [number, number];
  export type Vec3 = [number, number, number];
  export type Quat = [number, number, number, number];

  export interface EntityHandle {
    readonly id: string;
    readonly name: string;
    readonly tags: readonly string[];
    readonly alive: boolean;
    position: Vec3;
    rotation: Quat;
    scale: Vec3;
    visible: boolean;
    readonly linearVelocity: Vec3;
    readonly grounded: boolean;
    readonly parent: string | null;
    hasTag(tag: string): boolean;
    hasComponent(type: string): boolean;
    component<T = Record<string, unknown>>(type: string): T | null;
    distanceTo(target: EntityHandle | Vec3 | string): number;
    translate(delta: Vec3): void;
    teleport(position: Vec3, rotation?: Quat): boolean;
    setVelocity(velocity: Vec3): boolean;
    applyImpulse(impulse: Vec3): boolean;
    setColliderEnabled(enabled: boolean): boolean;
    setSensor(sensor: boolean): boolean;
    despawn(): boolean;
  }

  export interface QueryFilter {
    tag?: string;
    component?: string;
    near?: Vec3 | EntityHandle | string;
    radius?: number;
    sort?: "id" | "distance";
    limit?: number;
  }

  export interface RaycastHit {
    readonly entityId: string;
    readonly distance: number;
    readonly point: Vec3;
    readonly normal: Vec3;
    readonly isSensor: boolean;
  }

  export interface RaycastOptions {
    exclude?: string | EntityHandle;
  }

  export interface SpawnOptions {
    id?: string;
    name: string;
    parent?: string | null;
    tags?: string[];
    position?: Vec3;
    rotation?: Quat;
    scale?: Vec3;
    components?: Record<string, unknown>;
  }

  export interface WorldQuery {
    readonly space: "3d" | "2d";
    readonly count: number;
    find(id: string): EntityHandle | null;
    query(filter?: QueryFilter): EntityHandle[];
    /** Bulk read world positions into a single Float32Array (3 floats per entity). */
    positions(entities: readonly (string | EntityHandle)[]): Float32Array;
    /** Bulk nearest-neighbour search returning Int32Array indices (-1 if none within radius). */
    nearestMany(
      from: Float32Array | readonly number[],
      to: Float32Array | readonly number[],
      radius: number
    ): Int32Array;
    /** Bulk raycast returning Float32Array hit distances (-1.0 on miss). */
    raycastMany(
      from: Float32Array | readonly number[],
      dir: Float32Array | readonly number[],
      maxDist?: number,
      opts?: RaycastOptions
    ): Float32Array;
    raycast(from: Vec3, dir: Vec3, maxDist?: number, opts?: RaycastOptions): RaycastHit | null;
    overlaps(entity: string | EntityHandle): EntityHandle[];
    setColliderEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    setSensor(entity: string | EntityHandle, sensor: boolean): boolean;
    reachGoal(goalId: string, target?: string | EntityHandle): boolean;
    readonly goalsReached: readonly string[];
    spawn(options: SpawnOptions): EntityHandle;
    despawn(entity: string | EntityHandle): boolean;
  }

  export interface InputView {
    readonly context: string;
    axis(name: string, playerIndex?: number): Vec2;
    pressed(name: string, playerIndex?: number): boolean;
    held(name: string, playerIndex?: number): boolean;
    released(name: string, playerIndex?: number): boolean;
    player(index: number): InputView;
  }

  export interface SimEventData {
    readonly seq: number;
    readonly tick: number;
    readonly name: string;
    readonly source: string | null;
    readonly target: string | null;
    readonly targeted: boolean;
    readonly data: Record<string, unknown>;
  }

  export interface EventBus {
    emit(name: string, data?: Record<string, unknown>): void;
    emitTo(target: string | EntityHandle, name: string, data?: Record<string, unknown>): void;
  }

  export interface TimeInfo {
    readonly tick: number;
    readonly tickRate: number;
    readonly dt: number;
    readonly simTime: number;
    readonly timeScale: number;
  }

  export type GraphicsQualityPreset = "low" | "medium" | "high" | "ultra" | "custom";
  export type UpscalerMode = "off" | "tsr" | "dlss";
  export type UpscalerQuality = "performance" | "balanced" | "quality" | "ultra_quality" | "native";
  export type RayTracingMode = "off" | "shadows" | "reflections" | "rtx_lighting" | "path_tracing";
  export type ShadowQuality = "off" | "low" | "medium" | "high" | "ultra";
  export type LowLatencyMode = "off" | "on" | "boost";
  export type PresentMode = "vsync" | "mailbox" | "immediate";

  export interface GraphicsSettingsData {
    qualityPreset: GraphicsQualityPreset;
    upscaler: UpscalerMode;
    upscalerQuality: UpscalerQuality;
    renderScale: number;
    rayTracing: RayTracingMode;
    shadowQuality: ShadowQuality;
    ssao: boolean;
    ssr: boolean;
    bloom: boolean;
    volumetricClouds: boolean;
    ocean: boolean;
    dof: boolean;
    motionBlur: boolean;
    lowLatency: LowLatencyMode;
    frameGen: boolean;
    presentMode: PresentMode;
  }

  export interface GraphicsCapabilitiesData {
    readonly adapter: string;
    readonly backend: string;
    readonly vendorId: number;
    readonly vendorName: string;
    readonly isNvidia: boolean;
    readonly dxrInlineRt: boolean;
    readonly streamlineInterposer: boolean;
    readonly streamlineBridgeCompiled: boolean;
    readonly dlssSrAvailable: boolean;
    readonly dlssRrAvailable: boolean;
    readonly dlssFgAvailable: boolean;
    readonly reflexSdkAvailable: boolean;
    readonly activeUpscaler: string;
    readonly activeRayTracing: string;
    readonly activeLowLatency: string;
    readonly activeFrameGen: string;
    readonly notes: readonly string[];
  }

  export interface GraphicsView {
    getSettings(): GraphicsSettingsData;
    getCapabilities(): GraphicsCapabilitiesData | null;
    setPreset(preset: "low" | "medium" | "high" | "ultra"): boolean;
    apply(patch: Partial<GraphicsSettingsData>): boolean;
    save(): void;
    reset(): void;
    openBuiltinOverlay(): void;
    closeBuiltinOverlay(): void;
  }

  export interface RngHandle {
    next(): number;
  }

  export interface ScriptContext<
    S extends Record<string, unknown> = Record<string, unknown>,
    P extends Record<string, unknown> = Record<string, unknown>
  > {
    readonly entity: EntityHandle;
    readonly world: WorldQuery;
    readonly input: InputView;
    readonly events: EventBus;
    readonly graphics: GraphicsView;
    readonly time: TimeInfo;
    readonly rng: RngHandle;
    state: S;
    readonly props: P;
    log(message: string, data?: unknown): void;
  }

  export interface UpdateBatch<S extends Record<string, unknown> = Record<string, unknown>> {
    readonly count: number;
    readonly entities: readonly EntityHandle[];
    readonly states: S[];
  }

  export interface BehaviourModule<
    S extends Record<string, unknown> = Record<string, unknown>,
    P extends Record<string, unknown> = Record<string, unknown>
  > {
    init?(ctx: ScriptContext<S, P>): void;
    update?(ctx: ScriptContext<S, P>, dt: number): void;
    updateAll?(ctx: ScriptContext<S, P>, dt: number, batch: UpdateBatch<S>): void;
    onTrigger?(ctx: ScriptContext<S, P>, other: EntityHandle, phase: "enter" | "exit"): void;
    onCollision?(ctx: ScriptContext<S, P>, other: EntityHandle, phase: "start" | "end"): void;
    onEvent?(ctx: ScriptContext<S, P>, event: SimEventData): void;
  }
}

interface Performance {
  now(): number;
}
declare const performance: Performance;

interface Console {
  log(...args: unknown[]): void;
  info(...args: unknown[]): void;
  warn(...args: unknown[]): void;
  error(...args: unknown[]): void;
}
declare const console: Console;
"#;

pub fn render_api_dts() -> &'static str {
    ZULVOX_API_DTS
}

/// Writes `<project_root>/.zulvox/types/zulvox-api.d.ts` so editors and `tsc` resolve `@zulvox/api`.
pub fn sync_project_ts_declarations(project_root: &Path) -> std::io::Result<PathBuf> {
    let dir = project_root.join(".zulvox").join("types");
    fs::create_dir_all(&dir)?;
    let path = dir.join("zulvox-api.d.ts");
    fs::write(&path, ZULVOX_API_DTS)?;
    Ok(path)
}
