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

  export interface PlayAnimOptions {
    loop?: boolean;
    speed?: number;
    blendS?: number;
    restart?: boolean;
  }

  export interface SaveSlotInfo {
    readonly schemaVersion: number;
    readonly slot: string;
    readonly scene: string;
    readonly tick: number;
    readonly seed: number;
    readonly timestampUnixS: number;
    readonly goalsReached: readonly string[];
    readonly playerPosition?: Vec3;
    readonly data: Record<string, unknown>;
    readonly stateDigest?: string;
    readonly checksum: string;
  }

  export interface SaveReadResult {
    readonly document: SaveSlotInfo;
    readonly checksumValid: boolean;
  }

  export interface SaveView {
    list(): SaveSlotInfo[];
    read(slot: string): SaveReadResult | null;
    write(slot: string, data: Record<string, unknown>): SaveSlotInfo | null;
    delete(slot: string): boolean;
  }

  export interface EntityHandle {
    readonly id: string;
    readonly name: string;
    readonly tags: readonly string[];
    readonly alive: boolean;
    position: Vec3;
    rotation: Quat;
    scale: Vec3;
    readonly worldPosition: Vec3;
    readonly worldRotation: Quat;
    readonly worldScale: Vec3;
    readonly animClip: string | null;
    readonly animState: string | null;
    readonly animTime: number;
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
    playAnim(clip: string, opts?: PlayAnimOptions): boolean;
    stopAnim(): boolean;
    setAutoLocomotion(enabled: boolean): boolean;
    setAnimParam(name: string, value: number | boolean): boolean;
    getAnimParam(name: string): number | boolean | null;
    setIkTarget(chain: string, target: Vec3, weight?: number): boolean;
    clearIkTarget(chain: string): boolean;
    setIkWeight(chain: string, weight: number): boolean;
    triggerHitReaction(impulse: Vec3, durationS?: number): boolean;
    sequencePlay(): boolean;
    sequencePause(): boolean;
    sequenceStop(): boolean;
    sequenceSeek(timeS: number): boolean;
    sequenceTime(): number | null;
    sequenceIsPlaying(): boolean | null;
    setColliderEnabled(enabled: boolean): boolean;
    setSensor(sensor: boolean): boolean;
    setCollisionGroups(layer: number, mask: number): boolean;
    setJointEnabled(enabled: boolean): boolean;
    setJointMotor(targetVelocity: number, maxForce?: number, damping?: number): boolean;
    setJointMotorPosition(
      targetPosition: number,
      stiffness?: number,
      damping?: number,
      maxForce?: number
    ): boolean;
    setMaterial(materialKey: string | null): boolean;
    setTrailEmitting(emitting: boolean): boolean;
    clearTrail(): boolean;
    playSpriteAnim(clip: string, opts?: { loop?: boolean; restart?: boolean }): boolean;
    stopSpriteAnim(): boolean;
    readonly spriteAnimClip: string | null;
    readonly spriteAnimFrame: number | null;
    setSpriteAsset(textureKey: string, sheetKey?: string): boolean;
    setSpriteFlip(flipX: boolean, flipY?: boolean): boolean;
    setSpriteColor(hex: string, opacity?: number): boolean;
    setSpritePalette(paletteAssetKey: string | null): boolean;
    setSpriteVisible(visible: boolean): boolean;
    readonly spriteVisible: boolean;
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
    mask?: number;
  }

  export interface OverlapOptions {
    mask?: number;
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
    overlaps(entity: string | EntityHandle, opts?: OverlapOptions): EntityHandle[];
    setColliderEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    setSensor(entity: string | EntityHandle, sensor: boolean): boolean;
    setCollisionGroups(entity: string | EntityHandle, layer: number, mask: number): boolean;
    setJointEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    setJointMotor(
      entity: string | EntityHandle,
      targetVelocity: number,
      maxForce?: number,
      damping?: number
    ): boolean;
    setJointMotorPosition(
      entity: string | EntityHandle,
      targetPosition: number,
      stiffness?: number,
      damping?: number,
      maxForce?: number
    ): boolean;
    setNavObstacleEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    setNavLinkEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    sampleSpline(entity: string | EntityHandle, t: number): { position: Vec3; tangent: Vec3; length: number } | null;
    reachGoal(goalId: string, target?: string | EntityHandle): boolean;
    readonly goalsReached: readonly string[];
    readonly activeScene: string | null;
    readonly loadedSubScenes: Record<string, string>;
    loadScene(path: string, fadeS?: number): boolean;
    loadSubScene(path: string, prefix: string): number;
    unloadSubScene(prefix: string): number;
    spawn(options: SpawnOptions): EntityHandle;
    despawn(entity: string | EntityHandle): boolean;
  }

  export interface InputView {
    readonly context: string;
    axis(name: string, playerIndex?: number): Vec2;
    pressed(name: string, playerIndex?: number): boolean;
    held(name: string, playerIndex?: number): boolean;
    released(name: string, playerIndex?: number): boolean;
    isTriggered(action: string, playerIndex?: number): boolean;
    justTriggered(action: string, playerIndex?: number): boolean;
    rumble(lowFreq: number, highFreq: number, durationMs: number, playerIndex?: number): void;
    rebind(action: string, keys: string[]): boolean;
    getBindings(): Record<string, string[]>;
    resetBindings(): void;
    pushContext(context: string): void;
    popContext(): string | null;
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
    readonly simulationPaused: boolean;
    setSimulationPaused(paused: boolean): void;
  }

  export type GraphicsQualityPreset = "low" | "medium" | "high" | "ultra" | "custom";
  export type UpscalerMode = "off" | "tsr" | "dlss";
  export type UpscalerQuality = "performance" | "balanced" | "quality" | "ultra_quality" | "native";
  export type RayTracingMode = "off" | "shadows" | "reflections" | "rtx_lighting" | "path_tracing";
  export type ShadowQuality = "off" | "low" | "medium" | "high" | "ultra";
  export type LowLatencyMode = "off" | "on" | "boost";
  export type PresentMode = "vsync" | "mailbox" | "immediate";
  export type WindowMode = "windowed" | "windowed_fullscreen" | "fullscreen";

  export interface GraphicsSettingsData {
    qualityPreset: GraphicsQualityPreset;
    upscaler: UpscalerMode;
    upscalerQuality: UpscalerQuality;
    renderScale: number;
    antiAliasing?: "off" | "fxaa" | "taa";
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
    renderWidth?: number | null;
    renderHeight?: number | null;
  }

  export interface DisplaySettingsData {
    windowMode: WindowMode;
    width: number;
    height: number;
    renderWidth: number | null;
    renderHeight: number | null;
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
    getDisplaySettings(): DisplaySettingsData;
    setPreset(preset: "low" | "medium" | "high" | "ultra"): boolean;
    apply(patch: Partial<GraphicsSettingsData>): boolean;
    setWindowMode(mode: WindowMode): boolean;
    setResolution(width: number, height: number): boolean;
    setRenderResolution(width: number | null, height: number | null): boolean;
    save(): void;
    reset(): void;
    openBuiltinOverlay(): void;
    closeBuiltinOverlay(): void;
  }

  export type AudioBusName = "master" | "music" | "sfx" | "ambient" | "ui";
  export type ReverbPresetName = "off" | "room" | "hall" | "cavern" | "sanctum" | "cathedral";

  export interface AudioFilterOptions {
    lowPassHz?: number | null;
    highPassHz?: number | null;
  }

  export interface AudioDuckingOptions {
    duckGain?: number;
    attackMs?: number;
    releaseMs?: number;
    threshold?: number;
  }

  export interface PlayMusicOptions {
    bus?: AudioBusName;
    volume?: number;
    loop?: boolean;
    loopStartS?: number;
    loopEndS?: number;
    persistent?: boolean;
  }

  export interface AudioView {
    setMusicState(state: string): boolean;
    setBusFilter(bus: AudioBusName, opts: AudioFilterOptions): boolean;
    setBusReverb(bus: AudioBusName, preset: ReverbPresetName, wet?: number): boolean;
    setBusDucking(sourceBus: AudioBusName, targetBus: AudioBusName, opts?: AudioDuckingOptions): boolean;
    playMusic(asset: string, opts?: PlayMusicOptions): boolean;
    stopBus(bus: AudioBusName): boolean;
    restartStem(stemName: string): boolean;
  }

  export interface UiStyle {
    display?: "flex" | "none";
    direction?: "row" | "column";
    alignItems?: "start" | "center" | "end" | "stretch";
    justifyContent?: "start" | "center" | "end" | "space-between" | "space-around" | "space-evenly" | "stretch";
    position?: "relative" | "absolute";
    top?: number;
    right?: number;
    bottom?: number;
    left?: number;
    width?: number;
    height?: number;
    minWidth?: number;
    minHeight?: number;
    widthPct?: number;
    heightPct?: number;
    flexGrow?: number;
    padding?: [number, number, number, number];
    gap?: number;
    background?: string;
    borderColor?: string;
    color?: string;
    borderWidth?: number;
    borderRadius?: number;
    fontSize?: number;
    opacity?: number;
    overflowY?: "visible" | "scroll" | "auto";
    offsetX?: number;
    offsetY?: number;
    slice?: [number, number, number, number];
    fontAsset?: string;
    fontAntiAlias?: boolean;
    imageRendering?: "auto" | "pixelated";
    sliceInsetsContent?: boolean;
  }

  export interface UiView {
    exists(nodeId: string): boolean;
    setVisible(nodeId: string, visible: boolean): boolean;
    setText(nodeId: string, text: string): boolean;
    setImage(nodeId: string, imageAsset: string | null): boolean;
    setValue(nodeId: string, value: number): boolean;
    setStyle(nodeId: string, patch: Partial<UiStyle>): boolean;
    focus(nodeId: string | null): boolean;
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
    readonly save: SaveView;
    readonly time: TimeInfo;
    readonly rng: RngHandle;
    state: S;
    readonly props: P;
    readonly anim: AnimView;
    readonly sequence: SequenceView;
    readonly audio: AudioView;
    readonly ai: AiView;
    readonly dialogue: DialogueView;
    readonly camera: CameraView;
    readonly spriteAnim: SpriteAnimView;
    readonly combat: CombatView;
    readonly inventory: InventoryView;
    readonly vehicle: VehicleView;
    readonly ui: UiView;
    log(message: string, data?: unknown): void;
  }

  export interface StatusEffectSpec {
    id: string;
    stat: string;
    op: "add" | "multiply" | "dot" | "regen";
    value: number;
    durationS: number;
    tickIntervalS?: number | null;
  }

  export interface CombatView {
    getStats(entity: string | EntityHandle): Record<string, unknown> | null;
    getStat(entity: string | EntityHandle, key: string): number | null;
    applyDamage(
      entity: string | EntityHandle,
      amount: number,
      opts?: { knockback?: Vec3; hitId?: string; statusEffect?: StatusEffectSpec }
    ): boolean;
    heal(entity: string | EntityHandle, amount: number): boolean;
    applyEffect(entity: string | EntityHandle, effect: StatusEffectSpec): boolean;
    setHitboxActive(entity: string | EntityHandle, active: boolean): boolean;
    damageDestructible(entity: string | EntityHandle, amount: number): boolean;
    setForceVolumeEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
  }

  export interface InventoryStack {
    item: string;
    count: number;
  }

  export interface InventoryView {
    add(entity: string | EntityHandle, itemId: string, count?: number): number;
    remove(entity: string | EntityHandle, itemId: string, count?: number): number;
    count(entity: string | EntityHandle, itemId: string): number;
    equip(entity: string | EntityHandle, slot: string, itemId: string): boolean;
    unequip(entity: string | EntityHandle, slot: string): boolean;
    rollLoot(entity: string | EntityHandle, tableId: string, seedOffset?: number): InventoryStack[];
    list(entity: string | EntityHandle): InventoryStack[];
  }

  export interface VehicleStateData {
    throttle: number;
    steer: number;
    brake: number;
    speed: number;
    groundedWheels: number;
    wheelCompressions: number[];
  }

  export interface VehicleView {
    setControls(entity: string | EntityHandle, throttle: number, steer: number, brake?: number): boolean;
    getState(entity: string | EntityHandle): VehicleStateData | null;
  }

  export interface SpriteAnimView {
    play(entity: string | EntityHandle, clip: string, opts?: { loop?: boolean; restart?: boolean }): boolean;
    stop(entity: string | EntityHandle): boolean;
    setSpeed(entity: string | EntityHandle, speed: number): boolean;
    currentClip(entity: string | EntityHandle): string | null;
    currentFrame(entity: string | EntityHandle): number | null;
  }

  export interface DialogueView {
    start(id: string): boolean;
    advance(): boolean;
    choose(index: number): boolean;
    stop(): void;
    isActive(): boolean;
    currentNode(): string | null;
    getFlag(key: string): boolean;
    setFlag(key: string, value: boolean): void;
    getCounter(key: string): number;
    setCounter(key: string, value: number): void;
    addCounter(key: string, delta: number): number;
  }

  export interface CameraView {
    setPriority(entity: string | EntityHandle, priority: number): boolean;
    activate(entity: string | EntityHandle): boolean;
    setEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
    shake(trauma: number, durationS?: number): boolean;
    activeId(): string | null;
  }

  export type BlackboardValue = boolean | number | Vec3 | string;

  export interface AiView {
    getBlackboard(entity: string | EntityHandle, key: string): BlackboardValue | null;
    setBlackboard(entity: string | EntityHandle, key: string, value: BlackboardValue): boolean;
    runningNode(entity: string | EntityHandle): string | null;
    resetTree(entity: string | EntityHandle): boolean;
    setEnabled(entity: string | EntityHandle, enabled: boolean): boolean;
  }

  export interface SequenceView {
    play(entity: string | EntityHandle): boolean;
    pause(entity: string | EntityHandle): boolean;
    stop(entity: string | EntityHandle): boolean;
    seek(entity: string | EntityHandle, timeS: number): boolean;
    time(entity: string | EntityHandle): number | null;
    isPlaying(entity: string | EntityHandle): boolean | null;
  }

  export interface AnimView {
    state(entity: string | EntityHandle): string | null;
    setParam(entity: string | EntityHandle, name: string, value: number | boolean): boolean;
    getParam(entity: string | EntityHandle, name: string): number | boolean | null;
    setIkTarget(entity: string | EntityHandle, chain: string, target: Vec3, weight?: number): boolean;
    clearIkTarget(entity: string | EntityHandle, chain: string): boolean;
    setIkWeight(entity: string | EntityHandle, chain: string, weight: number): boolean;
    triggerHitReaction(entity: string | EntityHandle, impulse: Vec3, durationS?: number): boolean;
  }

  export interface UpdateBatch<S extends Record<string, unknown> = Record<string, unknown>> {
    readonly count: number;
    readonly entities: readonly EntityHandle[];
    readonly states: S[];
  }

  /**
   * Lifecycle contract for a Zulvox script module.
   *
   * Hooks may be exported either as top-level named exports (`export function init`, `export function update`, ...)
   * or via `export default { init, update, updateAll, onTrigger, onCollision, onEvent, onReset }`.
   */
  export interface BehaviourModule<
    S extends Record<string, unknown> = Record<string, unknown>,
    P extends Record<string, unknown> = Record<string, unknown>
  > {
    /** Called once when the entity is initialized. */
    init?(ctx: ScriptContext<S, P>): void;
    /** Called once per simulation tick for each entity using this module (unless `updateAll` is defined). */
    update?(ctx: ScriptContext<S, P>, dt: number): void;
    /** Called once per simulation tick with a batch of all entities using this module. */
    updateAll?(ctx: ScriptContext<S, P>, dt: number, batch: UpdateBatch<S>): void;
    /** Called when a trigger/sensor overlap begins (`"enter"`) or ends (`"exit"`). */
    onTrigger?(ctx: ScriptContext<S, P>, other: EntityHandle, phase: "enter" | "exit"): void;
    /** Called when a solid physics contact begins (`"start"`) or ends (`"end"`). */
    onCollision?(ctx: ScriptContext<S, P>, other: EntityHandle, phase: "start" | "end"): void;
    /** Called when a targeted or broadcast event arrives via `ctx.events` (including pre-tick `ui-click`, `<action>`, `ui-escape`, and `mouse-look-state`). */
    onEvent?(ctx: ScriptContext<S, P>, event: SimEventData): void;
    /** Called after an explicit gameplay reset (`ui-reset` or `POST /reset`) restores the tick-0 snapshot so scripts can re-sync persistent save slots. Not called during rollback `World::restore`. */
    onReset?(ctx: ScriptContext<S, P>): void;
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
