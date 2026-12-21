import type { EntityHandle, ScriptContext, SimEventData } from "@zulvox/api";

interface CitadelState extends Record<string, unknown> {
  collected: boolean;
  unlocked: boolean;
  activated: boolean;
}

interface CitadelProps extends Record<string, unknown> {
  role: string;
  gateId?: string;
  keyId?: string;
  requiredKey?: string;
  audioAsset?: string;
}

export function init(ctx: ScriptContext<CitadelState, CitadelProps>): void {
  if (typeof ctx.state.collected !== "boolean") {
    ctx.state.collected = false;
  }
  if (typeof ctx.state.unlocked !== "boolean") {
    ctx.state.unlocked = false;
  }
  if (typeof ctx.state.activated !== "boolean") {
    ctx.state.activated = false;
  }
}

export function onTrigger(
  ctx: ScriptContext<CitadelState, CitadelProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || !other.hasTag("player")) {
    return;
  }
  if (ctx.props.role === "relic" && !ctx.state.collected) {
    const keyId = ctx.props.keyId ?? "spark_relic";
    const gateId = ctx.props.gateId ?? "citadel_gate";
    ctx.state.collected = true;
    ctx.entity.visible = false;
    ctx.entity.setColliderEnabled(false);
    if (ctx.props.audioAsset) {
      ctx.events.emit("audio-play", {
        asset: ctx.props.audioAsset,
        position: ctx.entity.position,
        volume: 0.9,
        spatial: false,
        loop: false
      });
    }
    ctx.events.emit("relic-collected", { keyId, by: other.id });
    ctx.events.emitTo(gateId, "unlock", { keyId });
    ctx.log("collected spark relic", { keyId });
    return;
  }
  if (ctx.props.role === "spire" && !ctx.state.activated) {
    ctx.state.activated = true;
    if (ctx.props.audioAsset) {
      ctx.events.emit("audio-play", {
        asset: ctx.props.audioAsset,
        position: ctx.entity.position,
        volume: 0.95,
        spatial: false,
        loop: false
      });
    }
    ctx.events.emit("spire-ignited", { by: other.id });
    ctx.log("spire beacon ignited", { by: other.id });
  }
}

export function onEvent(
  ctx: ScriptContext<CitadelState, CitadelProps>,
  event: SimEventData
): void {
  if (ctx.props.role !== "gate" || event.name !== "unlock" || ctx.state.unlocked) {
    return;
  }
  const keyId = event.data["keyId"];
  const required = ctx.props.requiredKey ?? "spark_relic";
  if (keyId !== required) {
    return;
  }
  ctx.state.unlocked = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  if (ctx.props.audioAsset) {
    ctx.events.emit("audio-play", {
      asset: ctx.props.audioAsset,
      position: ctx.entity.position,
      volume: 0.95,
      spatial: false,
      loop: false
    });
  }
  ctx.events.emit("gate-unlocked", { gateId: ctx.entity.id, keyId });
  ctx.log("citadel gate unlocked", { keyId });
}
