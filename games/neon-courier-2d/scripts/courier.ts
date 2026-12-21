import type { EntityHandle, ScriptContext, SimEventData } from "@zulvox/api";

interface CourierState extends Record<string, unknown> {
  collected: boolean;
  unlocked: boolean;
  extracted: boolean;
}

interface CourierProps extends Record<string, unknown> {
  role: string;
  barrierId?: string;
  keyId?: string;
  requiredKey?: string;
  audioAsset?: string;
}

export function init(ctx: ScriptContext<CourierState, CourierProps>): void {
  if (typeof ctx.state.collected !== "boolean") {
    ctx.state.collected = false;
  }
  if (typeof ctx.state.unlocked !== "boolean") {
    ctx.state.unlocked = false;
  }
  if (typeof ctx.state.extracted !== "boolean") {
    ctx.state.extracted = false;
  }
}

export function onTrigger(
  ctx: ScriptContext<CourierState, CourierProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || !other.hasTag("player")) {
    return;
  }
  if (ctx.props.role === "keycard" && !ctx.state.collected) {
    const keyId = ctx.props.keyId ?? "vault_key";
    const barrierId = ctx.props.barrierId ?? "laser_barrier";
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
    ctx.events.emit("keycard-collected", { keyId, by: other.id });
    ctx.events.emitTo(barrierId, "unlock", { keyId });
    ctx.log("collected vault keycard", { keyId });
    return;
  }
  if (ctx.props.role === "extract" && !ctx.state.extracted) {
    ctx.state.extracted = true;
    if (ctx.props.audioAsset) {
      ctx.events.emit("audio-play", {
        asset: ctx.props.audioAsset,
        position: ctx.entity.position,
        volume: 0.95,
        spatial: false,
        loop: false
      });
    }
    ctx.events.emit("courier-extracted", { by: other.id });
    ctx.log("courier extracted", { by: other.id });
  }
}

export function onEvent(
  ctx: ScriptContext<CourierState, CourierProps>,
  event: SimEventData
): void {
  if (ctx.props.role !== "barrier" || event.name !== "unlock" || ctx.state.unlocked) {
    return;
  }
  const keyId = event.data["keyId"];
  const required = ctx.props.requiredKey ?? "vault_key";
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
  ctx.events.emit("barrier-unlocked", { barrierId: ctx.entity.id, keyId });
  ctx.log("laser barrier disabled", { keyId });
}
