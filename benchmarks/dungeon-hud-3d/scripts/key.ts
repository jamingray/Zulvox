import type { EntityHandle, ScriptContext } from "@zulvox/api";

interface KeyState extends Record<string, unknown> {
  collected: boolean;
}

interface KeyProps extends Record<string, unknown> {
  doorId: string;
  keyId: string;
  audioAsset: string;
}

export function init(ctx: ScriptContext<KeyState, KeyProps>): void {
  if (typeof ctx.state.collected !== "boolean") {
    ctx.state.collected = false;
  }
}

export function onTrigger(
  ctx: ScriptContext<KeyState, KeyProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || ctx.state.collected) {
    return;
  }
  if (!other.hasTag("player")) {
    return;
  }
  ctx.state.collected = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.events.emit("audio-play", {
    asset: ctx.props.audioAsset,
    position: ctx.entity.position,
    volume: 0.9,
    spatial: true,
    loop: false
  });
  ctx.events.emit("key-collected", { keyId: ctx.props.keyId, by: other.id });
  ctx.events.emitTo(ctx.props.doorId, "unlock", { keyId: ctx.props.keyId });
  ctx.log("collected dungeon key", { keyId: ctx.props.keyId });
}
