import type { ScriptContext, SimEventData } from "@zulvox/api";

interface DoorState extends Record<string, unknown> {
  unlocked: boolean;
}

interface DoorProps extends Record<string, unknown> {
  requiredKey: string;
  audioAsset: string;
}

export function init(ctx: ScriptContext<DoorState, DoorProps>): void {
  if (typeof ctx.state.unlocked !== "boolean") {
    ctx.state.unlocked = false;
  }
}

export function onEvent(
  ctx: ScriptContext<DoorState, DoorProps>,
  event: SimEventData
): void {
  if (event.name !== "unlock" || ctx.state.unlocked) {
    return;
  }
  const keyId = event.data["keyId"];
  if (keyId !== ctx.props.requiredKey) {
    return;
  }
  ctx.state.unlocked = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.events.emit("audio-play", {
    asset: ctx.props.audioAsset,
    position: ctx.entity.position,
    volume: 0.95,
    spatial: true,
    loop: false
  });
  ctx.events.emit("door-unlocked", { doorId: ctx.entity.id, keyId });
  ctx.log("unlocked sanctum door", { keyId });
}
