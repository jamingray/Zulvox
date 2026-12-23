import type { EntityHandle, ScriptContext, SimEventData } from "@zulvox/api";

interface SpireState extends Record<string, unknown> {
  collected: boolean;
  unlocked: boolean;
  awakened: boolean;
}

interface SpireProps extends Record<string, unknown> {
  role: string;
  gateId?: string;
  keyId?: string;
  requiredKey?: string;
  audioAsset?: string;
  uiClickAsset?: string;
}

export function init(ctx: ScriptContext<SpireState, SpireProps>): void {
  if (typeof ctx.state.collected !== "boolean") {
    ctx.state.collected = false;
  }
  if (typeof ctx.state.unlocked !== "boolean") {
    ctx.state.unlocked = false;
  }
  if (typeof ctx.state.awakened !== "boolean") {
    ctx.state.awakened = false;
  }
}

export function onTrigger(
  ctx: ScriptContext<SpireState, SpireProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || !other.hasTag("player")) {
    return;
  }
  if (ctx.props.role === "key" && !ctx.state.collected) {
    const keyId = ctx.props.keyId ?? "sunseed";
    const gateId = ctx.props.gateId ?? "vine_gate";
    ctx.state.collected = true;
    ctx.entity.visible = false;
    ctx.entity.setColliderEnabled(false);
    if (ctx.props.audioAsset) {
      ctx.events.emit("audio-play", {
        asset: ctx.props.audioAsset,
        position: ctx.entity.position,
        volume: 0.9,
        spatial: true,
        loop: false,
        bus: "sfx",
        attenuation: "linear",
        refDistance: 2.0,
        rolloff: 1.0
      });
    }
    ctx.dialogue.setFlag("sunseed_found", true);
    ctx.camera.shake(0.2, 0.3);
    ctx.events.emit("sunseed-collected", { keyId, by: other.id });
    ctx.events.emitTo(gateId, "unlock", { keyId });
    ctx.log("collected sunseed key", { keyId });
    return;
  }
  if (ctx.props.role === "shrine" && !ctx.state.awakened) {
    ctx.state.awakened = true;
    if (ctx.props.audioAsset) {
      ctx.events.emit("audio-play", {
        asset: ctx.props.audioAsset,
        position: ctx.entity.position,
        volume: 0.95,
        spatial: false,
        loop: false,
        bus: "sfx",
        attenuation: "linear",
        refDistance: 2.0,
        rolloff: 1.0
      });
    }
    ctx.dialogue.start("shrine_dialogue");
    ctx.dialogue.setFlag("shrine_awakened", true);
    ctx.camera.activate("shrine_focus_vcam");
    ctx.camera.shake(0.4, 0.5);
    ctx.events.emit("shrine-awakened", { by: other.id });
    ctx.log("canopy shrine awakened", { by: other.id });
  }
}

export function onEvent(
  ctx: ScriptContext<SpireState, SpireProps>,
  event: SimEventData
): void {
  if (ctx.props.role === "shrine" && event.name === "toggle-stone-lift") {
    const playing = ctx.sequence.isPlaying("stone_lift_2d") ?? true;
    if (playing) {
      ctx.sequence.pause("stone_lift_2d");
    } else {
      ctx.sequence.play("stone_lift_2d");
    }
    return;
  }
  if (ctx.props.role === "shrine" && event.name === "ui-click") {
    const clickAsset = ctx.props.uiClickAsset ?? "assets/sfx/ui_click.wav";
    ctx.events.emit("audio-play", {
      asset: clickAsset,
      volume: 0.65,
      spatial: false,
      loop: false,
      bus: "ui"
    });
    return;
  }
  if (ctx.props.role !== "gate" || event.name !== "unlock" || ctx.state.unlocked) {
    return;
  }
  const keyId = event.data["keyId"];
  const required = ctx.props.requiredKey ?? "sunseed";
  if (keyId !== required) {
    return;
  }
  ctx.state.unlocked = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.world.setNavObstacleEnabled("vine_gate", false);
  if (ctx.props.audioAsset) {
    ctx.events.emit("audio-play", {
      asset: ctx.props.audioAsset,
      position: ctx.entity.position,
      volume: 0.95,
      spatial: true,
      loop: false,
      bus: "sfx",
      attenuation: "linear",
      refDistance: 2.0,
      rolloff: 1.0
    });
  }
  ctx.camera.shake(0.3, 0.4);
  ctx.events.emit("gate-unlocked", { gateId: ctx.entity.id, keyId });
  ctx.audio.setMusicState("shrine");
  ctx.log("vine gate parted", { keyId });
}
