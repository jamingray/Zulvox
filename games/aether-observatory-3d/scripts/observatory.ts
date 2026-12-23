import type { EntityHandle, ScriptContext, SimEventData } from "@zulvox/api";

interface ObservatoryState extends Record<string, unknown> {
  collected: boolean;
  unlocked: boolean;
  activated: boolean;
}

interface ObservatoryProps extends Record<string, unknown> {
  role: string;
  gateId?: string;
  keyId?: string;
  requiredKey?: string;
  audioAsset?: string;
  uiClickAsset?: string;
}

export function init(ctx: ScriptContext<ObservatoryState, ObservatoryProps>): void {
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
  ctx: ScriptContext<ObservatoryState, ObservatoryProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || !other.hasTag("player")) {
    return;
  }
  if (ctx.props.role === "prism" && !ctx.state.collected) {
    const keyId = ctx.props.keyId ?? "aether_prism";
    const gateId = ctx.props.gateId ?? "sanctum_gate";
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
        attenuation: "inverse",
        refDistance: 2.0,
        rolloff: 1.0
      });
    }
    ctx.dialogue.setFlag("prism_claimed", true);
    ctx.camera.shake(0.25, 0.35);
    ctx.anim.triggerHitReaction(other, [0.0, 0.0, -0.35], 0.35);
    ctx.events.emit("prism-collected", { keyId, by: other.id });
    ctx.events.emitTo(gateId, "unlock", { keyId });
    ctx.log("collected aether prism", { keyId });
    return;
  }
  if (ctx.props.role === "beacon" && !ctx.state.activated) {
    ctx.state.activated = true;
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
    ctx.dialogue.start("sentinel_dialogue");
    ctx.dialogue.setFlag("beacon_aligned", true);
    ctx.camera.activate("sanctum_vcam");
    ctx.camera.shake(0.45, 0.55);
    ctx.events.emit("orrery-ignited", { by: other.id });
    ctx.log("orrery beacon aligned", { by: other.id });
  }
}

export function onEvent(
  ctx: ScriptContext<ObservatoryState, ObservatoryProps>,
  event: SimEventData
): void {
  if (ctx.props.role === "beacon" && event.name === "footstep") {
    const player = ctx.world.find("player");
    if (player) {
      const foot = event.data["foot"] === "right" ? "foot_r" : "foot_l";
      const side = foot === "foot_r" ? 0.18 : -0.18;
      const p = player.position;
      ctx.anim.setIkTarget(player, foot, [p[0] + side, 0.06, p[2]], 0.75);
    }
    return;
  }
  if (ctx.props.role === "beacon" && event.name === "toggle-skylift") {
    const playing = ctx.sequence.isPlaying("aether_skylift") ?? true;
    if (playing) {
      ctx.sequence.pause("aether_skylift");
    } else {
      ctx.sequence.play("aether_skylift");
    }
    return;
  }
  if (ctx.props.role === "beacon" && event.name === "ui-click") {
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
  const required = ctx.props.requiredKey ?? "aether_prism";
  if (keyId !== required) {
    return;
  }
  ctx.state.unlocked = true;
  ctx.entity.visible = false;
  ctx.entity.setColliderEnabled(false);
  ctx.world.setNavObstacleEnabled("sanctum_gate", false);
  const wing = ctx.world.find("brass_wing_gate");
  if (wing) {
    wing.setJointMotorPosition(1.45, 45.0, 8.0, 120.0);
  }
  const sensorHit = ctx.world.raycast([0.0, 2.5, 0.0], [0.0, 0.0, -1.0], 20.0, {
    mask: 8
  });
  if (sensorHit) {
    ctx.events.emit("sensor-ray-locked", {
      target: sensorHit.entityId,
      distance: sensorHit.distance
    });
  }
  if (ctx.props.audioAsset) {
    ctx.events.emit("audio-play", {
      asset: ctx.props.audioAsset,
      position: ctx.entity.position,
      volume: 0.95,
      spatial: true,
      loop: false,
      bus: "sfx",
      attenuation: "linear",
      refDistance: 2.5,
      rolloff: 1.0
    });
  }
  ctx.camera.shake(0.35, 0.45);
  ctx.events.emit("gate-unlocked", { gateId: ctx.entity.id, keyId });
  ctx.audio.setMusicState("sanctum");
  ctx.log("sanctum gate unsealed", { keyId });
}
