import type {
  EntityHandle,
  GraphicsQualityPreset,
  ScriptContext,
  SimEventData,
} from "@zulvox/api";

interface GraphicsMenuState extends Record<string, unknown> {
  lastAction: string;
  actionsHandled: number;
  goalReached: boolean;
}

interface GraphicsMenuProps extends Record<string, unknown> {
  goalId?: string;
}

const PRESET_ACTIONS: Record<string, "low" | "medium" | "high" | "ultra"> = {
  "opt-low": "low",
  "opt-med": "medium",
  "opt-high": "high",
  "opt-ultra": "ultra",
};

export function init(
  ctx: ScriptContext<GraphicsMenuState, GraphicsMenuProps>
): void {
  if (typeof ctx.state.lastAction !== "string") {
    ctx.state.lastAction = "none";
  }
  if (typeof ctx.state.actionsHandled !== "number") {
    ctx.state.actionsHandled = 0;
  }
  if (typeof ctx.state.goalReached !== "boolean") {
    ctx.state.goalReached = false;
  }
}

export function onTrigger(
  ctx: ScriptContext<GraphicsMenuState, GraphicsMenuProps>,
  other: EntityHandle,
  phase: "enter" | "exit"
): void {
  if (phase !== "enter" || ctx.state.goalReached) {
    return;
  }
  if (!other.hasTag("player")) {
    return;
  }
  ctx.state.goalReached = true;
  ctx.log("player reached custom options goal", {
    goalId: ctx.props.goalId ?? "custom_ui_goal",
    by: other.id,
  });
}

export function onEvent(
  ctx: ScriptContext<GraphicsMenuState, GraphicsMenuProps>,
  event: SimEventData
): void {
  if (event.name === "goal-reached") {
    ctx.state.goalReached = true;
    return;
  }
  if (event.name !== "ui-click") {
    return;
  }

  const rawAction = event.data.action;
  if (typeof rawAction !== "string") {
    return;
  }

  const preset = PRESET_ACTIONS[rawAction];
  if (preset !== undefined) {
    const applied = ctx.graphics.setPreset(preset);
    recordAction(ctx, rawAction);
    ctx.log("preset applied", { preset, applied });
    return;
  }

  switch (rawAction) {
    case "opt-rt-pt": {
      const applied = ctx.graphics.apply({
        qualityPreset: "custom" as GraphicsQualityPreset,
        rayTracing: "path_tracing",
      });
      recordAction(ctx, rawAction);
      ctx.log("enabled path tracing", { applied });
      break;
    }
    case "opt-tsr": {
      const current = ctx.graphics.getSettings();
      const nextUpscaler = current.upscaler === "tsr" ? "off" : "tsr";
      const applied = ctx.graphics.apply({
        qualityPreset: "custom" as GraphicsQualityPreset,
        upscaler: nextUpscaler,
      });
      recordAction(ctx, rawAction);
      ctx.log("toggled TSR", { nextUpscaler, applied });
      break;
    }
    case "opt-save": {
      ctx.graphics.save();
      recordAction(ctx, rawAction);
      ctx.log("saved graphics settings");
      break;
    }
    default:
      break;
  }
}

function recordAction(
  ctx: ScriptContext<GraphicsMenuState, GraphicsMenuProps>,
  action: string
): void {
  ctx.state.lastAction = action;
  ctx.state.actionsHandled = (Number(ctx.state.actionsHandled) || 0) + 1;
}
