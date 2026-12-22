import type { ScriptContext } from "@zulvox/api";

interface ShowcaseState extends Record<string, unknown> {
  elapsed: number;
  steps: number;
}

export function init(ctx: ScriptContext<ShowcaseState>): void {
  if (typeof ctx.state.elapsed !== "number") ctx.state.elapsed = 0;
  if (typeof ctx.state.steps !== "number") ctx.state.steps = 0;
}

export function update(ctx: ScriptContext<ShowcaseState>, dt: number): void {
  const elapsed = Number(ctx.state.elapsed) + dt;
  ctx.state.elapsed = elapsed;
  ctx.state.steps = Number(ctx.state.steps) + 1;
  const crystal = ctx.world.find("energy_crystal");
  if (crystal) {
    const pos = crystal.position;
    crystal.position = [pos[0], 1.9 + Math.sin(elapsed * 2.2) * 0.14, pos[2]];
  }
}
