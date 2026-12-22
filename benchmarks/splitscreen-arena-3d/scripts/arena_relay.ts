import type { ScriptContext } from "@zulvox/api";

interface ArenaState extends Record<string, unknown> {
  p1Moves: number;
  p2Moves: number;
  p3Moves: number;
  p4Moves: number;
  jumpsTotal: number;
}

export function init(ctx: ScriptContext<ArenaState>): void {
  if (typeof ctx.state.p1Moves !== "number") ctx.state.p1Moves = 0;
  if (typeof ctx.state.p2Moves !== "number") ctx.state.p2Moves = 0;
  if (typeof ctx.state.p3Moves !== "number") ctx.state.p3Moves = 0;
  if (typeof ctx.state.p4Moves !== "number") ctx.state.p4Moves = 0;
  if (typeof ctx.state.jumpsTotal !== "number") ctx.state.jumpsTotal = 0;
}

export function update(ctx: ScriptContext<ArenaState>, _dt: number): void {
  for (let p = 0; p < 4; p++) {
    const pin = ctx.input.player(p);
    const mv = pin.axis("move");
    if (Math.abs(mv[0]) > 0.05 || Math.abs(mv[1]) > 0.05) {
      if (p === 0) ctx.state.p1Moves = Number(ctx.state.p1Moves) + 1;
      else if (p === 1) ctx.state.p2Moves = Number(ctx.state.p2Moves) + 1;
      else if (p === 2) ctx.state.p3Moves = Number(ctx.state.p3Moves) + 1;
      else ctx.state.p4Moves = Number(ctx.state.p4Moves) + 1;
    }
    if (pin.pressed("jump")) {
      ctx.state.jumpsTotal = Number(ctx.state.jumpsTotal) + 1;
    }
  }
}
