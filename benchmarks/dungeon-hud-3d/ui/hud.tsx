import { Badge, Button, Container, Panel, ProgressBar, Text } from "@zulvox/ui";

export default function DungeonSanctumHud() {
  return (
    <Container id="hud_root" className="hud-root">
      <Panel id="panel_objective" className="panel">
        <Text id="lbl_title" className="title">Dungeon Sanctum</Text>
        <Text id="lbl_progress" className="progress-label">
          Goals: {goalsReached}/{goalsTotal}
        </Text>
        <ProgressBar
          id="bar_goal"
          className="progress-track"
          value={0}
          max={1}
        />
      </Panel>
      <Badge id="badge_status" className="badge">Seed 7 | 60 Hz</Badge>
      <Container id="action_bar" className="btn-row">
        <Button id="btn_pause" className="btn-pause" action="ui-toggle-pause">
          Pause
        </Button>
        <Button id="btn_reset" className="btn-reset" action="ui-reset">
          Reset
        </Button>
      </Container>
    </Container>
  );
}
