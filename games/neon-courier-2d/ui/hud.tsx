import { Badge, Button, Container, Panel, ProgressBar, Text } from "@zulvox/ui";

export default function NeonCourierHud() {
  return (
    <Container id="hud_root" className="hud-root">
      <Panel id="panel_objective" className="panel-top">
        <Text id="lbl_title" className="title" textKey="hud.title">
          Neon Courier 2D
        </Text>
        <Text id="lbl_objective" className="objective" textKey="hud.objective">
          Take keycard, unlock gate, extract
        </Text>
        <Text id="lbl_progress" className="progress-label" textKey="hud.progress">
          Goals: {goalsReached}/{goalsTotal}
        </Text>
        <ProgressBar
          id="bar_goal"
          className="progress-track"
          value={0}
          max={1}
        />
      </Panel>
      <Container id="footer_bar" className="footer-left">
        <Badge id="badge_controls" className="controls-badge" textKey="hud.controls">
          Arrows Move | Avoid Drones
        </Badge>
        <Container id="action_row" className="btn-row">
          <Button id="btn_pause" className="btn-pause" textKey="hud.pause" action="ui-toggle-pause">
            Pause
          </Button>
          <Button id="btn_reset" className="btn-reset" textKey="hud.reset" action="ui-reset">
            Reset
          </Button>
        </Container>
      </Container>
    </Container>
  );
}
