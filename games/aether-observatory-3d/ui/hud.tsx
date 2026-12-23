import { Badge, Button, Container, Panel, ProgressBar, Text } from "@zulvox/ui";

export default function ObservatoryHud() {
  return (
    <Container id="hud_root" className="hud-root">
      <Panel id="panel_objective" className="panel-top">
        <Text id="lbl_title" className="title" textKey="hud.title">
          Aether Observatory 3D
        </Text>
        <Text id="lbl_objective" className="objective" textKey="hud.objective">
          Claim the Aether Prism to unseal the Sanctum Gate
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

      <Panel id="panel_display" className="panel-display">
        <Text id="lbl_display_title" className="display-title" textKey="hud.displayTitle">
          Display &amp; Render Target
        </Text>
        <Text id="lbl_window_mode" className="display-stat" textKey="hud.windowMode">
          Window: {graphics.windowMode}
        </Text>
        <Text id="lbl_render_res" className="display-stat" textKey="hud.renderRes">
          Render: {graphics.renderResolution}
        </Text>
        <Container id="row_window_modes" className="ctrl-row">
          <Button
            id="btn_mode_windowed"
            className="btn-display"
            textKey="hud.modeWindowed"
            action="ui-graphics-window-mode:windowed"
          >
            Windowed
          </Button>
          <Button
            id="btn_mode_borderless"
            className="btn-display"
            textKey="hud.modeBorderless"
            action="ui-graphics-window-mode:windowed_fullscreen"
          >
            Borderless
          </Button>
        </Container>
        <Container id="row_render_res" className="ctrl-row">
          <Button
            id="btn_res_720p"
            className="btn-res"
            textKey="hud.res720"
            action="ui-graphics-render-res:1280x720"
          >
            720p
          </Button>
          <Button
            id="btn_res_1080p"
            className="btn-res"
            textKey="hud.res1080"
            action="ui-graphics-render-res:1920x1080"
          >
            1080p
          </Button>
          <Button
            id="btn_res_auto"
            className="btn-res"
            textKey="hud.resAuto"
            action="ui-graphics-render-res:auto"
          >
            Auto
          </Button>
        </Container>
      </Panel>

      <Container id="footer_bar" className="footer-left">
        <Badge id="badge_controls" className="controls-badge" textKey="hud.controls">
          WASD Move | Space Jump | Mouse Look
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
