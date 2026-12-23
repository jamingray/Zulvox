import {
  Badge,
  Button,
  Container,
  Dropdown,
  Panel,
  ProgressBar,
  Slider,
  Text,
  Toggle,
} from "@zulvox/ui";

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
          Display, Audio &amp; Sky-Lift
        </Text>
        <Text id="lbl_window_mode" className="display-stat" textKey="hud.windowMode">
          Window: {graphics.windowMode} | {graphics.renderResolution}
        </Text>
        <Dropdown
          id="dd_window_mode"
          className="widget-dropdown"
          options={["Windowed", "Borderless", "Fullscreen"]}
          selectedIndex={0}
          action="ui-graphics-window-mode"
          focusDown="sld_master_vol"
          focusPrev="btn_reset"
          focusNext="sld_master_vol"
        />
        <Container id="row_render_res" className="ctrl-row">
          <Button
            id="btn_res_720p"
            className="btn-res"
            textKey="hud.res720"
            action="ui-graphics-render-res:1280x720"
            focusRight="btn_res_1080p"
            focusDown="sld_master_vol"
          >
            720p
          </Button>
          <Button
            id="btn_res_1080p"
            className="btn-res"
            textKey="hud.res1080"
            action="ui-graphics-render-res:1920x1080"
            focusLeft="btn_res_720p"
            focusRight="btn_res_auto"
            focusDown="sld_master_vol"
          >
            1080p
          </Button>
          <Button
            id="btn_res_auto"
            className="btn-res"
            textKey="hud.resAuto"
            action="ui-graphics-render-res:auto"
            focusLeft="btn_res_1080p"
            focusDown="sld_master_vol"
          >
            Auto
          </Button>
        </Container>
        <Slider
          id="sld_master_vol"
          className="widget-slider"
          textKey="hud.masterAudio"
          value={0.85}
          min={0}
          max={1}
          step={0.05}
          action="ui-audio-bus:master"
          focusUp="dd_window_mode"
          focusDown="tog_skylift"
          focusPrev="dd_window_mode"
          focusNext="tog_skylift"
        >
          Master Audio
        </Slider>
        <Toggle
          id="tog_skylift"
          className="widget-toggle"
          textKey="hud.skylift"
          checked={true}
          action="toggle-skylift"
          focusUp="sld_master_vol"
          focusDown="btn_pause"
          focusPrev="sld_master_vol"
          focusNext="btn_pause"
        >
          Sky-Lift Patrol
        </Toggle>
      </Panel>

      <Container id="footer_bar" className="footer-left">
        <Badge id="badge_controls" className="controls-badge" textKey="hud.controls">
          WASD Move | Space Jump | Tab UI Focus
        </Badge>
        <Container id="action_row" className="btn-row">
          <Button
            id="btn_pause"
            className="btn-pause"
            textKey="hud.pause"
            action="ui-toggle-pause"
            focusUp="tog_skylift"
            focusRight="btn_reset"
            focusPrev="tog_skylift"
            focusNext="btn_reset"
          >
            Pause
          </Button>
          <Button
            id="btn_reset"
            className="btn-reset"
            textKey="hud.reset"
            action="ui-reset"
            focusUp="tog_skylift"
            focusLeft="btn_pause"
            focusPrev="btn_pause"
            focusNext="dd_window_mode"
          >
            Reset
          </Button>
        </Container>
      </Container>
    </Container>
  );
}
