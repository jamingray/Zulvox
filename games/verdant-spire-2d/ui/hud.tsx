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

export default function VerdantSpireHud() {
  return (
    <Container id="hud_root" className="hud-root">
      <Panel id="panel_objective" className="panel-top">
        <Text id="lbl_title" className="title" textKey="hud.title">
          Verdant Spire 2D
        </Text>
        <Text id="lbl_objective" className="objective" textKey="hud.objective">
          Gather the Sunseed Key on the spire ledge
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
          Display, Audio &amp; Lift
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
            focusRight="btn_res_900p"
            focusDown="sld_master_vol"
          >
            720p
          </Button>
          <Button
            id="btn_res_900p"
            className="btn-res"
            textKey="hud.res900"
            action="ui-graphics-render-res:1600x900"
            focusLeft="btn_res_720p"
            focusRight="btn_res_auto"
            focusDown="sld_master_vol"
          >
            900p
          </Button>
          <Button
            id="btn_res_auto"
            className="btn-res"
            textKey="hud.resAuto"
            action="ui-graphics-render-res:auto"
            focusLeft="btn_res_900p"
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
          focusDown="tog_stone_lift"
          focusPrev="dd_window_mode"
          focusNext="tog_stone_lift"
        >
          Master Audio
        </Slider>
        <Toggle
          id="tog_stone_lift"
          className="widget-toggle"
          textKey="hud.stoneLift"
          checked={true}
          action="toggle-stone-lift"
          focusUp="sld_master_vol"
          focusDown="btn_pause"
          focusPrev="sld_master_vol"
          focusNext="btn_pause"
        >
          Stone Lift Active
        </Toggle>
      </Panel>

      <Container id="footer_bar" className="footer-left">
        <Badge id="badge_controls" className="controls-badge" textKey="hud.controls">
          Arrows Move | Space Jump | Tab UI Focus
        </Badge>
        <Container id="action_row" className="btn-row">
          <Button
            id="btn_pause"
            className="btn-pause"
            textKey="hud.pause"
            action="ui-toggle-pause"
            focusUp="tog_stone_lift"
            focusRight="btn_reset"
            focusPrev="tog_stone_lift"
            focusNext="btn_reset"
          >
            Pause
          </Button>
          <Button
            id="btn_reset"
            className="btn-reset"
            textKey="hud.reset"
            action="ui-reset"
            focusUp="tog_stone_lift"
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
