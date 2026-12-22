import { Badge, Button, Container, Panel, Text } from "@zulvox/ui";

export default function CustomGraphicsOptionsHud() {
  return (
    <Container id="hud_root" className="hud-root">
      <Panel id="panel_header" className="header-panel">
        <Text id="lbl_title" className="header-title">
          CUSTOM OPTIONS STUDIO
        </Text>
        <Text id="lbl_subtitle" className="header-subtitle">
          Custom TSX/CSS UI | Built-in F10 Disabled
        </Text>
      </Panel>

      <Badge id="badge_controls" className="controls-badge">
        WASD Move | Walk onto Goal Pad
      </Badge>

      <Panel id="panel_options" className="options-panel">
        <Text id="lbl_options_heading" className="options-heading">
          Graphics Options
        </Text>

        <Panel id="opt_status_card" className="status-card">
          <Text id="stat_preset" className="status-line">
            Preset: {graphics.preset}
          </Text>
          <Text id="stat_rt" className="status-line">
            RT: {graphics.rayTracing}
          </Text>
          <Text id="stat_upscaler" className="status-line">
            Upscaler: {graphics.upscaler}
          </Text>
          <Text id="stat_dxr" className="status-line">
            DXR: {graphics.dxrSupported}
          </Text>
        </Panel>

        <Text id="lbl_presets" className="section-label">
          Quality Preset
        </Text>
        <Container id="row_presets" className="preset-row">
          <Button id="btn_opt_low" className="btn-preset" action="opt-low">
            Low
          </Button>
          <Button id="btn_opt_med" className="btn-preset" action="opt-med">
            Med
          </Button>
          <Button id="btn_opt_high" className="btn-preset" action="opt-high">
            High
          </Button>
          <Button id="btn_opt_ultra" className="btn-preset" action="opt-ultra">
            Ultra
          </Button>
        </Container>

        <Text id="lbl_toggles" className="section-label">
          Renderer Overrides
        </Text>
        <Container id="row_toggles" className="toggle-row">
          <Button id="btn_opt_rt_pt" className="btn-rt" action="opt-rt-pt">
            Path Trace
          </Button>
          <Button id="btn_opt_tsr" className="btn-tsr" action="opt-tsr">
            Toggle TSR
          </Button>
        </Container>

        <Button id="btn_opt_save" className="btn-save" action="opt-save">
          Save Settings
        </Button>
      </Panel>
    </Container>
  );
}
