fn main() {
    let _ctx = egui::Context::default();
    let _ = std::mem::size_of::<egui_winit::State>();
    let _ = std::mem::size_of::<zulvox_render::WgpuRenderer>();
    let _ = std::mem::size_of::<wgpu::Instance>();
    let _ = std::mem::size_of::<winit::event::WindowEvent>();
}
