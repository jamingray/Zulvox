use std::collections::BTreeMap;
use std::fmt;

use schemars::JsonSchema;
use serde::de::{MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::components::Component;
use crate::manifest::{InputMapConfig, ProjectManifest};
use crate::persistence::RayTracingMode;
use crate::ui::UiDocument;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SceneSpace {
    #[serde(rename = "3d")]
    ThreeD,
    #[serde(rename = "2d")]
    TwoD,
}

impl SceneSpace {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeD => "3d",
            Self::TwoD => "2d",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    Mesh,
    Texture,
    Audio,
    Font,
    Material,
    Terrain,
    Prefab,
    Vfx,
    Shader,
    Tileset,
    #[serde(rename = "animgraph", alias = "anim_graph")]
    AnimGraph,
    Sequence,
    Behavior,
    Dialogue,
    #[serde(rename = "spritesheet", alias = "sprite_sheet")]
    SpriteSheet,
    #[serde(rename = "items", alias = "item_database")]
    Items,
    #[serde(rename = "lut", alias = "lut3d")]
    Lut,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AssetDecl {
    pub kind: AssetKind,
    pub path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Bounds3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct FogConfig {
    pub color: String,
    pub density: f32,
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_shadow_resolution() -> u32 {
    2048
}

fn default_shadow_ortho_extent() -> f32 {
    28.0
}

fn default_shadow_bias() -> f32 {
    0.0018
}

fn default_shadow_normal_bias() -> f32 {
    0.035
}

fn default_shadow_softness() -> f32 {
    1.25
}

fn default_shadow_strength() -> f32 {
    0.85
}

fn default_shadow_cascades() -> u32 {
    3
}

fn default_shadow_cascade_lambda() -> f32 {
    0.65
}

fn default_shadow_max_distance() -> f32 {
    70.0
}

fn default_ssao_radius() -> f32 {
    0.75
}

fn default_ssao_bias() -> f32 {
    0.03
}

fn default_ssao_intensity() -> f32 {
    1.0
}

fn default_ssao_samples() -> u32 {
    16
}

fn default_ssr_max_steps() -> u32 {
    32
}

fn default_ssr_max_distance() -> f32 {
    24.0
}

fn default_ssr_thickness() -> f32 {
    0.35
}

fn default_ssr_max_roughness() -> f32 {
    0.55
}

fn default_ssr_intensity() -> f32 {
    0.65
}

fn default_bloom_threshold() -> f32 {
    1.0
}

fn default_bloom_knee() -> f32 {
    0.5
}

fn default_bloom_intensity() -> f32 {
    0.38
}

fn default_bloom_radius() -> f32 {
    1.5
}

fn default_postfx_exposure() -> f32 {
    1.05
}

fn default_postfx_vignette() -> f32 {
    0.18
}

fn default_postfx_saturation() -> f32 {
    1.04
}

fn default_postfx_contrast() -> f32 {
    1.0
}

fn default_ibl_intensity() -> f32 {
    1.0
}

fn default_ibl_resolution() -> u32 {
    128
}

fn default_dof_focus_distance() -> f32 {
    10.0
}

fn default_dof_focus_range() -> f32 {
    4.0
}

fn default_dof_max_blur() -> f32 {
    4.5
}

fn default_dof_bokeh_samples() -> u32 {
    16
}

fn default_motion_blur_intensity() -> f32 {
    0.5
}

fn default_motion_blur_samples() -> u32 {
    8
}

fn default_motion_blur_max_velocity() -> f32 {
    0.06
}

fn default_deferred_max_lights() -> u32 {
    64
}

fn default_vg_cluster_size() -> u32 {
    64
}

fn default_vg_error_threshold_px() -> f32 {
    1.5
}

fn default_gi_intensity() -> f32 {
    1.0
}

fn default_gi_max_distance() -> f32 {
    20.0
}

fn default_gi_rays_per_pixel() -> u32 {
    4
}

fn default_gi_bounces() -> u32 {
    2
}

fn default_gi_voxel_resolution() -> u32 {
    32
}

fn default_clouds_coverage() -> f32 {
    0.52
}

fn default_clouds_density() -> f32 {
    0.85
}

fn default_clouds_altitude() -> f32 {
    120.0
}

fn default_clouds_thickness() -> f32 {
    65.0
}

fn default_clouds_wind_speed() -> f32 {
    4.0
}

fn default_clouds_wind_dir() -> [f32; 2] {
    [1.0, 0.35]
}

fn default_clouds_steps() -> u32 {
    32
}

fn default_clouds_sun_scattering() -> f32 {
    0.75
}

fn default_ocean_extent() -> f32 {
    240.0
}

fn default_ocean_wave_amplitude() -> f32 {
    0.42
}

fn default_ocean_wave_frequency() -> f32 {
    0.22
}

fn default_ocean_choppiness() -> f32 {
    0.65
}

fn default_ocean_wind_speed() -> f32 {
    1.2
}

fn default_ocean_deep_color() -> String {
    "#062844".to_string()
}

fn default_ocean_shallow_color() -> String {
    "#188996".to_string()
}

fn default_ocean_foam_strength() -> f32 {
    0.75
}

fn default_ocean_absorption() -> f32 {
    0.38
}

fn default_dxr_mode() -> RayTracingMode {
    RayTracingMode::RtxLighting
}

fn default_dxr_gi_rays_per_pixel() -> u32 {
    2
}

fn default_dxr_gi_intensity() -> f32 {
    1.0
}

fn default_dxr_reflection_max_roughness() -> f32 {
    0.55
}

fn default_dxr_reflection_intensity() -> f32 {
    1.0
}

fn default_dxr_max_distance() -> f32 {
    60.0
}

fn default_dxr_path_trace_bounces() -> u32 {
    2
}

fn default_dxr_svgf_passes() -> u32 {
    4
}

fn default_dxr_path_trace_spp() -> u32 {
    2
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DxrConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_dxr_mode")]
    pub mode: RayTracingMode,
    #[serde(default = "default_true")]
    pub shadows: bool,
    #[serde(default = "default_true")]
    pub reflections: bool,
    #[serde(default = "default_true")]
    pub gi: bool,
    #[serde(default = "default_dxr_gi_rays_per_pixel")]
    pub gi_rays_per_pixel: u32,
    #[serde(default = "default_dxr_gi_intensity")]
    pub gi_intensity: f32,
    #[serde(default = "default_dxr_reflection_max_roughness")]
    pub reflection_max_roughness: f32,
    #[serde(default = "default_dxr_reflection_intensity")]
    pub reflection_intensity: f32,
    #[serde(default = "default_dxr_max_distance")]
    pub max_distance: f32,
    #[serde(default = "default_true")]
    pub denoise: bool,
    #[serde(default = "default_dxr_path_trace_bounces")]
    pub path_trace_bounces: u32,
    #[serde(default = "default_true")]
    pub svgf_enabled: bool,
    #[serde(default = "default_dxr_svgf_passes")]
    pub svgf_passes: u32,
    #[serde(default = "default_true")]
    pub mis_emissive_sampling: bool,
    #[serde(default = "default_dxr_path_trace_spp")]
    pub path_trace_spp: u32,
}

impl Default for DxrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: default_dxr_mode(),
            shadows: true,
            reflections: true,
            gi: true,
            gi_rays_per_pixel: default_dxr_gi_rays_per_pixel(),
            gi_intensity: default_dxr_gi_intensity(),
            reflection_max_roughness: default_dxr_reflection_max_roughness(),
            reflection_intensity: default_dxr_reflection_intensity(),
            max_distance: default_dxr_max_distance(),
            denoise: true,
            path_trace_bounces: default_dxr_path_trace_bounces(),
            svgf_enabled: true,
            svgf_passes: default_dxr_svgf_passes(),
            mis_emissive_sampling: true,
            path_trace_spp: default_dxr_path_trace_spp(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DeferredConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_deferred_max_lights")]
    pub max_lights: u32,
}

impl Default for DeferredConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_lights: default_deferred_max_lights(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VirtualGeometryConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_vg_cluster_size")]
    pub cluster_size: u32,
    #[serde(default)]
    pub lod_bias: f32,
    #[serde(default = "default_vg_error_threshold_px")]
    pub error_threshold_px: f32,
    #[serde(default = "default_true")]
    pub frustum_cull: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub gpu_cull: bool,
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub hi_z_occlusion: bool,
}

impl Default for VirtualGeometryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cluster_size: default_vg_cluster_size(),
            lod_bias: 0.0,
            error_threshold_px: default_vg_error_threshold_px(),
            frustum_cull: true,
            gpu_cull: true,
            hi_z_occlusion: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RtGiConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_gi_intensity")]
    pub intensity: f32,
    #[serde(default = "default_gi_max_distance")]
    pub max_distance: f32,
    #[serde(default = "default_gi_rays_per_pixel")]
    pub rays_per_pixel: u32,
    #[serde(default = "default_gi_bounces")]
    pub bounces: u32,
    #[serde(default = "default_gi_voxel_resolution")]
    pub voxel_resolution: u32,
}

impl Default for RtGiConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            intensity: default_gi_intensity(),
            max_distance: default_gi_max_distance(),
            rays_per_pixel: default_gi_rays_per_pixel(),
            bounces: default_gi_bounces(),
            voxel_resolution: default_gi_voxel_resolution(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VolumetricCloudsConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_clouds_coverage")]
    pub coverage: f32,
    #[serde(default = "default_clouds_density")]
    pub density: f32,
    #[serde(default = "default_clouds_altitude")]
    pub altitude: f32,
    #[serde(default = "default_clouds_thickness")]
    pub thickness: f32,
    #[serde(default = "default_clouds_wind_speed")]
    pub wind_speed: f32,
    #[serde(default = "default_clouds_wind_dir")]
    pub wind_dir: [f32; 2],
    #[serde(default = "default_clouds_steps")]
    pub steps: u32,
    #[serde(default = "default_clouds_sun_scattering")]
    pub sun_scattering: f32,
}

impl Default for VolumetricCloudsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            coverage: default_clouds_coverage(),
            density: default_clouds_density(),
            altitude: default_clouds_altitude(),
            thickness: default_clouds_thickness(),
            wind_speed: default_clouds_wind_speed(),
            wind_dir: default_clouds_wind_dir(),
            steps: default_clouds_steps(),
            sun_scattering: default_clouds_sun_scattering(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OceanConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub water_level: f32,
    #[serde(default = "default_ocean_extent")]
    pub extent: f32,
    #[serde(default = "default_ocean_wave_amplitude")]
    pub wave_amplitude: f32,
    #[serde(default = "default_ocean_wave_frequency")]
    pub wave_frequency: f32,
    #[serde(default = "default_ocean_choppiness")]
    pub choppiness: f32,
    #[serde(default = "default_ocean_wind_speed")]
    pub wind_speed: f32,
    #[serde(default = "default_ocean_deep_color")]
    pub deep_color: String,
    #[serde(default = "default_ocean_shallow_color")]
    pub shallow_color: String,
    #[serde(default = "default_ocean_foam_strength")]
    pub foam_strength: f32,
    #[serde(default = "default_ocean_absorption")]
    pub absorption: f32,
}

impl Default for OceanConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            water_level: 0.0,
            extent: default_ocean_extent(),
            wave_amplitude: default_ocean_wave_amplitude(),
            wave_frequency: default_ocean_wave_frequency(),
            choppiness: default_ocean_choppiness(),
            wind_speed: default_ocean_wind_speed(),
            deep_color: default_ocean_deep_color(),
            shallow_color: default_ocean_shallow_color(),
            foam_strength: default_ocean_foam_strength(),
            absorption: default_ocean_absorption(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IblPreset {
    #[default]
    ProceduralSky,
    Studio,
    Sunset,
    Night,
    Equirect,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IblConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub preset: IblPreset,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_map: Option<String>,
    #[serde(default = "default_ibl_intensity")]
    pub intensity: f32,
    #[serde(default = "default_true")]
    pub skybox: bool,
    #[serde(default)]
    pub rotation_deg: f32,
    #[serde(default = "default_ibl_resolution")]
    pub resolution: u32,
}

impl Default for IblConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            preset: IblPreset::ProceduralSky,
            environment_map: None,
            intensity: default_ibl_intensity(),
            skybox: true,
            rotation_deg: 0.0,
            resolution: default_ibl_resolution(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DofConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_dof_focus_distance")]
    pub focus_distance: f32,
    #[serde(default = "default_dof_focus_range")]
    pub focus_range: f32,
    #[serde(default = "default_dof_max_blur")]
    pub max_blur: f32,
    #[serde(default = "default_dof_bokeh_samples")]
    pub bokeh_samples: u32,
}

impl Default for DofConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            focus_distance: default_dof_focus_distance(),
            focus_range: default_dof_focus_range(),
            max_blur: default_dof_max_blur(),
            bokeh_samples: default_dof_bokeh_samples(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MotionBlurConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_motion_blur_intensity")]
    pub intensity: f32,
    #[serde(default = "default_motion_blur_samples")]
    pub samples: u32,
    #[serde(default = "default_motion_blur_max_velocity")]
    pub max_velocity: f32,
}

impl Default for MotionBlurConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            intensity: default_motion_blur_intensity(),
            samples: default_motion_blur_samples(),
            max_velocity: default_motion_blur_max_velocity(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ShadowConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_shadow_resolution")]
    pub resolution: u32,
    #[serde(default = "default_shadow_ortho_extent")]
    pub ortho_extent: f32,
    #[serde(default = "default_shadow_bias")]
    pub bias: f32,
    #[serde(default = "default_shadow_normal_bias")]
    pub normal_bias: f32,
    #[serde(default = "default_shadow_softness")]
    pub softness: f32,
    #[serde(default = "default_shadow_strength")]
    pub strength: f32,
    #[serde(default = "default_shadow_cascades")]
    pub cascades: u32,
    #[serde(default = "default_shadow_cascade_lambda")]
    pub cascade_lambda: f32,
    #[serde(default = "default_shadow_max_distance")]
    pub max_distance: f32,
}

impl Default for ShadowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            resolution: default_shadow_resolution(),
            ortho_extent: default_shadow_ortho_extent(),
            bias: default_shadow_bias(),
            normal_bias: default_shadow_normal_bias(),
            softness: default_shadow_softness(),
            strength: default_shadow_strength(),
            cascades: default_shadow_cascades(),
            cascade_lambda: default_shadow_cascade_lambda(),
            max_distance: default_shadow_max_distance(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SsaoConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_ssao_radius")]
    pub radius: f32,
    #[serde(default = "default_ssao_bias")]
    pub bias: f32,
    #[serde(default = "default_ssao_intensity")]
    pub intensity: f32,
    #[serde(default = "default_ssao_samples")]
    pub samples: u32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            radius: default_ssao_radius(),
            bias: default_ssao_bias(),
            intensity: default_ssao_intensity(),
            samples: default_ssao_samples(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SsrConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_ssr_max_steps")]
    pub max_steps: u32,
    #[serde(default = "default_ssr_max_distance")]
    pub max_distance: f32,
    #[serde(default = "default_ssr_thickness")]
    pub thickness: f32,
    #[serde(default = "default_ssr_max_roughness")]
    pub max_roughness: f32,
    #[serde(default = "default_ssr_intensity")]
    pub intensity: f32,
}

impl Default for SsrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_steps: default_ssr_max_steps(),
            max_distance: default_ssr_max_distance(),
            thickness: default_ssr_thickness(),
            max_roughness: default_ssr_max_roughness(),
            intensity: default_ssr_intensity(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BloomConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_bloom_threshold")]
    pub threshold: f32,
    #[serde(default = "default_bloom_knee")]
    pub knee: f32,
    #[serde(default = "default_bloom_intensity")]
    pub intensity: f32,
    #[serde(default = "default_bloom_radius")]
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: default_bloom_threshold(),
            knee: default_bloom_knee(),
            intensity: default_bloom_intensity(),
            radius: default_bloom_radius(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PostFxConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_postfx_exposure")]
    pub exposure: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom: Option<BloomConfig>,
    #[serde(default = "default_postfx_vignette")]
    pub vignette: f32,
    #[serde(default = "default_postfx_saturation")]
    pub saturation: f32,
    #[serde(default = "default_postfx_contrast")]
    pub contrast: f32,
    #[serde(default)]
    pub chromatic_aberration: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssao: Option<SsaoConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssr: Option<SsrConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dof: Option<DofConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_blur: Option<MotionBlurConfig>,
}

impl Default for PostFxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            exposure: default_postfx_exposure(),
            bloom: None,
            vignette: default_postfx_vignette(),
            saturation: default_postfx_saturation(),
            contrast: default_postfx_contrast(),
            chromatic_aberration: 0.0,
            ssao: None,
            ssr: None,
            dof: None,
            motion_blur: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EnvironmentConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_intensity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fog: Option<FogConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadows: Option<ShadowConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_fx: Option<PostFxConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ibl: Option<IblConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deferred: Option<DeferredConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_geometry: Option<VirtualGeometryConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gi: Option<RtGiConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clouds: Option<VolumetricCloudsConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocean: Option<OceanConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dxr: Option<DxrConfig>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneBudgets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_entities: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dynamic_bodies: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_triangles: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SplitScreenLayout {
    #[default]
    Horizontal,
    Vertical,
    Grid,
}

fn default_split_players() -> u8 {
    2
}

fn default_split_divider_width() -> u32 {
    4
}

fn default_split_divider_color() -> String {
    "#0f172a".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SplitScreenConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_split_players")]
    pub players: u8,
    #[serde(default)]
    pub layout: SplitScreenLayout,
    #[serde(default = "default_split_divider_width")]
    pub divider_width_px: u32,
    #[serde(default = "default_split_divider_color")]
    pub divider_color: String,
    #[serde(default = "default_true")]
    pub show_player_badges: bool,
}

impl Default for SplitScreenConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            players: default_split_players(),
            layout: SplitScreenLayout::Horizontal,
            divider_width_px: default_split_divider_width(),
            divider_color: default_split_divider_color(),
            show_player_badges: true,
        }
    }
}

fn default_max_players() -> u8 {
    2
}

fn default_max_rollback_frames() -> u32 {
    8
}

fn default_input_delay_frames() -> u32 {
    2
}

fn default_desync_check_interval() -> u64 {
    30
}

fn default_input_redundancy() -> u32 {
    6
}

fn default_lan_discovery_port() -> u16 {
    7801
}

fn default_max_spectators() -> u8 {
    4
}

/// Optional multiplayer lobby, LAN discovery, late-join & spectator settings (`v3.4.0`, `GAP-N2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NetLobbyConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_lan_discovery_port")]
    pub lan_discovery_port: u16,
    #[serde(default = "default_max_spectators")]
    pub max_spectators: u8,
    #[serde(default = "default_true")]
    pub allow_late_join: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relay_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub room_code: Option<String>,
}

impl Default for NetLobbyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            lan_discovery_port: default_lan_discovery_port(),
            max_spectators: default_max_spectators(),
            allow_late_join: true,
            relay_url: None,
            room_code: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MultiplayerConfig {
    #[serde(default = "default_max_players")]
    pub max_players: u8,
    #[serde(default = "default_max_rollback_frames")]
    pub max_rollback_frames: u32,
    #[serde(default = "default_input_delay_frames")]
    pub input_delay_frames: u32,
    #[serde(default = "default_desync_check_interval")]
    pub desync_check_interval: u64,
    #[serde(default = "default_input_redundancy")]
    pub input_redundancy: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_screen: Option<SplitScreenConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lobby: Option<NetLobbyConfig>,
}

impl Default for MultiplayerConfig {
    fn default() -> Self {
        Self {
            max_players: default_max_players(),
            max_rollback_frames: default_max_rollback_frames(),
            input_delay_frames: default_input_delay_frames(),
            desync_check_interval: default_desync_check_interval(),
            input_redundancy: default_input_redundancy(),
            split_screen: None,
            lobby: None,
        }
    }
}

/// High-level role of a scene used by validation and automated playtesting (`v3.4.0`, `GAP-8`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SceneKind {
    #[default]
    Gameplay,
    Cutscene,
    Menu,
}

fn is_default_scene_kind(kind: &SceneKind) -> bool {
    *kind == SceneKind::Gameplay
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneMeta {
    pub name: String,
    pub space: SceneSpace,
    #[serde(default, skip_serializing_if = "is_default_scene_kind")]
    pub scene_kind: SceneKind,
    /// Optional per-scene simulation tick rate override (`1..=240` Hz).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Bounds3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gravity: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<EnvironmentConfig>,
    #[serde(default)]
    pub strings: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<InputMapConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<SceneBudgets>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiplayer: Option<MultiplayerConfig>,
}

/// Entity transform in right-handed metres (`+X` right, `+Y` up, `-Z` forward).
/// Rotation is a unit quaternion `[x, y, z, w]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TransformDoc {
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default = "identity_quat")]
    pub rotation: [f32; 4],
    #[serde(default = "unit_scale")]
    pub scale: [f32; 3],
}

impl Default for TransformDoc {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation: identity_quat(),
            scale: unit_scale(),
        }
    }
}

fn identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

fn unit_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Map of component kind name -> strongly typed `Component`.
/// Serializes cleanly as `{ "camera": { ... }, "transform": ... }` without double-wrapping.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ComponentMap(pub BTreeMap<String, Component>);

impl ComponentMap {
    pub fn new() -> Self {
        Self(BTreeMap::new())
    }

    pub fn insert(&mut self, comp: Component) -> Option<Component> {
        let key = comp.kind_name().to_string();
        self.0.insert(key, comp)
    }

    pub fn get(&self, key: &str) -> Option<&Component> {
        self.0.get(key)
    }

    pub fn remove(&mut self, key: &str) -> Option<Component> {
        self.0.remove(key)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.0.contains_key(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Component)> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for ComponentMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, &v.inner_value())?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for ComponentMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ComponentMapVisitor;

        impl<'de> Visitor<'de> for ComponentMapVisitor {
            type Value = ComponentMap;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of component names to typed component objects")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> Result<Self::Value, M::Error> {
                let mut out = BTreeMap::new();
                while let Some((key, val)) = access.next_entry::<String, serde_json::Value>()? {
                    let comp = Component::from_key_value(&key, val)
                        .map_err(|e| serde::de::Error::custom(format!("component '{key}': {e}")))?;
                    out.insert(key, comp);
                }
                Ok(ComponentMap(out))
            }
        }

        deserializer.deserialize_map(ComponentMapVisitor)
    }
}

impl JsonSchema for ComponentMap {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("ComponentMap")
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        BTreeMap::<String, Component>::json_schema(generator)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EntityDoc {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub persistent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefab: Option<String>,
    #[serde(default)]
    pub transform: TransformDoc,
    #[serde(default)]
    pub components: ComponentMap,
}

impl EntityDoc {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            parent: None,
            tags: Vec::new(),
            persistent: false,
            layer: None,
            prefab: None,
            transform: TransformDoc::default(),
            components: ComponentMap::new(),
        }
    }

    pub fn with_position(mut self, position: [f32; 3]) -> Self {
        self.transform.position = position;
        self
    }

    pub fn with_component(mut self, component: Component) -> Self {
        self.components.insert(component);
        self
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }
}

/// Canonical `*.scene.json` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SceneDocument {
    pub schema_version: u32,
    pub meta: SceneMeta,
    #[serde(default)]
    pub assets: BTreeMap<String, AssetDecl>,
    #[serde(default)]
    pub entities: Vec<EntityDoc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui: Option<UiDocument>,
}

impl SceneDocument {
    pub fn entity(&self, id: &str) -> Option<&EntityDoc> {
        self.entities.iter().find(|e| e.id == id)
    }

    pub fn entity_mut(&mut self, id: &str) -> Option<&mut EntityDoc> {
        self.entities.iter_mut().find(|e| e.id == id)
    }

    /// Returns the effective simulation tick rate (scene override -> manifest -> default 60 Hz).
    pub fn effective_tick_rate(&self, manifest: Option<&ProjectManifest>) -> u32 {
        self.meta
            .tick_rate
            .or_else(|| manifest.map(|m| m.physics.tick_rate))
            .unwrap_or(crate::manifest::DEFAULT_TICK_RATE)
    }

    /// Returns the effective gravity vector (scene override -> manifest -> space default).
    pub fn effective_gravity(&self, manifest: Option<&ProjectManifest>) -> [f32; 3] {
        self.meta
            .gravity
            .or_else(|| manifest.map(|m| m.physics.gravity))
            .unwrap_or(match self.meta.space {
                SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                SceneSpace::TwoD => [0.0, -18.0, 0.0],
            })
    }

    /// Returns the effective multiplayer configuration (scene override -> manifest).
    pub fn effective_multiplayer<'a>(
        &'a self,
        manifest: Option<&'a ProjectManifest>,
    ) -> Option<&'a MultiplayerConfig> {
        self.meta
            .multiplayer
            .as_ref()
            .or_else(|| manifest.and_then(|m| m.multiplayer.as_ref()))
    }

    /// Canonical pretty JSON serialization with deterministic key ordering.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Parses a `ProjectManifest` strictly (rejects unknown fields and invalid types).
pub fn parse_manifest_json(input: &str) -> Result<ProjectManifest, serde_json::Error> {
    serde_json::from_str(input)
}

/// Parses a `SceneDocument` strictly (rejects unknown fields, unknown components, and invalid types).
pub fn parse_scene_json(input: &str) -> Result<SceneDocument, serde_json::Error> {
    serde_json::from_str(input)
}
