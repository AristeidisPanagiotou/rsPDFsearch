//! GPU backend selection for eframe windows.
//!
//! On some machines the default wgpu backend (Vulkan/GL) crashes inside the
//! vendor driver at window creation (observed: `ig9icd64.dll` access violation
//! on Intel GL). We therefore try D3D12 first (the most stable path on
//! Windows), then fall back to eframe's default configuration.
//!
//! The fallback chain is best-effort: a native driver crash cannot be caught,
//! but using DX12 avoids the offending code path entirely on affected systems.

use std::sync::Arc;

use egui::ViewportBuilder;
use egui_wgpu::wgpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPref {
    Dx12,
    Default,
}

fn options_for(pref: BackendPref, viewport: ViewportBuilder) -> eframe::NativeOptions {
    let mut opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    if pref == BackendPref::Dx12 {
        opts.renderer = eframe::Renderer::Wgpu;
        let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        // Only D3D12 — steer clear of the GL/Vulkan ICDs (Intel GL driver
        // crashes in `ig9icd64.dll` on some machines).
        instance_descriptor.backends = wgpu::Backends::DX12;
        opts.wgpu_options = egui_wgpu::WgpuConfiguration {
            surface: egui_wgpu::SurfaceConfig::LOW_LATENCY,
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
                instance_descriptor,
                display_handle: None,
                power_preference: wgpu::PowerPreference::HighPerformance,
                native_adapter_selector: None,
                device_descriptor: Arc::new(|_| wgpu::DeviceDescriptor::default()),
            }),
            on_surface_status: Arc::new(|_| egui_wgpu::SurfaceErrorAction::RecreateSurface),
        };
    }
    opts
}

/// Run an eframe app, trying the configured backends in order.
#[allow(clippy::type_complexity)]
pub fn run_native(
    app_name: &str,
    viewport: ViewportBuilder,
    app_creator: impl Fn(
        &eframe::CreationContext,
    ) -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>>
    + 'static,
) -> anyhow::Result<()> {
    for pref in [BackendPref::Dx12, BackendPref::Default] {
        let options = options_for(pref, viewport.clone());
        eprintln!("[gfx] starting backend {pref:?} …");
        match eframe::run_native(app_name, options, Box::new(|cc| app_creator(cc))) {
            Ok(()) => return Ok(()),
            Err(e) => eprintln!("[gfx] backend {pref:?} failed: {e}"),
        }
    }
    anyhow::bail!("all GPU backends failed to start")
}
