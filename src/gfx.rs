//! GPU backend selection for eframe windows.
//!
//! The monolith supports three renderer paths (see [`crate::probe`]):
//!
//!   1. D3D12 hardware (wgpu, DX12 backends)           — preferred
//!   2. D3D12 WARP software rasterizer (wgpu fallback) — VMs/RDP/no-GPU
//!   3. OpenGL via eframe's glow renderer             — legacy driver stacks
//!
//! Order comes from [`crate::probe::backend_plan`] (auto-detected at startup,
//! or pre-selected by the hotkey watcher via `PDFSEARCH_BACKEND`). Every
//! attempt is appended to the session log (`pdfsearch.log`) so silent exits
//! (the “popup flashes then closes” symptom) leave evidence.

use std::sync::Arc;

use egui::ViewportBuilder;
use egui_wgpu::wgpu;

use crate::probe::{self, Backend};
use crate::warn;

fn options_for(backend: Backend, viewport: ViewportBuilder) -> eframe::NativeOptions {
    let mut opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    match backend {
        Backend::Gl => {
            opts.renderer = eframe::Renderer::Glow;
        }
        Backend::Dx12 | Backend::Warp => {
            opts.renderer = eframe::Renderer::Wgpu;
            let mut instance_descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
            // Only D3D12 — steer clear of the GL/Vulkan ICDs (Intel GL driver
            // crashes in `ig9icd64.dll` on some machines).
            instance_descriptor.backends = wgpu::Backends::DX12;
            let native_adapter_selector: Option<egui_wgpu::NativeAdapterSelectorMethod> =
                if backend == Backend::Warp {
                    Some(Arc::new(
                        |adapters: &[wgpu::Adapter], _surface: Option<&wgpu::Surface<'_>>| {
                            adapters
                                .iter()
                                .find(|a| {
                                    let info = a.get_info();
                                    info.backend == wgpu::Backend::Dx12
                                        && info.device_type == wgpu::DeviceType::Cpu
                                })
                                .cloned()
                                .ok_or_else(|| "no D3D12 WARP adapter found".to_string())
                        },
                    ))
                } else {
                    None
                };
            opts.wgpu_options = egui_wgpu::WgpuConfiguration {
                surface: egui_wgpu::SurfaceConfig::LOW_LATENCY,
                wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
                    instance_descriptor,
                    display_handle: None,
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    native_adapter_selector,
                    device_descriptor: Arc::new(|_| wgpu::DeviceDescriptor::default()),
                }),
                on_surface_status: Arc::new(|_| egui_wgpu::SurfaceErrorAction::RecreateSurface),
            };
        }
    }
    opts
}

/// Run an eframe app, trying the probed backends in order.
#[allow(clippy::type_complexity)]
pub fn run_native(
    app_name: &str,
    viewport: ViewportBuilder,
    app_creator: impl Fn(
        &eframe::CreationContext,
    ) -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>>
    + 'static,
) -> anyhow::Result<()> {
    let plan = probe::backend_plan();
    let mut last_err: Option<String> = None;
    for backend in plan {
        let name = backend.as_str();
        let options = options_for(backend, viewport.clone());
        eprintln!("[gfx] starting backend {name} …");
        warn::append_error_log(&format!("gpu: attempting backend {name}"));
        match eframe::run_native(app_name, options, Box::new(|cc| app_creator(cc))) {
            Ok(()) => {
                warn::append_error_log(&format!("gpu: backend {name} initialized ok"));
                return Ok(());
            }
            Err(e) => {
                last_err = Some(e.to_string());
                eprintln!("[gfx] backend {name} failed: {e}");
                warn::append_error_log(&format!("gpu: backend {name} failed: {e}"));
            }
        }
    }
    let detail = last_err.as_deref().unwrap_or("no backend attempted");
    warn::append_error_log(&format!("gpu: all backends failed to start ({detail})"));
    anyhow::bail!("all GPU backends failed to start: {detail}")
}
