//! GPU/system capability probing shared by the monolith (`pdfsearch.exe`).
//!
//! Probing inspects the *host environment* (not the bundle), so it works the
//! same from anywhere the exes are copied. The hotkey watcher runs a slim
//! copy of the same checks before spawning the monolith and passes its choice
//! through `PDFSEARCH_BACKEND`; this module re-validates and drives the actual
//! backend chain in `gfx.rs`.
//!
//! Windows FFI here is hand-rolled because `windows-sys` does not ship
//! D3D12/DXGI modules. Every probe step is best-effort and never panics.

use std::ffi::c_void;
use std::sync::OnceLock;

/// Renderer backends the UI can run on, in decreasing preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// D3D12 hardware adapter (wgpu).
    Dx12,
    /// D3D12 WARP software rasterizer (wgpu fallback adapter).
    Warp,
    /// OpenGL via eframe's glow renderer.
    Gl,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Dx12 => "dx12",
            Backend::Warp => "warp",
            Backend::Gl => "gl",
        }
    }

    /// Parse `PDFSEARCH_BACKEND` values; `None` for unset/invalid/“auto”.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "dx12" => Some(Backend::Dx12),
            "warp" => Some(Backend::Warp),
            "gl" => Some(Backend::Gl),
            _ => None,
        }
    }
}

/// Snapshot of what the host can do, gathered once per process.
#[derive(Debug, Clone)]
pub struct CapabilityReport {
    /// `d3d12.dll` loaded and `D3D12CreateDevice` resolved.
    pub d3d12_runtime: bool,
    /// A D3D12 device was created on a non-software DXGI adapter.
    pub dx12_hardware: bool,
    /// A D3D12 device was created on the WARP software adapter.
    pub dx12_warp: bool,
    /// `opengl32.dll` present (weak signal; real context creation happens in
    /// eframe and is verified by the backend attempt itself).
    pub opengl_runtime: bool,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
}

// ---------------------------------------------------------------------------
// Hand-rolled FFI (kernel32 / dxgi / d3d12)
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

// Verified against the official DirectX-Headers `d3d12.h`
// (`DEFINE_GUID(IID_ID3D12Device, 0x189819f1, 0x1db6, 0x4b57, 0xbe,
//  0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7)`).
const IID_ID3D12DEVICE: Guid = Guid {
    data1: 0x1898_19f1,
    data2: 0x1db6,
    data3: 0x4b57,
    data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
};

const IID_IDXGIFACTORY1: Guid = Guid {
    data1: 0x770a_ae78,
    data2: 0xf26f,
    data3: 0x4dba,
    data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
};

const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 0x2;
const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;

type HRESULT = i32;
type D3D12CreateDeviceFn =
    unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> HRESULT;
type CreateDXGIFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> HRESULT;
type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT;
type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DXGI_ADAPTER_DESC1) -> HRESULT;
type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;

#[repr(C)]
#[derive(Clone, Copy)]
struct LUID {
    low_part: u32,
    high_part: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DXGI_ADAPTER_DESC1 {
    description: [u16; 128],
    vendor_id: u32,
    device_id: u32,
    sub_sys_id: u32,
    revision: u32,
    dedicated_video_memory: usize,
    dedicated_system_memory: usize,
    shared_system_memory: usize,
    adapter_luid: LUID,
    flags: u32,
}

unsafe extern "system" {
    fn LoadLibraryW(lp_file_name: *const u16) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    fn FreeLibrary(h_module: *mut c_void) -> i32;
}

/// Resolve an exported function. The DLL is intentionally kept loaded for the
/// process lifetime (tiny, harmless leak) so later backend attempts in
/// `gfx.rs` never race an unload.
fn get_proc(dll: &str, symbol: &[u8]) -> Option<*mut c_void> {
    unsafe {
        let wide_name: Vec<u16> = dll.encode_utf16().chain(std::iter::once(0)).collect();
        let h = LoadLibraryW(wide_name.as_ptr());
        if h.is_null() {
            return None;
        }
        let p = GetProcAddress(h, symbol.as_ptr());
        if p.is_null() {
            let _ = FreeLibrary(h);
            return None;
        }
        Some(p)
    }
}

fn load_d3d12_create_device(log: &mut Vec<String>) -> Option<D3D12CreateDeviceFn> {
    let p = get_proc("d3d12.dll", b"D3D12CreateDevice\0");
    match p {
        Some(p) => Some(unsafe { std::mem::transmute::<*mut c_void, D3D12CreateDeviceFn>(p) }),
        None => {
            log.push("d3d12.dll missing (no D3D12CreateDevice export)".to_string());
            None
        }
    }
}

/// Attempt to create a D3D12 device on `adapter` (NULL = default/automatic).
/// Returns `(created, hr)`.
fn d3d12_create_device(adapter: *mut c_void, create: D3D12CreateDeviceFn) -> (bool, i32) {
    unsafe {
        let mut device: *mut c_void = std::ptr::null_mut();
        let hr = create(
            adapter,
            D3D_FEATURE_LEVEL_11_0,
            &IID_ID3D12DEVICE,
            &mut device,
        );
        let ok = hr >= 0 && !device.is_null();
        if ok {
            let vtable = *(device as *const *const usize);
            let release: ReleaseFn = std::mem::transmute(*vtable.add(2));
            let _ = release(device);
        }
        (ok, hr)
    }
}
/// Enumerate DXGI adapters and classify hardware vs WARP D3D12 support.
/// Every step logs its `HRESULT` so `--probe --verbose` can pinpoint why a
/// backend family is unavailable on a given machine.
fn probe_dxgi_adapters(create: D3D12CreateDeviceFn, log: &mut Vec<String>) -> (bool, bool) {
    unsafe {
        let Some(create_factory) = (|| {
            let p = get_proc("dxgi.dll", b"CreateDXGIFactory1\0")?;
            Some(std::mem::transmute::<*mut c_void, CreateDXGIFactory1Fn>(p))
        })() else {
            log.push("dxgi.dll missing (no CreateDXGIFactory1 export)".to_string());
            return (false, false);
        };
        let mut factory: *mut c_void = std::ptr::null_mut();
        let factory_hr = create_factory(&IID_IDXGIFACTORY1, &mut factory);
        log.push(format!("dxgi CreateDXGIFactory1 hr=0x{factory_hr:08X}"));
        if factory_hr < 0 || factory.is_null() {
            return (false, false);
        }
        let factory_vtable = *(factory as *const *const usize);
        // IDXGIFactory1 vtable: QI(0) AddRef(1) Release(2) SetPrivateData(3)
        // SetPrivateDataInterface(4) GetPrivateData(5) GetParent(6)
        // EnumAdapters(7) MakeWindowAssociation(8) GetWindowAssociation(9)
        // CreateSwapChain(10) CreateSwapChainForHwnd(11)
        // CreateSwapChainForCoreWindow(12) CreateSwapChainForComposition(13)
        // GetCreationFlags(14) EnumAdapters1(15) IsCurrent(16).
        let enum_adapters: EnumAdapters1Fn = std::mem::transmute(*factory_vtable.add(15));
        let factory_release: ReleaseFn = std::mem::transmute(*factory_vtable.add(2));

        let mut hardware = false;
        let mut warp = false;
        let mut index = 0u32;
        while !(hardware && warp) {
            let mut adapter: *mut c_void = std::ptr::null_mut();
            let enum_hr = enum_adapters(factory, index, &mut adapter);
            if enum_hr < 0 || adapter.is_null() {
                if index == 0 {
                    log.push(format!("dxgi EnumAdapters1(0) hr=0x{enum_hr:08X}"));
                }
                break;
            }
            let adapter_vtable = *(adapter as *const *const usize);
            let get_desc1: GetDesc1Fn = std::mem::transmute(*adapter_vtable.add(10));
            let adapter_release: ReleaseFn = std::mem::transmute(*adapter_vtable.add(2));
            let mut desc: DXGI_ADAPTER_DESC1 = std::mem::zeroed();
            let desc_hr = get_desc1(adapter, &mut desc);
            if desc_hr >= 0 {
                let software = desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE != 0;
                let (ok, dev_hr) = d3d12_create_device(adapter, create);
                let kind = if software { "warp" } else { "hardware" };
                if ok {
                    log.push(format!("D3D12CreateDevice(adapter {index}, {kind}) ok"));
                } else {
                    log.push(format!(
                        "D3D12CreateDevice(adapter {index}, {kind}) hr=0x{dev_hr:08X}"
                    ));
                }
                if ok {
                    if software {
                        warp = true;
                    } else {
                        hardware = true;
                    }
                }
            } else {
                log.push(format!("dxgi GetDesc1(adapter {index}) hr=0x{desc_hr:08X}"));
            }
            let _ = adapter_release(adapter);
            index += 1;
        }
        let _ = factory_release(factory);
        (hardware, warp)
    }
}

/// Physical/available RAM in GiB (0.0 when unavailable).
fn memory_gb() -> (f64, f64) {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            return (m.ullTotalPhys as f64 / 1e9, m.ullAvailPhys as f64 / 1e9);
        }
    }
    (0.0, 0.0)
}

/// `opengl32.dll` presence (a weak signal; real support is verified when
/// eframe actually creates a GL context).
fn opengl_runtime() -> bool {
    #[cfg(windows)]
    unsafe {
        let name: Vec<u16> = "opengl32.dll"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let h = LoadLibraryW(name.as_ptr());
        let present = !h.is_null();
        if present {
            let _ = FreeLibrary(h);
        }
        return present;
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Probe the host's GPU/rendering capabilities (cheap; runs once per process).
pub fn detect() -> CapabilityReport {
    detect_with_log().0
}

/// Like [`detect`], but also returns a per-step diagnostic log (HRESULTs,
/// adapter classification) for `pdfsearch.exe --probe --verbose`.
pub fn detect_with_log() -> (CapabilityReport, Vec<String>) {
    let mut log = Vec::new();
    let (total, avail) = memory_gb();
    log.push(format!(
        "ram total={total:.1} GiB, available={avail:.1} GiB"
    ));
    let (d3d12_runtime, dx12_hardware, dx12_warp) = match load_d3d12_create_device(&mut log) {
        Some(create) => {
            let (null_ok, null_hr) = d3d12_create_device(std::ptr::null_mut(), create);
            log.push(format!(
                "D3D12CreateDevice(NULL) hr=0x{null_hr:08X} ok={null_ok}"
            ));
            let (hw, w) = probe_dxgi_adapters(create, &mut log);
            (true, hw, w || (null_ok && !hw))
        }
        None => (false, false, false),
    };
    if opengl_runtime() {
        log.push("opengl32.dll present".to_string());
    } else {
        log.push("opengl32.dll absent".to_string());
    }
    (
        CapabilityReport {
            d3d12_runtime,
            dx12_hardware,
            dx12_warp,
            opengl_runtime: opengl_runtime(),
            total_ram_gb: total,
            available_ram_gb: avail,
        },
        log,
    )
}

fn cached_report() -> &'static CapabilityReport {
    static REPORT: OnceLock<CapabilityReport> = OnceLock::new();
    REPORT.get_or_init(detect)
}

/// Best backend for this host, by preference order; `None` if nothing usable
/// was detected (the caller then tries everything anyway).
pub fn recommended_backend(report: &CapabilityReport) -> Option<Backend> {
    if report.dx12_hardware {
        Some(Backend::Dx12)
    } else if report.dx12_warp {
        Some(Backend::Warp)
    } else if report.opengl_runtime {
        Some(Backend::Gl)
    } else {
        None
    }
}

/// The ordered list of backends `gfx.rs` should attempt. An explicit
/// `PDFSEARCH_BACKEND` env var pins a single backend (watcher auto-detect or
/// user override); otherwise the probed chain is used, with a last-resort
/// full chain when detection found nothing.
pub fn backend_plan() -> Vec<Backend> {
    if let Ok(v) = std::env::var("PDFSEARCH_BACKEND") {
        if let Some(b) = Backend::parse(&v) {
            return vec![b];
        }
    }
    let report = cached_report();
    let mut plan = Vec::new();
    if report.dx12_hardware {
        plan.push(Backend::Dx12);
    }
    if report.dx12_warp {
        plan.push(Backend::Warp);
    }
    if report.opengl_runtime {
        plan.push(Backend::Gl);
    }
    if plan.is_empty() {
        // Detection failed or the environment is opaque: try everything in
        // the most stable order, logging each failure in `gfx.rs`.
        plan = vec![Backend::Dx12, Backend::Warp, Backend::Gl];
    }
    plan
}
/// Human-readable report for `pdfsearch.exe --probe` and diagnostics.
pub fn report_text(report: &CapabilityReport) -> String {
    format!(
        "GPU capability report\n\
         d3d12 runtime:   {}\n\
         dx12 hardware:   {}\n\
         dx12 warp:       {}\n\
         opengl runtime:  {}\n\
         ram total:       {:.1} GiB\n\
         ram available:   {:.1} GiB\n",
        report.d3d12_runtime,
        report.dx12_hardware,
        report.dx12_warp,
        report.opengl_runtime,
        report.total_ram_gb,
        report.available_ram_gb,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_backend_env_values() {
        assert_eq!(Backend::parse("dx12"), Some(Backend::Dx12));
        assert_eq!(Backend::parse(" WARP "), Some(Backend::Warp));
        assert_eq!(Backend::parse("GL"), Some(Backend::Gl));
        assert_eq!(Backend::parse("auto"), None);
        assert_eq!(Backend::parse("nonsense"), None);
        assert_eq!(Backend::parse(""), None);
    }

    #[test]
    fn recommended_priority_prefers_hardware() {
        let r = CapabilityReport {
            d3d12_runtime: true,
            dx12_hardware: true,
            dx12_warp: true,
            opengl_runtime: true,
            total_ram_gb: 16.0,
            available_ram_gb: 8.0,
        };
        assert_eq!(recommended_backend(&r), Some(Backend::Dx12));
        let r2 = CapabilityReport {
            dx12_hardware: false,
            ..r
        };
        assert_eq!(recommended_backend(&r2), Some(Backend::Warp));
        let r3 = CapabilityReport {
            dx12_hardware: false,
            dx12_warp: false,
            ..r
        };
        assert_eq!(recommended_backend(&r3), Some(Backend::Gl));
    }

    #[test]
    fn report_text_is_printable() {
        let r = CapabilityReport {
            d3d12_runtime: false,
            dx12_hardware: false,
            dx12_warp: false,
            opengl_runtime: true,
            total_ram_gb: 8.0,
            available_ram_gb: 4.0,
        };
        let text = report_text(&r);
        assert!(text.contains("opengl runtime:  true"));
        assert!(text.contains("8.0 GiB"));
    }
}
