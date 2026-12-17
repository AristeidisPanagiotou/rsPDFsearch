//! Lightweight host diagnostics for `pdfsearch.exe --probe`.
//!
//! The UI renders on the CPU through cpui, so there is no GPU adapter, GL ICD
//! or WARP fallback to detect. Only RAM and the already-loaded DLL/driver
//! census remain, for Defender/SmartScreen troubleshooting.

use std::sync::OnceLock;

/// Snapshot of host facts worth logging at startup.
#[derive(Debug, Clone)]
pub struct CapabilityReport {
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
}

/// Read RAM once and return a short detail log.
pub fn detect_with_log() -> (CapabilityReport, Vec<String>) {
    static REPORT: OnceLock<CapabilityReport> = OnceLock::new();
    let report = REPORT.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{
                GlobalMemoryStatusEx, MEMORYSTATUSEX,
            };
            let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            // SAFETY: a correctly initialised MEMORYSTATUSEX is the API contract.
            if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
                return CapabilityReport {
                    total_ram_gb: status.ullTotalPhys as f64 / 1e9,
                    available_ram_gb: status.ullAvailPhys as f64 / 1e9,
                };
            }
        }
        CapabilityReport {
            total_ram_gb: 0.0,
            available_ram_gb: 0.0,
        }
    });
    let detail = vec![
        "renderer: CPU (cpui) — no GPU API required".to_string(),
        format!("ram total: {:.1} GiB", report.total_ram_gb),
        format!("ram available: {:.1} GiB", report.available_ram_gb),
    ];
    (report.clone(), detail)
}

/// Human-readable report printed by `--probe`.
pub fn report_text(report: &CapabilityReport) -> String {
    format!(
        "PDF Search capability report\n\
         renderer:        CPU (cpui), no GPU driver needed\n\
         ram total:       {:.1} GiB\n\
         ram available:   {:.1} GiB\n",
        report.total_ram_gb, report.available_ram_gb,
    )
}

/// Enumerate user-mode modules loaded into this process whose image path lies
/// outside the Windows directory (ONNX Runtime, pdfium, MinGW runtime, …).
pub fn loaded_nonmicrosoft_modules() -> Vec<String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW,
            TH32CS_SNAPMODULE,
        };
        let mut out: Vec<String> = Vec::new();
        // SAFETY: Toolhelp snapshot handles are process-wide; we close ours.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return out;
            }
            let mut module: MODULEENTRY32W = std::mem::zeroed();
            module.dwSize = std::mem::size_of::<MODULEENTRY32W>() as u32;
            if Module32FirstW(snapshot, &mut module) != 0 {
                loop {
                    let wide = &module.szExePath[..];
                    let end = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
                    let path = String::from_utf16_lossy(&wide[..end]);
                    if !path.is_empty() && !path.to_ascii_lowercase().contains("\\windows\\") {
                        out.push(path);
                    }
                    if Module32NextW(snapshot, &mut module) == 0 {
                        break;
                    }
                }
            }
            let _ = CloseHandle(snapshot);
        }
        out.sort();
        out.dedup();
        out
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Enumerate loaded kernel drivers (`.sys` image base names). A
/// Defender/Memory-Integrity "unsigned driver" notice names one of these.
pub fn loaded_kernel_drivers() -> Vec<String> {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use windows_sys::Win32::System::ProcessStatus::{
            EnumDeviceDrivers, GetDeviceDriverBaseNameW,
        };
        let mut names: Vec<String> = Vec::new();
        // SAFETY: EnumDeviceDrivers only fills caller-owned buffers.
        unsafe {
            let mut needed: u32 = 0;
            if EnumDeviceDrivers(std::ptr::null_mut(), 0, &mut needed) == 0 || needed == 0 {
                return names;
            }
            let count = needed as usize / std::mem::size_of::<*mut c_void>();
            let mut bases: Vec<*mut c_void> = vec![std::ptr::null_mut(); count];
            if EnumDeviceDrivers(bases.as_mut_ptr(), needed, &mut needed) == 0 {
                return names;
            }
            for base in &bases {
                if base.is_null() {
                    continue;
                }
                let mut buffer = [0u16; 128];
                let len = GetDeviceDriverBaseNameW(*base, buffer.as_mut_ptr(), buffer.len() as u32);
                if len > 0 && (len as usize) < buffer.len() {
                    names.push(String::from_utf16_lossy(&buffer[..len as usize]));
                }
            }
        }
        names.sort();
        names.dedup();
        names
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_mentions_cpu_renderer() {
        let report = CapabilityReport {
            total_ram_gb: 16.0,
            available_ram_gb: 8.0,
        };
        let text = report_text(&report);
        assert!(text.contains("CPU (cpui)"));
        assert!(text.contains("16.0 GiB"));
    }
}
