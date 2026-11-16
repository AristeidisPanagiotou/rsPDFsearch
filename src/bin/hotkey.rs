//! Minimal-RAM global hotkey watcher for PDF Search (monolith architecture).
//!
//! Only std + raw Win32 FFI (no eframe, wgpu, model, or window): ~1-2 MB.
//! `Ctrl+Alt+P` toggles the monolith popup (`pdfsearch.exe`): spawns it if it
//! is not running, otherwise signals show/hide via a named event. `Ctrl+Alt+
//! Shift+P` quits: signals the monolith, waits up to 3 s (killing it if
//! needed), then exits this watcher.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
// FFI type aliases intentionally mirror the Win32 SDK names (LRESULT, WPARAM,
// MSG, ...) for greppability; suppress the acronym lint for this file.
#![allow(clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const WH_KEYBOARD_LL: i32 = 13;
const HC_ACTION: i32 = 0;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_SYSKEYDOWN: u32 = 0x0104;
const WM_SYSKEYUP: u32 = 0x0105;
const WM_APP_TOGGLE: u32 = 0x8000 + 1;
const WM_APP_QUIT: u32 = 0x8000 + 2;

const ERROR_ALREADY_EXISTS: u32 = 183;
const SYNCHRONIZE: u32 = 0x0010_0000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const LIB_D3D12: &str = "d3d12.dll";
const LIB_OPENGL32: &str = "opengl32.dll";
// Verified against the official DirectX-Headers `d3d12.h`
// (`DEFINE_GUID(IID_ID3D12Device, 0x189819f1, 0x1db6, 0x4b57, 0xbe,
//  0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7)`).
const IID_ID3D12DEVICE: Guid = Guid {
    data1: 0x1898_19f1,
    data2: 0x1db6,
    data3: 0x4b57,
    data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
};
const D3D_FEATURE_LEVEL_11_0: u32 = 0xb000;

const VK_CONTROL: u32 = 0x11;
const VK_LCONTROL: u32 = 0xA2;
const VK_RCONTROL: u32 = 0xA3;
const VK_MENU: u32 = 0x12;
const VK_LMENU: u32 = 0xA4;
const VK_RMENU: u32 = 0xA5;
const VK_SHIFT: u32 = 0x10;
const VK_LSHIFT: u32 = 0xA0;
const VK_RSHIFT: u32 = 0xA1;
const VK_P: u32 = 0x50;

const B_CTRL: u8 = 1 << 0;
const B_ALT: u8 = 1 << 1;
const B_SHIFT: u8 = 1 << 2;

type HHOOK = isize;
type HMODULE = *mut c_void;
type LRESULT = isize;
type WPARAM = usize;
type LPARAM = isize;
type HOOKPROC = Option<unsafe extern "system" fn(i32, WPARAM, LPARAM) -> LRESULT>;
type D3D12CreateDeviceFn =
    unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;

#[repr(C)]
struct KBDLLHOOKSTRUCT {
    vk_code: u32,
    scan_code: u32,
    flags: u32,
    time: u32,
    dw_extra_info: usize,
}

#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MEMORYSTATUSEX {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[repr(C)]
struct POINT {
    x: i32,
    y: i32,
}

#[repr(C)]
struct MSG {
    hwnd: *mut c_void,
    message: u32,
    w_param: WPARAM,
    l_param: LPARAM,
    time: u32,
    pt: POINT,
}

unsafe extern "system" {
    fn SetWindowsHookExW(id_hook: i32, lpfn: HOOKPROC, h_mod: HMODULE, dw_thread_id: u32) -> HHOOK;
    fn CallNextHookEx(h_hook: HHOOK, n_code: i32, w_param: WPARAM, l_param: LPARAM) -> LRESULT;
    fn GetModuleHandleW(lp_module_name: *const u16) -> HMODULE;
    fn GetMessageW(
        lp_msg: *mut MSG,
        h_wnd: *mut c_void,
        w_msg_filter_min: u32,
        w_msg_filter_max: u32,
    ) -> i32;
    fn TranslateMessage(lp_msg: *const MSG) -> i32;
    fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
    fn UnhookWindowsHookEx(h_hook: HHOOK) -> i32;
    fn PostThreadMessageW(id_thread: u32, msg: u32, w_param: WPARAM, l_param: LPARAM) -> i32;
    fn GetCurrentThreadId() -> u32;
    fn OpenMutexW(
        dw_desired_access: u32,
        b_inherit_handle: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn CreateMutexW(
        lp_mutex_attributes: *mut c_void,
        b_initial_owner: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn CreateEventW(
        lp_event_attributes: *mut c_void,
        b_manual_reset: i32,
        b_initial_state: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn SetEvent(h_event: *mut c_void) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn GetLastError() -> u32;
    fn LoadLibraryW(lp_file_name: *const u16) -> HMODULE;
    fn GetProcAddress(h_module: HMODULE, lp_proc_name: *const u8) -> *mut c_void;
    fn FreeLibrary(h_module: HMODULE) -> i32;
    fn GlobalMemoryStatusEx(lp_buffer: *mut MEMORYSTATUSEX) -> i32;
}

static MODS_DOWN: AtomicU8 = AtomicU8::new(0);
static LAST_KEY_DOWN: AtomicBool = AtomicBool::new(false);
static TOGGLE_EVENT: OnceLock<EventHandle> = OnceLock::new();
static QUIT_EVENT: OnceLock<EventHandle> = OnceLock::new();
static MONOLITH_CHILD: Mutex<Option<Child>> = Mutex::new(None);

struct EventHandle(*mut c_void);

// SAFETY: kernel object handles are process-wide indices; EventHandle owns the
// handle and closes it exactly once on Drop. SetEvent/CloseHandle are
// thread-safe, and we only use it from the pump thread anyway.
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

impl Drop for EventHandle {
    fn drop(&mut self) {
        // SAFETY: closing a handle we own and never closed before.
        unsafe {
            CloseHandle(self.0);
        }
    }
}

fn mod_bit(vk: u32) -> Option<u8> {
    match vk {
        VK_CONTROL | VK_LCONTROL | VK_RCONTROL => Some(B_CTRL),
        VK_MENU | VK_LMENU | VK_RMENU => Some(B_ALT),
        VK_SHIFT | VK_LSHIFT | VK_RSHIFT => Some(B_SHIFT),
        _ => None,
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Monolith single-instance mutex (claimed by `pdfsearch.exe` for its whole
/// lifetime). Used to detect whether the monolith is already running.
const MONOLITH_MUTEX_NAME: &str = r"Local\PDFSearchPopUpRunning";
const WATCHER_MUTEX_NAME: &str = r"Local\PDFSearchHotkeyRunning";
const EVENT_NAME: &str = r"Local\PDFSearchPopUpToggle";
const QUIT_EVENT_NAME: &str = r"Local\PDFSearchPopUpQuit";

/// Hook callback: only tracks modifier/key state and posts a small message to
/// this thread's queue; all real work happens in the pump.
unsafe extern "system" fn ll_keyboard_proc(
    n_code: i32,
    w_param: WPARAM,
    l_param: LPARAM,
) -> LRESULT {
    if n_code == HC_ACTION {
        let kb = unsafe { &*(l_param as *const KBDLLHOOKSTRUCT) };
        let vk = kb.vk_code;
        if let Some(bit) = mod_bit(vk) {
            let down = w_param == WM_KEYDOWN as usize || w_param == WM_SYSKEYDOWN as usize;
            let up = w_param == WM_KEYUP as usize || w_param == WM_SYSKEYUP as usize;
            if down {
                MODS_DOWN.fetch_or(bit, Ordering::Relaxed);
            } else if up {
                MODS_DOWN.fetch_and(!bit, Ordering::Relaxed);
            }
        }
        if vk == VK_P {
            let down = w_param == WM_KEYDOWN as usize || w_param == WM_SYSKEYDOWN as usize;
            if down && !LAST_KEY_DOWN.swap(true, Ordering::Relaxed) {
                let mods = MODS_DOWN.load(Ordering::Relaxed);
                let ctrl_alt = mods & (B_CTRL | B_ALT) == B_CTRL | B_ALT;
                if ctrl_alt {
                    let msg = if mods & B_SHIFT != 0 {
                        WM_APP_QUIT
                    } else {
                        WM_APP_TOGGLE
                    };
                    // SAFETY: posting to our own thread queue with an app-defined
                    // message id never fails; errors are ignored.
                    unsafe {
                        PostThreadMessageW(GetCurrentThreadId(), msg, 0, 0);
                    }
                }
            } else if (w_param == WM_KEYUP as usize || w_param == WM_SYSKEYUP as usize)
                && vk == VK_P
            {
                LAST_KEY_DOWN.store(false, Ordering::Relaxed);
            }
        }
    }
    // SAFETY: CallNextHookEx is safe with a global hook; the hook handle is
    // stored by the pump and valid for the full hook lifetime.
    unsafe { CallNextHookEx(0, n_code, w_param, l_param) }
}

/// Detect the renderer family this machine can plausibly run, before the
/// monolith (with its ~870 MB model load) is ever started. Returns
/// `Some("dx12")` when a D3D12 device can be created (hardware or WARP),
/// `Some("gl")` when only OpenGL is present, else `None`. The monolith
/// refines within a family (HW vs WARP) and falls back further if it fails.
fn detect_backend() -> Option<&'static str> {
    unsafe {
        let dll = wide(LIB_D3D12);
        let h = LoadLibraryW(dll.as_ptr());
        if h.is_null() {
            let gl = wide(LIB_OPENGL32);
            return (!LoadLibraryW(gl.as_ptr()).is_null()).then_some("gl");
        }
        let proc = GetProcAddress(h, b"D3D12CreateDevice\0".as_ptr());
        if proc.is_null() {
            FreeLibrary(h);
            return None;
        }
        let create: D3D12CreateDeviceFn = std::mem::transmute(proc);
        let mut device: *mut c_void = std::ptr::null_mut();
        let hr = create(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_11_0,
            &IID_ID3D12DEVICE,
            &mut device,
        );
        if !device.is_null() {
            let vtable = *(device as *const *const usize);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtable.add(2));
            let _ = release(device);
        }
        FreeLibrary(h);
        if hr >= 0 { Some("dx12") } else { None }
    }
}

/// Available RAM in GiB (0.0 when the API call fails).
fn memory_avail_gb() -> f64 {
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dw_length = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            m.ull_avail_phys as f64 / 1e9
        } else {
            0.0
        }
    }
}

/// Brief human-readable summary of the watcher's pre-spawn probe. Passed to
/// the monolith via `PDFSEARCH_PROBE_SUMMARY` so it lands in `pdfsearch.log`
/// even though the watcher itself never writes the log.
fn probe_summary() -> String {
    format!(
        "backend={}, ram_avail_gb={:.1}",
        detect_backend().unwrap_or("none"),
        memory_avail_gb()
    )
}

/// Start the monolith (`pdfsearch.exe`) in show-on-start mode and remember the
/// child handle so quit can wait for / force-terminate it.
fn spawn_monolith() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let Some(dir) = exe.parent() else {
        return Err("no parent dir for current exe".to_string());
    };
    let monolith = dir.join("pdfsearch.exe");
    if !monolith.is_file() {
        return Err(format!("monolith binary missing at {}", monolith.display()));
    }
    let mut cmd = Command::new(monolith);
    cmd.env("PDFSEARCH_SHOW_ON_START", "1");
    // Pre-select the GPU backend so the popup starts on the right renderer
    // immediately. An explicit user/env setting always wins over our probe.
    if std::env::var_os("PDFSEARCH_BACKEND").is_none() {
        if let Some(backend) = detect_backend() {
            cmd.env("PDFSEARCH_BACKEND", backend);
        }
    }
    cmd.env("PDFSEARCH_PROBE_SUMMARY", probe_summary());
    #[cfg(windows)]
    {
        // No console window for the monolith: it is a GUI process.
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    match cmd.spawn() {
        Ok(child) => {
            *MONOLITH_CHILD.lock().expect("monolith child lock") = Some(child);
            Ok(())
        }
        Err(e) => Err(format!("spawn monolith: {e}")),
    }
}

/// Is the monolith process already running (it holds its single-instance
/// mutex for its whole lifetime)?
fn monolith_running() -> bool {
    // SAFETY: OpenMutexW with a valid wide string; the handle is closed
    // immediately after the probe.
    unsafe {
        let h = OpenMutexW(SYNCHRONIZE, 0, wide(MONOLITH_MUTEX_NAME).as_ptr());
        if h.is_null() {
            return false;
        }
        CloseHandle(h);
        true
    }
}

/// Ctrl+Alt+P pressed: show/hide the monolith popup. If the monolith is not
/// running, spawn it (it opens visible on first start).
fn handle_toggle() {
    if monolith_running() {
        if let Some(ev) = TOGGLE_EVENT.get() {
            // SAFETY: ev.0 is a valid open event handle owned by EventHandle.
            unsafe { SetEvent(ev.0) };
        } else {
            eprintln!("[watcher] toggle event missing");
        }
        return;
    }
    match spawn_monolith() {
        Ok(()) => {}
        Err(e) => eprintln!("[watcher] {e}"),
    }
}

/// Single-instance guard for the watcher itself: if another watcher is already
/// running, exit immediately (the existing one keeps the hotkey).
fn claim_watcher_instance() -> bool {
    let name = wide(WATCHER_MUTEX_NAME);
    unsafe {
        let h = CreateMutexW(std::ptr::null_mut(), 1, name.as_ptr());
        if h.is_null() || GetLastError() == ERROR_ALREADY_EXISTS {
            if !h.is_null() {
                CloseHandle(h);
            }
            false
        } else {
            true
        }
    }
}

/// Create the named events the monolith listens to. Must run before the first
/// toggle, and before any monolith could be spawned.
fn register_events() {
    let toggle = wide(EVENT_NAME);
    let quit = wide(QUIT_EVENT_NAME);
    unsafe {
        let th = CreateEventW(std::ptr::null_mut(), 0, 0, toggle.as_ptr());
        let qh = CreateEventW(std::ptr::null_mut(), 0, 0, quit.as_ptr());
        if !th.is_null() {
            TOGGLE_EVENT.set(EventHandle(th)).ok();
        }
        if !qh.is_null() {
            QUIT_EVENT.set(EventHandle(qh)).ok();
        }
    }
}

/// Ctrl+Alt+Shift+P: signal the monolith to quit, then wait up to 3 s for it
/// to exit (if we spawned it) and force-terminate it if it does not.
fn shutdown_monolith() {
    if let Some(q) = QUIT_EVENT.get() {
        // SAFETY: q.0 is a valid open event handle owned by EventHandle.
        unsafe { SetEvent(q.0) };
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let mut guard = MONOLITH_CHILD.lock().expect("monolith child lock");
        match guard.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(Some(_)) => {
                    *guard = None;
                    return;
                }
                Ok(None) => {}
                Err(_) => {
                    *guard = None;
                    return;
                }
            },
            None => return, // not our child; we already signaled it
        }
        drop(guard);
        if std::time::Instant::now() >= deadline {
            if let Some(mut child) = MONOLITH_CHILD.lock().expect("monolith child lock").take() {
                let _ = child.kill();
            }
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

fn main() {
    // Single instance: only one watcher may own the keyboard hook. A second
    // launch is a no-op that exits silently.
    if !claim_watcher_instance() {
        return;
    }
    // Create the named events before anything can signal them.
    register_events();

    // Install the global low-level keyboard hook on this thread.
    // SAFETY: GetModuleHandleW(null) is the module handle of this exe;
    // SetWindowsHookExW with thread id 0 hooks all threads on the desktop.
    let hook = unsafe {
        SetWindowsHookExW(
            WH_KEYBOARD_LL,
            Some(ll_keyboard_proc),
            GetModuleHandleW(std::ptr::null()),
            0,
        )
    };
    if hook == 0 {
        eprintln!(
            "[watcher] failed to install keyboard hook (err {})",
            unsafe { GetLastError() }
        );
        std::process::exit(1);
    }

    let mut msg: MSG = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: msg is owned and zero-initialized; GetMessageW fills it.
        let ret = unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) };
        if ret <= 0 {
            break; // WM_QUIT (ret 0) or error (ret -1): stop pumping.
        }
        // SAFETY: TranslateMessage/DispatchMessageW operate on a message
        // returned by GetMessageW on our message-only thread.
        unsafe {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        match msg.message {
            WM_APP_TOGGLE => handle_toggle(),
            WM_APP_QUIT => {
                shutdown_monolith();
                break;
            }
            _ => {}
        }
    }

    // SAFETY: the hook is still installed (never uninstalled). This is exactly
    // the documented cleanup contract before the thread exits.
    unsafe { UnhookWindowsHookEx(hook) };
}
