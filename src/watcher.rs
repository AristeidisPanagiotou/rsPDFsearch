//! Resident global-hotkey watcher for the single-process PDF Search app.
//!
//! Only std + raw Win32 FFI. `Ctrl+Alt+P` toggles the popup session; the
//! `Ctrl+Alt+Shift+P` quit chord exits the whole process. The hook runs on its
//! own thread with its own message loop, so the cpui event loop can coexist in
//! the same process. No child process is ever spawned.

#![allow(clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::Sender;

use cpui::Waker;

// FFI names intentionally mirror the Win32 SDK for greppability.
const WH_KEYBOARD_LL: i32 = 13;
const HC_ACTION: i32 = 0;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_SYSKEYDOWN: u32 = 0x0104;
const WM_SYSKEYUP: u32 = 0x0105;
const WM_APP_TOGGLE: u32 = 0x8000 + 1;
const WM_APP_QUIT: u32 = 0x8000 + 2;
const SW_HIDE: i32 = 0;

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

#[repr(C)]
struct KBDLLHOOKSTRUCT {
    vk_code: u32,
    scan_code: u32,
    flags: u32,
    time: u32,
    dw_extra_info: usize,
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

#[cfg(windows)]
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
    fn GetConsoleWindow() -> *mut c_void;
    fn ShowWindow(h_wnd: *mut c_void, n_cmd_show: i32) -> i32;
    fn GetLastError() -> u32;
}

static MODS_DOWN: AtomicU8 = AtomicU8::new(0);
static LAST_KEY_DOWN: AtomicBool = AtomicBool::new(false);
static EVENT_TX: OnceLock<Sender<WatchEvent>> = OnceLock::new();
static APP_WAKER: OnceLock<Waker> = OnceLock::new();

/// Events the watcher sends to the cpui app on the main thread.
pub enum WatchEvent {
    /// Ctrl+Alt+P: start or end a monolith session.
    Toggle,
    /// Ctrl+Alt+Shift+P: quit the whole process.
    Quit,
}

fn mod_bit(vk: u32) -> Option<u8> {
    match vk {
        VK_CONTROL | VK_LCONTROL | VK_RCONTROL => Some(B_CTRL),
        VK_MENU | VK_LMENU | VK_RMENU => Some(B_ALT),
        VK_SHIFT | VK_LSHIFT | VK_RSHIFT => Some(B_SHIFT),
        _ => None,
    }
}

/// Hook callback: tracks modifier state only and posts a tiny message to the
/// hook thread's queue. All real work happens in `pump`.
#[cfg(windows)]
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
                if mods & (B_CTRL | B_ALT) == B_CTRL | B_ALT {
                    let msg = if mods & B_SHIFT != 0 {
                        WM_APP_QUIT
                    } else {
                        WM_APP_TOGGLE
                    };
                    unsafe {
                        PostThreadMessageW(GetCurrentThreadId(), msg, 0, 0);
                    }
                }
            } else if w_param == WM_KEYUP as usize || w_param == WM_SYSKEYUP as usize {
                LAST_KEY_DOWN.store(false, Ordering::Relaxed);
            }
        }
    }
    unsafe { CallNextHookEx(0, n_code, w_param, l_param) }
}

fn deliver(event: WatchEvent) {
    if let Some(tx) = EVENT_TX.get() {
        let _ = tx.send(event);
    }
    if let Some(waker) = APP_WAKER.get() {
        waker.wake();
    }
}

#[cfg(windows)]
fn pump() {
    let hook = unsafe {
        SetWindowsHookExW(
            WH_KEYBOARD_LL,
            Some(ll_keyboard_proc),
            GetModuleHandleW(std::ptr::null()),
            0,
        )
    };
    if hook == 0 {
        crate::warn::append_error_log(&format!(
            "watcher: failed to install keyboard hook (err {})",
            unsafe { GetLastError() }
        ));
        return;
    }
    let thread_id = unsafe { GetCurrentThreadId() };
    crate::warn::append_error_log(&format!(
        "watcher: resident (thread {thread_id}), Ctrl+Alt+P toggles, Ctrl+Alt+Shift+P quits"
    ));

    let mut msg: MSG = unsafe { std::mem::zeroed() };
    loop {
        let ret = unsafe { GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) };
        if ret <= 0 {
            break;
        }
        unsafe {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        match msg.message {
            WM_APP_TOGGLE => deliver(WatchEvent::Toggle),
            WM_APP_QUIT => {
                deliver(WatchEvent::Quit);
                break;
            }
            _ => {}
        }
    }
    unsafe { UnhookWindowsHookEx(hook) };
}

#[cfg(not(windows))]
fn pump() {
    crate::warn::append_error_log("watcher: hotkeys unavailable on this platform");
}

/// Install the hotkey hook on a dedicated thread. Returns immediately; the
/// watcher keeps running for the lifetime of the process.
pub fn start(tx: Sender<WatchEvent>, waker: Waker) -> Result<(), String> {
    EVENT_TX
        .set(tx)
        .map_err(|_| "watch event channel already installed".to_string())?;
    APP_WAKER
        .set(waker)
        .map_err(|_| "app waker already installed".to_string())?;
    std::thread::Builder::new()
        .name("pdfsearch-watcher".to_string())
        .spawn(pump)
        .map_err(|e| format!("spawn watcher thread: {e}"))?;
    Ok(())
}

/// Launching the merged exe directly would otherwise show a console window.
/// Hide it only in watcher mode; CLI subcommands keep their console.
pub fn hide_console() {
    #[cfg(windows)]
    unsafe {
        let hwnd = GetConsoleWindow();
        if !hwnd.is_null() {
            ShowWindow(hwnd, SW_HIDE);
        }
    }
}
