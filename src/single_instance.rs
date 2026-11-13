//! Single-instance enforcement via named kernel mutexes (Win32).
//!
//! Each binary claims a unique named mutex at startup. If the mutex already
//! exists, another instance of the same exe is running; the new process must
//! not open a second window — it should signal the existing instance and exit.
//!
//! The same module also exposes the tiny named-event helpers used by the popup
//! and the hotkey watcher to talk to each other (toggle / quit).

use std::ffi::c_void;

/// One claimed named mutex, held for the lifetime of the process.
pub struct InstanceLock(*mut c_void);

// SAFETY: a Win32 kernel object handle is an index into a process-wide handle
// table; the wrapper owns it exclusively and closes it exactly once on Drop.
unsafe impl Send for InstanceLock {}
unsafe impl Sync for InstanceLock {}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        unsafe {
            CloseHandle(self.0);
        }
    }
}

/// Try to claim the named mutex `name`. Returns `Some(lock)` if this process is
/// now the sole owner, or `None` if another instance already holds it (the
/// caller should then exit without creating any UI).
pub fn claim(name: &str) -> Option<InstanceLock> {
    #[cfg(target_os = "windows")]
    {
        const ERROR_ALREADY_EXISTS: u32 = 183;
        let wide = wide(name);
        unsafe {
            let h = CreateMutexW(std::ptr::null_mut(), 1, wide.as_ptr());
            if h.is_null() || GetLastError() == ERROR_ALREADY_EXISTS {
                if !h.is_null() {
                    CloseHandle(h);
                }
                None
            } else {
                Some(InstanceLock(h))
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        // Non-Windows: no cross-process mutex available; always allow.
        let _ = name;
        Some(InstanceLock(std::ptr::null_mut()))
    }
}

/// Signal the named auto-reset event `name` (open + set). Best effort; returns
/// `false` when the event does not exist (nobody listening yet).
pub fn signal_event(name: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        let wide = wide(name);
        unsafe {
            let h = OpenEventW(0x0002, 0, wide.as_ptr());
            if h.is_null() {
                return false;
            }
            let ok = SetEvent(h) != 0;
            CloseHandle(h);
            ok
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = name;
        false
    }
}

/// Returns `true` if the named mutex currently exists, i.e. some process holds
/// it. Used by the popup to probe whether the hotkey watcher is still alive
/// (the watcher holds `Local\PDFSearchHotkeyRunning` for its whole lifetime).
pub fn mutex_exists(name: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        let wide = wide(name);
        unsafe {
            let h = OpenMutexW(SYNCHRONIZE, 0, wide.as_ptr());
            if h.is_null() {
                return false;
            }
            CloseHandle(h);
            true
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = name;
        false
    }
}

/// Bring an existing window with the exact title `title` to the foreground.
/// Returns `false` if no such window exists. Used by the second instance of the
/// GUI to focus the already-running one before exiting.
#[cfg(target_os = "windows")]
pub fn focus_window_by_title(title: &str) -> bool {
    const SW_RESTORE: i32 = 9;
    let wide = wide(title);
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), wide.as_ptr());
        if hwnd.is_null() {
            return false;
        }
        ShowWindow(hwnd, SW_RESTORE);
        SetForegroundWindow(hwnd);
        true
    }
}

#[cfg(not(target_os = "windows"))]
pub fn focus_window_by_title(_title: &str) -> bool {
    false
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Post a `WM_CLOSE` to the top-level window whose title is exactly `title`.
/// Works even when the window is hidden (the Win32 message queue delivers the
/// posted message regardless of visibility, unlike egui's repaint loop which
/// idles while a viewport is invisible). Returns `false` if no such window
/// exists; the caller should then fall back to other close mechanisms.
#[cfg(target_os = "windows")]
pub fn post_close_message(title: &str) -> bool {
    const WM_CLOSE: u32 = 0x0010;
    let wide = wide(title);
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), wide.as_ptr());
        if hwnd.is_null() {
            return false;
        }
        PostMessageW(hwnd, WM_CLOSE, 0, 0) != 0
    }
}

#[cfg(not(target_os = "windows"))]
pub fn post_close_message(_title: &str) -> bool {
    false
}

#[cfg(target_os = "windows")]
unsafe extern "system" {
    fn CreateMutexW(
        lp_mutex_attributes: *mut c_void,
        b_initial_owner: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn OpenMutexW(
        dw_desired_access: u32,
        b_inherit_handle: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn OpenEventW(
        dw_desired_access: u32,
        b_inherit_handle: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    fn SetEvent(h_event: *mut c_void) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
    fn GetLastError() -> u32;
    fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> *mut c_void;
    fn PostMessageW(h_wnd: *mut c_void, msg: u32, w_param: usize, l_param: isize) -> i32;
    fn ShowWindow(h_wnd: *mut c_void, n_cmd_show: i32) -> i32;
    fn SetForegroundWindow(h_wnd: *mut c_void) -> i32;
}
