//! Native folder picker using the shell's `SHBrowseForFolderW`.
//!
//! The previous implementation hand-rolled COM `IFileOpenDialog`/`IShellItem`
//! vtable prefixes and initialized the thread as MTA, which is documented to be
//! unsupported for modal shell dialogs (`IFileDialog::Show` requires an STA).
//! That combination produced heap corruption and NULL-deref access violations
//! (~0xC0000005) when browsing. `SHBrowseForFolderW` is a single, stable shell32
//! API: no COM apartment initialization, no interface pointers, no vtable
//! construction — it does all the shell plumbing internally.

#![cfg(target_os = "windows")]

use std::ffi::c_void;
use std::sync::mpsc::Sender;
use std::thread;

use windows_sys::Win32::System::Com::CoTaskMemFree;
use windows_sys::Win32::UI::Shell::{
    BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS, BROWSEINFOW, SHBrowseForFolderW, SHGetPathFromIDListW,
};

/// Blocking native folder picker. Returns the selected directory path, or
/// `None` if the user cancelled or the dialog failed. Safe to call from any
/// thread; must not run on the UI thread while it is repainting — use
/// [`pick_folder_async`].
pub fn pick_folder_blocking() -> Option<String> {
    unsafe {
        // `BROWSEINFO` has no required fields for a plain folder pick: parent
        // window is null (dialog is independent of the owner), no title, no
        // callback. `BIF_RETURNONLYFSDIRS` keeps it to real filesystem
        // directories; `BIF_NEWDIALOGSTYLE` opts into the modern shell dialog.
        let mut browse_info: BROWSEINFOW = std::mem::zeroed();
        browse_info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;

        let pidl = SHBrowseForFolderW(&browse_info);
        if pidl.is_null() {
            return None; // cancelled
        }

        let mut path_buf = [0u16; 1024];
        let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr());
        // The PIDL is allocated by the shell with the COM task allocator.
        CoTaskMemFree(pidl as *const c_void);

        if ok == 0 {
            return None;
        }
        let len = path_buf
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(path_buf.len());
        Some(String::from_utf16_lossy(&path_buf[..len]))
    }
}

/// Kick off a native folder picker on a background thread. The result (or
/// `None` if cancelled/failed) is delivered through `tx`.
pub fn pick_folder_async(tx: Sender<Option<String>>) {
    thread::spawn(move || {
        let _ = tx.send(pick_folder_blocking());
    });
}
