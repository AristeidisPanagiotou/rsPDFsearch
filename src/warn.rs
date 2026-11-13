//! User-facing error helpers used by the popup/GUI entry points: a fatal
//! exit-with-message-box helper, a non-exiting modal error dialog, and a
//! persistent error log (`pdfsearch-error.log` next to the executable).

/// Print a warning and exit with a non-zero status. On Windows a message box
/// is shown so the warning is visible even when launched without a console.
pub fn warn_and_exit(title: &str, msg: &str) -> ! {
    eprintln!("{title}: {msg}");
    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            MB_ICONWARNING, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW,
        };
        let title_v: Vec<u16> = OsStr::new(title)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let msg_v: Vec<u16> = OsStr::new(msg)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                msg_v.as_ptr(),
                title_v.as_ptr(),
                MB_ICONWARNING | MB_SETFOREGROUND | MB_TOPMOST,
            );
        }
    }
    std::process::exit(1);
}

/// Show a modal error dialog without exiting. The caller's UI thread is
/// blocked until the user dismisses it; returns afterwards.
pub fn warn_dialog(title: &str, msg: &str) {
    eprintln!("{title}: {msg}");
    #[cfg(windows)]
    {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            MB_ICONERROR, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW,
        };
        let title_v: Vec<u16> = OsStr::new(title)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let msg_v: Vec<u16> = OsStr::new(msg)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        unsafe {
            MessageBoxW(
                std::ptr::null_mut(),
                msg_v.as_ptr(),
                title_v.as_ptr(),
                MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST,
            );
        }
    }
}

/// Path to the unified session log: `pdfsearch.log` next to the executable
/// (the project/release dir), falling back to the working directory.
pub fn session_log_path() -> std::path::PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("pdfsearch.log")
}

/// Core of [`init_session_log`] with an explicit target path (testable).
fn init_session_log_to(path: &std::path::Path) {
    use std::io::Write;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!(
        "[{}] ---- PDF Search session started ----\n",
        fmt_epoch_utc(secs)
    );
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// (Re)initialize the unified session log: truncates the previous session's
/// contents and writes a fresh session-start header. Called once when the
/// monolith (`pdfsearch.exe`) opens. Best-effort.
pub fn init_session_log() {
    init_session_log_to(&session_log_path());
}

/// Wrap `secs` since the UNIX epoch as an ISO-8601 UTC timestamp.
fn fmt_epoch_utc(secs: u64) -> String {
    // Days-from-civil inverse (proleptic Gregorian), Hinnant-style.
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    let yy = if m <= 2 { y + 1 } else { y };
    format!(
        "{yy:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

/// Append a timestamped line to [`session_log_path`]. Best-effort: failures
/// are ignored so logging never breaks the caller.
pub fn append_error_log(msg: &str) {
    append_error_log_to(&session_log_path(), msg);
}

/// Core of [`append_error_log`] with an explicit target path (testable).
fn append_error_log_to(path: &std::path::Path, msg: &str) {
    use std::io::Write;
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("[{}] {msg}\n", fmt_epoch_utc(secs));
    let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let _ = f.write_all(line.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::{append_error_log_to, fmt_epoch_utc, init_session_log_to};

    #[test]
    fn epoch_formatting() {
        assert_eq!(fmt_epoch_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(fmt_epoch_utc(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn error_log_appends_timestamped_lines() {
        let dir = std::env::temp_dir().join(format!("pdfsearch-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pdfsearch.log");
        append_error_log_to(&path, "first marker");
        append_error_log_to(&path, "second marker");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("first marker"));
        assert!(text.contains("second marker"));
        assert_eq!(text.matches('[').count(), 2, "one timestamp per line");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_log_init_truncates_and_headers() {
        let dir = std::env::temp_dir().join(format!("pdfsearch-test-init-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pdfsearch.log");
        append_error_log_to(&path, "stale line from previous session");
        init_session_log_to(&path);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.contains("session started"),
            "header line present: {text}"
        );
        assert!(
            !text.contains("stale line"),
            "previous session truncated: {text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
