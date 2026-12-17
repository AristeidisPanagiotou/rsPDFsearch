//! First-chance exception logging for native crashes (access violations etc.).
//!
//! Rust panics are handled by the panic hook in `main.rs`; but
//! segfault / access-violation-style crashes in native code (ONNX Runtime,
//! pdfium, Tesseract) bypass Rust entirely and kill the process without a trace.
//! This module installs a Win32 vectored exception handler that records the
//! exception code, faulting address, and the faulting module (the DLL owning
//! that address) into `pdfsearch.log` next to the executable, then lets
//! default handling continue (WER still fires).

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};

/// `UnsafeCell` is not `Sync`; this transparent wrapper makes the static
/// buffer shareable while keeping interior mutability (only touched from the
/// single exception-handler path).
#[repr(transparent)]
struct SyncUnsafeCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncUnsafeCell<T> {}

/// First-chance handler for all exceptions; installed once, kept forever.
pub(crate) fn install() {
    unsafe {
        let _ = AddVectoredExceptionHandler(1, Some(vectored_handler));
    }
}

// ---- FFI --------------------------------------------------------------------

type VectoredHandler = unsafe extern "system" fn(*mut c_void) -> i32;

unsafe extern "system" {
    fn AddVectoredExceptionHandler(first: u32, handler: Option<VectoredHandler>) -> *mut c_void;
    fn GetModuleHandleExW(
        dw_flags: u32,
        lp_module_name: *const u16,
        ph_module: *mut *mut c_void,
    ) -> i32;
    fn GetModuleFileNameW(h_module: *mut c_void, lp_filename: *mut u16, n_size: u32) -> u32;
    fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *const c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut c_void,
    ) -> *mut c_void;
    fn WriteFile(
        h_file: *mut c_void,
        lp_buffer: *const c_void,
        n_number_of_bytes_to_write: u32,
        lp_number_of_bytes_written: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32;
    fn CloseHandle(h_object: *mut c_void) -> i32;
}

const FILE_APPEND_DATA: u32 = 0x0000_0004;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const OPEN_ALWAYS: u32 = 4;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

#[repr(C)]
struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut ExceptionRecord,
    exception_address: *const c_void,
    number_parameters: usize,
    exception_information: [usize; 15],
}

#[repr(C)]
struct ExceptionPointers {
    exception_record: *mut ExceptionRecord,
    context_record: *mut c_void,
}

// ---- handler ----------------------------------------------------------------

const HEX: &[u8; 16] = b"0123456789ABCDEF";

/// Append `value` as uppercase hex into `out` starting at `at`, returning the
/// new write offset. Writes at least one digit.
fn push_hex(out: &mut [u8], mut at: usize, value: usize) -> usize {
    let mut digits = [0u8; 16];
    let mut n = 0;
    let mut v = value;
    loop {
        digits[n] = HEX[v & 0xF];
        n += 1;
        v >>= 4;
        if v == 0 {
            break;
        }
    }
    while n > 0 {
        n -= 1;
        out[at] = digits[n];
        at += 1;
    }
    at
}

/// Write a `\0`-terminated UTF-16 (ASCII subset) string as UTF-8 bytes.
fn push_wide_ascii(out: &mut [u8], mut at: usize, s: &[u16]) -> usize {
    for &u in s {
        if u == 0 {
            break;
        }
        if u < 0x80 {
            out[at] = u as u8;
            at += 1;
        }
    }
    at
}

/// `pdfsearch.log` beside the current executable.
fn log_path_buf() -> [u16; 520] {
    let mut buf = [0u16; 520];
    unsafe {
        GetModuleFileNameW(null_mut(), buf.as_mut_ptr(), buf.len() as u32);
    }
    let mut last_sep = usize::MAX;
    for (i, &unit) in buf.iter().enumerate() {
        if unit == 0 {
            break;
        }
        if unit == b'\\' as u16 {
            last_sep = i;
        }
    }
    let base = if last_sep != usize::MAX {
        last_sep + 1
    } else {
        0
    };
    const SUFFIX: &[u16] = &[
        b'p' as u16,
        b'd' as u16,
        b'f' as u16,
        b's' as u16,
        b'e' as u16,
        b'a' as u16,
        b'r' as u16,
        b'c' as u16,
        b'h' as u16,
        b'.' as u16,
        b'l' as u16,
        b'o' as u16,
        b'g' as u16,
        0,
    ];
    let mut j = base;
    let mut k = 0;
    while j < buf.len() && k < SUFFIX.len() {
        buf[j] = SUFFIX[k];
        j += 1;
        k += 1;
    }
    buf
}

static IN_HANDLER: AtomicBool = AtomicBool::new(false);

unsafe extern "system" fn vectored_handler(raw: *mut c_void) -> i32 {
    // Re-entry guard: a fault inside this handler must not recurse forever.
    if IN_HANDLER.swap(true, Ordering::SeqCst) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if raw.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let ptrs = raw as *mut ExceptionPointers;
    let rec = unsafe { (*ptrs).exception_record };
    if rec.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let code = unsafe { (*rec).exception_code };
    let addr = unsafe { (*rec).exception_address as usize };

    // Name the module owning the faulting address (usually the crash site).
    let mut module: *mut c_void = null_mut();
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            addr as *const u16,
            &mut module,
        );
    }
    let mut wide_mod = [0u16; 260];
    let n = if !module.is_null() {
        unsafe { GetModuleFileNameW(module, wide_mod.as_mut_ptr(), wide_mod.len() as u32) }
    } else {
        0
    };

    // Build "crash: code=0x… addr=0x… module=…\n" in one static buffer.
    static OUT: SyncUnsafeCell<[u8; 4096]> = SyncUnsafeCell(UnsafeCell::new([0; 4096]));
    let out: &mut [u8] = unsafe { &mut *OUT.0.get() };
    let mut at = 0usize;
    let head = b"crash: code=0x";
    out[at..at + head.len()].copy_from_slice(head);
    at += head.len();
    at = push_hex(out, at, code as usize);
    let mid = b" addr=0x";
    out[at..at + mid.len()].copy_from_slice(mid);
    at += mid.len();
    at = push_hex(out, at, addr);
    let modtag = b" module=";
    out[at..at + modtag.len()].copy_from_slice(modtag);
    at += modtag.len();
    if n > 0 {
        at = push_wide_ascii(out, at, &wide_mod[..n as usize]);
    } else {
        out[at] = b'?';
        at += 1;
    }
    out[at] = b'\n';
    at += 1;

    let path = log_path_buf();
    let h = unsafe {
        CreateFileW(
            path.as_ptr(),
            FILE_APPEND_DATA,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            null_mut(),
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    if h != -1isize as *mut c_void {
        let mut written: u32 = 0;
        unsafe {
            WriteFile(
                h,
                out.as_ptr() as *const c_void,
                at as u32,
                &mut written,
                null_mut(),
            );
            CloseHandle(h);
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}
