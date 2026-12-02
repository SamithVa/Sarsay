//! C ABI (see include/sarsay.h).

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use crate::Engine;

#[repr(C)]
pub struct SarsayCandidate {
    pub text: *const c_char,
    pub used: u32,
    pub full: u8,
}

pub struct SarsayEngine {
    eng: Engine,
    texts: Vec<CString>,
    out: Vec<SarsayCandidate>,
}

fn write_err(buf: *mut c_char, len: usize, msg: &str) {
    if buf.is_null() || len == 0 {
        return;
    }
    let b = msg.as_bytes();
    let n = b.len().min(len - 1);
    unsafe {
        ptr::copy_nonoverlapping(b.as_ptr() as *const c_char, buf, n);
        *buf.add(n) = 0;
    }
}

/// Load a model file. Returns NULL on failure and writes a message into `err`.
#[no_mangle]
pub extern "C" fn sarsay_open(path: *const c_char, err: *mut c_char, err_len: usize) -> *mut SarsayEngine {
    if path.is_null() {
        write_err(err, err_len, "null path");
        return ptr::null_mut();
    }
    let path = unsafe { CStr::from_ptr(path) }.to_string_lossy().into_owned();
    match catch_unwind(|| Engine::open(&path)) {
        Ok(Ok(eng)) => Box::into_raw(Box::new(SarsayEngine { eng, texts: Vec::new(), out: Vec::new() })),
        Ok(Err(e)) => {
            write_err(err, err_len, &e.to_string());
            ptr::null_mut()
        }
        Err(_) => {
            write_err(err, err_len, "engine panicked while loading");
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn sarsay_close(e: *mut SarsayEngine) {
    if !e.is_null() {
        drop(unsafe { Box::from_raw(e) });
    }
}

/// Candidates for `buffer` (UTF-8). `*out` points to an array owned by the engine,
/// valid until the next call on this engine. Returns the count (0 on error).
/// `context` (recently committed text) is accepted for API stability and unused for now.
#[no_mangle]
pub extern "C" fn sarsay_decode(
    e: *mut SarsayEngine,
    buffer: *const c_char,
    _context: *const c_char,
    out: *mut *const SarsayCandidate,
) -> usize {
    if e.is_null() || buffer.is_null() || out.is_null() {
        return 0;
    }
    let se = unsafe { &mut *e };
    let buf = unsafe { CStr::from_ptr(buffer) }.to_string_lossy().into_owned();
    let res = catch_unwind(AssertUnwindSafe(|| se.eng.decode(&buf)));
    se.texts.clear();
    se.out.clear();
    let cands = match res {
        Ok(c) => c,
        Err(_) => {
            se.eng.decoder().reset();
            unsafe { *out = ptr::null() };
            return 0;
        }
    };
    for c in cands {
        let t = CString::new(c.text.replace('\0', "")).unwrap_or_default();
        se.texts.push(t);
        se.out.push(SarsayCandidate { text: ptr::null(), used: c.used as u32, full: c.full as u8 });
    }
    for (o, t) in se.out.iter_mut().zip(se.texts.iter()) {
        o.text = t.as_ptr();
    }
    unsafe { *out = se.out.as_ptr() };
    se.out.len()
}

/// Forget the current buffer (the next decode starts from scratch).
#[no_mangle]
pub extern "C" fn sarsay_reset(e: *mut SarsayEngine) {
    if !e.is_null() {
        unsafe { &mut *e }.eng.decoder().reset();
    }
}
