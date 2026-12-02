//! Native Android / Googlebook OS JNI bridge (`libinferent_android.so`).
//!
//! Hosts the pure-Rust [`inferent_studio::StudioServer`] in-process inside a dedicated
//! background worker thread with an 8 MiB stack, avoiding Android API 29+ W^X restrictions
//! on executing standalone binaries from app data directories.
//!
//! Zero external JNI crate dependencies: binds directly to the frozen JNI 1.1+ C ABI
//! `JNINativeInterface` vtable slots (`NewStringUTF = 167`, `GetStringUTFChars = 169`,
//! `ReleaseStringUTFChars = 170`), verified identical across Android NDK r28c and OpenJDK 21.

use core::ffi::{c_char, c_int, c_void, CStr};
use std::ffi::CString;
use std::panic::catch_unwind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use inferent_snn::active_simd_backend;
use inferent_studio::{StudioConfig, StudioServer};

/// Opaque JNI environment pointer (`JNIEnv*` = pointer to `*const JNINativeInterface`).
pub type JniEnvPtr = *mut *const *const c_void;
/// Opaque JNI object/class reference (`jobject` / `jclass`).
pub type JObject = *mut c_void;
/// Opaque JNI string reference (`jstring`).
pub type JString = *mut c_void;
/// JNI 32-bit signed integer (`jint`).
pub type JInt = i32;

const SLOT_NEW_STRING_UTF: usize = 167;
const SLOT_GET_STRING_UTF_CHARS: usize = 169;
const SLOT_RELEASE_STRING_UTF_CHARS: usize = 170;

type NewStringUtfFn = unsafe extern "system" fn(JniEnvPtr, *const c_char) -> JString;
type GetStringUtfCharsFn = unsafe extern "system" fn(JniEnvPtr, JString, *mut u8) -> *const c_char;
type ReleaseStringUtfCharsFn = unsafe extern "system" fn(JniEnvPtr, JString, *const c_char);

#[derive(Debug)]
struct RunningServer {
    port: u16,
    shutdown: Arc<AtomicBool>,
}

fn server_slot() -> &'static Mutex<Option<RunningServer>> {
    static SLOT: OnceLock<Mutex<Option<RunningServer>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn last_error_slot() -> &'static Mutex<String> {
    static ERR: OnceLock<Mutex<String>> = OnceLock::new();
    ERR.get_or_init(|| Mutex::new(String::new()))
}

fn set_last_error(msg: impl Into<String>) {
    if let Ok(mut guard) = last_error_slot().lock() {
        *guard = msg.into();
    }
}

fn clear_last_error() {
    set_last_error(String::new());
}

/// Converts a JNI `jstring` to an owned Rust `String`.
///
/// # Safety
/// `env` must be a valid non-null `JNIEnv*` for the current JVM/ART thread, and `jstr`
/// must either be null or a valid live `jstring` reference belonging to `env`.
unsafe fn jstring_to_rust(env: JniEnvPtr, jstr: JString) -> Option<String> {
    if env.is_null() || jstr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `env` points to a valid `JNINativeInterface` pointer table
    // containing at least 233 entries (slots 169 and 170 are frozen since JNI 1.1).
    let vtable = unsafe { *env };
    if vtable.is_null() {
        return None;
    }
    // SAFETY: Slot 169 is `GetStringUTFChars`, slot 170 is `ReleaseStringUTFChars`.
    let get_fn: GetStringUtfCharsFn =
        unsafe { core::mem::transmute(*vtable.add(SLOT_GET_STRING_UTF_CHARS)) };
    // SAFETY: Slot 170 is `ReleaseStringUTFChars`.
    let rel_fn: ReleaseStringUtfCharsFn =
        unsafe { core::mem::transmute(*vtable.add(SLOT_RELEASE_STRING_UTF_CHARS)) };

    // SAFETY: `env` and `jstr` are valid JNI handles; `isCopy` may be null per JNI spec.
    let chars = unsafe { get_fn(env, jstr, core::ptr::null_mut()) };
    if chars.is_null() {
        return None;
    }
    // SAFETY: `GetStringUTFChars` returns a NUL-terminated modified-UTF-8 string valid until
    // `ReleaseStringUTFChars` is invoked below.
    let owned = unsafe { CStr::from_ptr(chars) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: Matches the successful `GetStringUTFChars` call above on the same `env` and `jstr`.
    unsafe { rel_fn(env, jstr, chars) };
    Some(owned)
}

/// Allocates a new JNI `jstring` from a Rust `&str`.
///
/// # Safety
/// `env` must be a valid non-null `JNIEnv*` for the current JVM/ART thread.
unsafe fn rust_to_jstring(env: JniEnvPtr, value: &str) -> JString {
    if env.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Caller guarantees `env` points to a valid `JNINativeInterface` vtable.
    let vtable = unsafe { *env };
    if vtable.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Slot 167 is `NewStringUTF` in the frozen JNI 1.1+ function table.
    let new_fn: NewStringUtfFn = unsafe { core::mem::transmute(*vtable.add(SLOT_NEW_STRING_UTF)) };
    let sanitized = value.replace('\0', " ");
    let Ok(cstr) = CString::new(sanitized) else {
        return core::ptr::null_mut();
    };
    // SAFETY: `cstr.as_ptr()` is a valid NUL-terminated UTF-8 string for the duration of the call.
    unsafe { new_fn(env, cstr.as_ptr()) }
}

/// Starts the in-process Inferent Studio HTTP/SSE server bound to `127.0.0.1:0`.
///
/// Returns the bound localhost TCP port (`> 0`), or `-1` on error (retrievable via
/// [`start_studio_in_process`] / `nativeGetLastError`). Safe to call repeatedly: if the
/// server is already running, returns the existing active port.
pub fn start_studio_in_process(models_dir: PathBuf, data_dir: PathBuf) -> Result<u16, String> {
    let mut guard = server_slot()
        .lock()
        .map_err(|_| "studio server state mutex poisoned".to_owned())?;
    if let Some(ref active) = *guard {
        if !active.shutdown.load(Ordering::Relaxed) {
            return Ok(active.port);
        }
    }

    let cfg = StudioConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        models_dir,
        data_dir,
    };
    let server = StudioServer::bind(cfg).map_err(|e| format!("failed to bind StudioServer: {e}"))?;
    let port = server.local_addr().port();
    let shutdown = server.shutdown_handle();

    thread::Builder::new()
        .name("inferent-studio-server".to_owned())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let _ = server.run();
        })
        .map_err(|e| format!("failed to spawn StudioServer thread: {e}"))?;

    *guard = Some(RunningServer { port, shutdown });
    clear_last_error();
    Ok(port)
}

/// Signals graceful shutdown of the in-process Inferent Studio server if running.
pub fn stop_studio_in_process() {
    if let Ok(mut guard) = server_slot().lock() {
        if let Some(active) = guard.take() {
            active.shutdown.store(true, Ordering::Relaxed);
        }
    }
}

/// JNI entry point: `com.inferent.studio.InferentNative.nativeStartServer(String, String) -> int`.
///
/// # Safety
/// Must be invoked exclusively by the JVM / Android ART JNI runtime with valid JNI pointers.
#[no_mangle]
pub unsafe extern "system" fn Java_com_inferent_studio_InferentNative_nativeStartServer(
    env: JniEnvPtr,
    _class: JObject,
    models_dir: JString,
    data_dir: JString,
) -> JInt {
    let result = catch_unwind(|| {
        // SAFETY: `env`, `models_dir`, and `data_dir` were passed directly by the JVM/ART JNI bridge.
        let Some(models) = (unsafe { jstring_to_rust(env, models_dir) }) else {
            set_last_error("modelsDir argument was null");
            return -1;
        };
        // SAFETY: `env` and `data_dir` were passed directly by the JVM/ART JNI bridge.
        let Some(data) = (unsafe { jstring_to_rust(env, data_dir) }) else {
            set_last_error("dataDir argument was null");
            return -1;
        };
        match start_studio_in_process(PathBuf::from(models), PathBuf::from(data)) {
            Ok(port) => c_int::from(port),
            Err(err) => {
                set_last_error(err);
                -1
            }
        }
    });
    match result {
        Ok(port) => port,
        Err(_) => {
            set_last_error("Rust panic while starting Inferent Studio server");
            -1
        }
    }
}

/// JNI entry point: `com.inferent.studio.InferentNative.nativeStopServer()`.
///
/// # Safety
/// Must be invoked exclusively by the JVM / Android ART JNI runtime.
#[no_mangle]
pub unsafe extern "system" fn Java_com_inferent_studio_InferentNative_nativeStopServer(
    _env: JniEnvPtr,
    _class: JObject,
) {
    let _ = catch_unwind(stop_studio_in_process);
}

/// JNI entry point: `com.inferent.studio.InferentNative.nativeGetSimdBackend() -> String`.
///
/// # Safety
/// Must be invoked exclusively by the JVM / Android ART JNI runtime with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_inferent_studio_InferentNative_nativeGetSimdBackend(
    env: JniEnvPtr,
    _class: JObject,
) -> JString {
    let res = catch_unwind(|| {
        let backend = active_simd_backend().as_str();
        // SAFETY: `env` is the active thread's JNI environment passed by ART/JVM.
        unsafe { rust_to_jstring(env, backend) }
    });
    res.unwrap_or(core::ptr::null_mut())
}

/// JNI entry point: `com.inferent.studio.InferentNative.nativeGetLastError() -> String`.
///
/// # Safety
/// Must be invoked exclusively by the JVM / Android ART JNI runtime with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_inferent_studio_InferentNative_nativeGetLastError(
    env: JniEnvPtr,
    _class: JObject,
) -> JString {
    let res = catch_unwind(|| {
        let msg = last_error_slot()
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        // SAFETY: `env` is the active thread's JNI environment passed by ART/JVM.
        unsafe { rust_to_jstring(env, &msg) }
    });
    res.unwrap_or(core::ptr::null_mut())
}

/// JNI entry point: `com.inferent.studio.InferentNative.nativeGetVersion() -> String`.
///
/// # Safety
/// Must be invoked exclusively by the JVM / Android ART JNI runtime with a valid `env`.
#[no_mangle]
pub unsafe extern "system" fn Java_com_inferent_studio_InferentNative_nativeGetVersion(
    env: JniEnvPtr,
    _class: JObject,
) -> JString {
    let res = catch_unwind(|| {
        // SAFETY: `env` is the active thread's JNI environment passed by ART/JVM.
        unsafe { rust_to_jstring(env, env!("CARGO_PKG_VERSION")) }
    });
    res.unwrap_or(core::ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_process_studio_starts_serves_and_stops_cleanly() {
        let dir = std::env::temp_dir().join(format!("inferent_android_test_{}", std::process::id()));
        let models = dir.join("models");
        let data = dir.join("data");
        let port = start_studio_in_process(models, data).expect("server should start");
        assert!(port > 0);
        // Second call is idempotent and returns the same active port.
        let port2 = start_studio_in_process(dir.join("models"), dir.join("data"))
            .expect("second start should return active port");
        assert_eq!(port, port2);
        stop_studio_in_process();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
