//! Dynamically loaded CUDA Driver API bindings and the safe wrappers built on
//! top of them.
//!
//! Nothing in this module links against the CUDA SDK at build time. The
//! driver library (`nvcuda.dll` on Windows, `libcuda.so.1` / `libcuda.so` on
//! Linux) is opened with `libloading` the first time a CUDA operation is
//! requested, and the handful of `cu*` entry points this crate needs are
//! resolved by name. On a machine without an NVIDIA driver every operation
//! returns [`Error::DriverUnavailable`] instead of failing to build or link.
//!
//! # Safety model
//!
//! * [`Context`] owns a reference to the device's primary context. Every
//!   handle that touches the driver ([`DeviceBuffer`], [`Module`], [`Stream`],
//!   and therefore [`Kernel`]) holds an `Arc` to the same context and binds
//!   it to the calling thread (`cuCtxSetCurrent`) before each driver call, so
//!   the context can never be released while handles are alive.
//! * [`Module`] unloads itself in `Drop`; a [`Kernel`] borrows its module for
//!   `'m`, so the compiler rejects use-after-unload.
//! * [`DeviceBuffer`] owns device memory exclusively and frees it in `Drop`.
//! * [`Kernel::launch`] is synchronous: the call returns only after the
//!   context has finished, so buffers cannot be freed while a kernel still
//!   reads them. [`Kernel::launch_on`] is asynchronous but returns a
//!   [`StreamGuard`] that borrows the stream, the kernel and all arguments
//!   and synchronises the stream in `Drop`.

pub mod memory;

pub use memory::{DeviceBuffer, DevicePod};

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;
use std::ptr;
use std::sync::{Arc, OnceLock};

use libloading::Library;

use crate::error::{Error, Result};
use crate::ptx::{validate_ptx, EntryInfo, ParamInfo, PtxInfo};

// ---------------------------------------------------------------------------
// Raw CUDA Driver API types and constants
// ---------------------------------------------------------------------------

/// `CUresult`: status code returned by every driver API call (0 = success).
pub type CUresult = c_int;
/// `CUdevice`: device ordinal handle.
pub type CUdevice = c_int;
/// `CUdeviceptr`: 64-bit device address.
pub type CUdeviceptr = u64;
/// `CUcontext`: opaque context handle.
pub type CUcontext = *mut c_void;
/// `CUmodule`: opaque module handle.
pub type CUmodule = *mut c_void;
/// `CUfunction`: opaque kernel function handle.
pub type CUfunction = *mut c_void;
/// `CUstream`: opaque stream handle.
pub type CUstream = *mut c_void;

/// `CUDA_SUCCESS`
pub const CUDA_SUCCESS: CUresult = 0;
/// `CUDA_ERROR_INVALID_VALUE`
pub const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
/// `CUDA_ERROR_OUT_OF_MEMORY`
pub const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
/// `CUDA_ERROR_NOT_INITIALIZED`
pub const CUDA_ERROR_NOT_INITIALIZED: CUresult = 3;
/// `CUDA_ERROR_NO_DEVICE`
pub const CUDA_ERROR_NO_DEVICE: CUresult = 100;
/// `CUDA_ERROR_INVALID_DEVICE`
pub const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
/// `CUDA_ERROR_INVALID_IMAGE`
pub const CUDA_ERROR_INVALID_IMAGE: CUresult = 200;
/// `CUDA_ERROR_INVALID_CONTEXT`
pub const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
/// `CUDA_ERROR_INVALID_HANDLE`
pub const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
/// `CUDA_ERROR_NOT_FOUND`
pub const CUDA_ERROR_NOT_FOUND: CUresult = 500;
/// `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES`
pub const CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: CUresult = 701;

// `CUdevice_attribute` values used for device discovery.
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: c_int = 2;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: c_int = 3;
const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: c_int = 4;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: c_int = 5;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: c_int = 6;
const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: c_int = 7;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: c_int = 12;
const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: c_int = 39;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: c_int = 82;

// `CUfunction_attribute` values.
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;

// `CUjit_option` values. Note: CUjit_option is a 4-byte C enum, while
// optionValues is an array of void* (8 bytes on 64-bit). Passing the option
// codes as an array of c_int is essential: using 8-byte slots makes
// cuModuleLoadDataEx return CUDA_ERROR_INVALID_VALUE.
const CU_JIT_MAX_REGISTERS: c_int = 0;
const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const CU_JIT_OPTIMIZATION_LEVEL: c_int = 7;
const CU_JIT_LOG_VERBOSE: c_int = 12;

/// Size of the JIT error/info log buffers used by default (bytes).
pub const DEFAULT_JIT_LOG_BYTES: usize = 16 * 1024;

// ---------------------------------------------------------------------------
// FFI function pointer types
//
// The CUDA Driver API uses `CUDAAPI`, which is `__stdcall` on 32-bit Windows
// and the platform default (`cdecl`/SysV) everywhere else. Rust's
// `extern "system"` maps to exactly that: `system` == `stdcall` on 32-bit
// Windows and the single native calling convention on Win64 / Linux / macOS.
// ---------------------------------------------------------------------------

type FnInit = unsafe extern "system" fn(c_uint) -> CUresult;
type FnDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CUresult;
type FnDeviceGet = unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult;
type FnDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type FnDeviceGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult;
type FnDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult;
type FnDevicePrimaryCtxRelease = unsafe extern "system" fn(CUdevice) -> CUresult;
type FnCtxSetCurrent = unsafe extern "system" fn(CUcontext) -> CUresult;
type FnCtxGetCurrent = unsafe extern "system" fn(*mut CUcontext) -> CUresult;
type FnCtxSynchronize = unsafe extern "system" fn() -> CUresult;
type FnMemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnMemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
type FnMemcpyHtoD = unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnModuleLoadData = unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult;
type FnModuleLoadDataEx = unsafe extern "system" fn(
    *mut CUmodule,
    *const c_void,
    c_uint,
    *const c_int,
    *mut *mut c_void,
) -> CUresult;
type FnModuleGetFunction =
    unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type FnModuleUnload = unsafe extern "system" fn(CUmodule) -> CUresult;
#[allow(clippy::type_complexity)]
type FnLaunchKernel = unsafe extern "system" fn(
    CUfunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CUstream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
type FnStreamCreate = unsafe extern "system" fn(*mut CUstream, c_uint) -> CUresult;
type FnStreamDestroy = unsafe extern "system" fn(CUstream) -> CUresult;
type FnStreamSynchronize = unsafe extern "system" fn(CUstream) -> CUresult;
type FnGetErrorName = unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult;
type FnGetErrorString = unsafe extern "system" fn(CUresult, *mut *const c_char) -> CUresult;
type FnMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult;
type FnFuncGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, CUfunction) -> CUresult;
type FnDriverGetVersion = unsafe extern "system" fn(*mut c_int) -> CUresult;

fn symbol<T: Copy>(lib: &Library, name: &str) -> Option<T> {
    let cname = format!("{name}\0");
    // SAFETY: the symbol name is NUL-terminated and `T` is always one of the
    // `extern "system" fn` pointer types declared above.
    unsafe { lib.get::<T>(cname.as_bytes()) }
        .ok()
        .map(|sym| *sym)
}

// On 64-bit platforms the versioned `_v2` entry points are the real
// implementations (they take 64-bit sizes/pointers). `cuMemAlloc`,
// `cuMemFree`, `cuMemcpyHtoD`, `cuMemcpyDtoH`, `cuStreamDestroy` and
// `cuDevicePrimaryCtxRelease` are kept as fallbacks for older drivers.
fn required_symbol<T: Copy>(lib: &Library, names: &[&str]) -> std::result::Result<T, String> {
    for name in names {
        if let Some(sym) = symbol::<T>(lib, name) {
            return Ok(sym);
        }
    }
    Err(format!(
        "missing required CUDA driver symbol(s): {}",
        names.join(" / ")
    ))
}

/// Loaded CUDA driver library and resolved entry points.
///
/// Obtain the process-wide instance with [`cuda_driver`].
#[allow(non_snake_case)]
pub struct CudaDriver {
    _library: Library,
    cuInit: FnInit,
    cuDeviceGetCount: FnDeviceGetCount,
    cuDeviceGet: FnDeviceGet,
    cuDeviceGetName: FnDeviceGetName,
    cuDeviceGetAttribute: FnDeviceGetAttribute,
    cuDevicePrimaryCtxRetain: FnDevicePrimaryCtxRetain,
    cuDevicePrimaryCtxRelease: FnDevicePrimaryCtxRelease,
    cuCtxSetCurrent: FnCtxSetCurrent,
    cuCtxGetCurrent: Option<FnCtxGetCurrent>,
    cuCtxSynchronize: FnCtxSynchronize,
    cuMemAlloc: FnMemAlloc,
    cuMemFree: FnMemFree,
    cuMemcpyHtoD: FnMemcpyHtoD,
    cuMemcpyDtoH: FnMemcpyDtoH,
    cuModuleLoadData: Option<FnModuleLoadData>,
    cuModuleLoadDataEx: Option<FnModuleLoadDataEx>,
    cuModuleGetFunction: FnModuleGetFunction,
    cuModuleUnload: FnModuleUnload,
    cuLaunchKernel: FnLaunchKernel,
    cuStreamCreate: FnStreamCreate,
    cuStreamDestroy: FnStreamDestroy,
    cuStreamSynchronize: FnStreamSynchronize,
    cuGetErrorName: FnGetErrorName,
    cuGetErrorString: FnGetErrorString,
    cuMemGetInfo: Option<FnMemGetInfo>,
    cuFuncGetAttribute: Option<FnFuncGetAttribute>,
    cuDriverGetVersion: Option<FnDriverGetVersion>,
}

// SAFETY: the struct only holds the library handle and plain function
// pointers into that (process-global, never-unloaded) library. All calls are
// stateless with respect to Rust data and the CUDA driver is thread-safe.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl fmt::Debug for CudaDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaDriver")
            .field("module_load_data_ex", &self.cuModuleLoadDataEx.is_some())
            .field("mem_get_info", &self.cuMemGetInfo.is_some())
            .field("func_get_attribute", &self.cuFuncGetAttribute.is_some())
            .field("driver_get_version", &self.cuDriverGetVersion.is_some())
            .finish()
    }
}

impl CudaDriver {
    fn load() -> std::result::Result<Self, String> {
        #[cfg(target_os = "windows")]
        const CANDIDATES: &[&str] = &["nvcuda.dll", "nvcuda64.dll"];
        #[cfg(target_os = "linux")]
        const CANDIDATES: &[&str] = &["libcuda.so.1", "libcuda.so"];
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        const CANDIDATES: &[&str] = &["libcuda.so.1", "libcuda.so", "nvcuda.dll"];

        let mut errors = Vec::new();
        for name in CANDIDATES {
            // SAFETY: loading a shared library runs its initialisers; the
            // CUDA driver library is a trusted system component.
            match unsafe { Library::new(name) } {
                Ok(lib) => return Self::from_library(lib).map_err(|e| format!("{name}: {e}")),
                Err(e) => errors.push(format!("{name}: {e}")),
            }
        }
        Err(format!(
            "tried {} ({})",
            CANDIDATES.join(", "),
            errors.join("; ")
        ))
    }

    #[allow(non_snake_case)]
    fn from_library(lib: Library) -> std::result::Result<Self, String> {
        let cuInit = required_symbol::<FnInit>(&lib, &["cuInit"])?;
        let cuDeviceGetCount = required_symbol::<FnDeviceGetCount>(&lib, &["cuDeviceGetCount"])?;
        let cuDeviceGet = required_symbol::<FnDeviceGet>(&lib, &["cuDeviceGet"])?;
        let cuDeviceGetName = required_symbol::<FnDeviceGetName>(&lib, &["cuDeviceGetName"])?;
        let cuDeviceGetAttribute =
            required_symbol::<FnDeviceGetAttribute>(&lib, &["cuDeviceGetAttribute"])?;
        let cuDevicePrimaryCtxRetain = required_symbol::<FnDevicePrimaryCtxRetain>(
            &lib,
            &["cuDevicePrimaryCtxRetain"],
        )?;
        let cuDevicePrimaryCtxRelease = required_symbol::<FnDevicePrimaryCtxRelease>(
            &lib,
            &["cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"],
        )?;
        let cuCtxSetCurrent = required_symbol::<FnCtxSetCurrent>(&lib, &["cuCtxSetCurrent"])?;
        let cuCtxGetCurrent = symbol::<FnCtxGetCurrent>(&lib, "cuCtxGetCurrent");
        let cuCtxSynchronize = required_symbol::<FnCtxSynchronize>(&lib, &["cuCtxSynchronize"])?;
        let cuMemAlloc = required_symbol::<FnMemAlloc>(&lib, &["cuMemAlloc_v2", "cuMemAlloc"])?;
        let cuMemFree = required_symbol::<FnMemFree>(&lib, &["cuMemFree_v2", "cuMemFree"])?;
        let cuMemcpyHtoD =
            required_symbol::<FnMemcpyHtoD>(&lib, &["cuMemcpyHtoD_v2", "cuMemcpyHtoD"])?;
        let cuMemcpyDtoH =
            required_symbol::<FnMemcpyDtoH>(&lib, &["cuMemcpyDtoH_v2", "cuMemcpyDtoH"])?;
        let cuModuleLoadData = symbol::<FnModuleLoadData>(&lib, "cuModuleLoadData");
        let cuModuleLoadDataEx = symbol::<FnModuleLoadDataEx>(&lib, "cuModuleLoadDataEx");
        if cuModuleLoadData.is_none() && cuModuleLoadDataEx.is_none() {
            return Err(
                "missing required CUDA driver symbol(s): cuModuleLoadData / cuModuleLoadDataEx"
                    .to_string(),
            );
        }
        let cuModuleGetFunction =
            required_symbol::<FnModuleGetFunction>(&lib, &["cuModuleGetFunction"])?;
        let cuModuleUnload = required_symbol::<FnModuleUnload>(&lib, &["cuModuleUnload"])?;
        let cuLaunchKernel = required_symbol::<FnLaunchKernel>(&lib, &["cuLaunchKernel"])?;
        let cuStreamCreate = required_symbol::<FnStreamCreate>(&lib, &["cuStreamCreate"])?;
        let cuStreamDestroy =
            required_symbol::<FnStreamDestroy>(&lib, &["cuStreamDestroy_v2", "cuStreamDestroy"])?;
        let cuStreamSynchronize =
            required_symbol::<FnStreamSynchronize>(&lib, &["cuStreamSynchronize"])?;
        let cuGetErrorName = required_symbol::<FnGetErrorName>(&lib, &["cuGetErrorName"])?;
        let cuGetErrorString = required_symbol::<FnGetErrorString>(&lib, &["cuGetErrorString"])?;
        let cuMemGetInfo = symbol::<FnMemGetInfo>(&lib, "cuMemGetInfo_v2")
            .or_else(|| symbol::<FnMemGetInfo>(&lib, "cuMemGetInfo"));
        let cuFuncGetAttribute = symbol::<FnFuncGetAttribute>(&lib, "cuFuncGetAttribute");
        let cuDriverGetVersion = symbol::<FnDriverGetVersion>(&lib, "cuDriverGetVersion");

        Ok(Self {
            _library: lib,
            cuInit,
            cuDeviceGetCount,
            cuDeviceGet,
            cuDeviceGetName,
            cuDeviceGetAttribute,
            cuDevicePrimaryCtxRetain,
            cuDevicePrimaryCtxRelease,
            cuCtxSetCurrent,
            cuCtxGetCurrent,
            cuCtxSynchronize,
            cuMemAlloc,
            cuMemFree,
            cuMemcpyHtoD,
            cuMemcpyDtoH,
            cuModuleLoadData,
            cuModuleLoadDataEx,
            cuModuleGetFunction,
            cuModuleUnload,
            cuLaunchKernel,
            cuStreamCreate,
            cuStreamDestroy,
            cuStreamSynchronize,
            cuGetErrorName,
            cuGetErrorString,
            cuMemGetInfo,
            cuFuncGetAttribute,
            cuDriverGetVersion,
        })
    }

    /// Calls `cuInit(0)`.
    pub(crate) fn init(&self) -> Result<()> {
        // SAFETY: plain FFI call with a valid flags value.
        let code = unsafe { (self.cuInit)(0) };
        self.check_raw(code)
    }

    /// Translates a non-zero `CUresult` into [`Error::Cuda`] using
    /// `cuGetErrorName` and `cuGetErrorString`.
    pub(crate) fn check_raw(&self, code: CUresult) -> Result<()> {
        if code == CUDA_SUCCESS {
            return Ok(());
        }
        let (name, message) = self.describe(code);
        Err(Error::Cuda {
            code,
            name,
            message,
        })
    }

    /// Returns `(error name, human readable description)` for a `CUresult`.
    pub(crate) fn describe(&self, code: CUresult) -> (String, String) {
        let mut name = String::new();
        let mut message = String::new();
        // SAFETY: both functions only write a pointer to a driver-owned static
        // string on success; we read it only when the call succeeded and the
        // pointer is non-null.
        unsafe {
            let mut p: *const c_char = ptr::null();
            if (self.cuGetErrorName)(code, &mut p) == CUDA_SUCCESS && !p.is_null() {
                name = CStr::from_ptr(p).to_string_lossy().into_owned();
            }
            let mut p: *const c_char = ptr::null();
            if (self.cuGetErrorString)(code, &mut p) == CUDA_SUCCESS && !p.is_null() {
                message = CStr::from_ptr(p).to_string_lossy().into_owned();
            }
        }
        if name.is_empty() {
            name = fallback_error_name(code).to_string();
        }
        if message.is_empty() {
            message = "unknown CUDA driver error".to_string();
        }
        (name, message)
    }
}

fn fallback_error_name(code: CUresult) -> &'static str {
    match code {
        CUDA_SUCCESS => "CUDA_SUCCESS",
        CUDA_ERROR_INVALID_VALUE => "CUDA_ERROR_INVALID_VALUE",
        CUDA_ERROR_OUT_OF_MEMORY => "CUDA_ERROR_OUT_OF_MEMORY",
        CUDA_ERROR_NOT_INITIALIZED => "CUDA_ERROR_NOT_INITIALIZED",
        CUDA_ERROR_NO_DEVICE => "CUDA_ERROR_NO_DEVICE",
        CUDA_ERROR_INVALID_DEVICE => "CUDA_ERROR_INVALID_DEVICE",
        CUDA_ERROR_INVALID_IMAGE => "CUDA_ERROR_INVALID_IMAGE",
        CUDA_ERROR_INVALID_CONTEXT => "CUDA_ERROR_INVALID_CONTEXT",
        CUDA_ERROR_INVALID_HANDLE => "CUDA_ERROR_INVALID_HANDLE",
        CUDA_ERROR_NOT_FOUND => "CUDA_ERROR_NOT_FOUND",
        CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        _ => "CUDA_ERROR_UNKNOWN",
    }
}

static DRIVER: OnceLock<std::result::Result<Arc<CudaDriver>, String>> = OnceLock::new();

/// Returns the process-wide lazily loaded CUDA driver.
///
/// The first call opens the driver library and resolves all symbols. The
/// result (success or failure) is cached for the lifetime of the process.
pub fn cuda_driver() -> Result<Arc<CudaDriver>> {
    match DRIVER.get_or_init(|| CudaDriver::load().map(Arc::new)) {
        Ok(driver) => Ok(Arc::clone(driver)),
        Err(message) => Err(Error::DriverUnavailable(message.clone())),
    }
}

/// Returns the CUDA driver version reported by `cuDriverGetVersion`
/// (for example `12040` for CUDA 12.4).
pub fn driver_version() -> Result<i32> {
    let driver = cuda_driver()?;
    driver.init()?;
    let get_version = driver.cuDriverGetVersion.ok_or_else(|| {
        Error::Unsupported("cuDriverGetVersion is missing from this CUDA driver".to_string())
    })?;
    let mut version: c_int = 0;
    // SAFETY: valid out-pointer.
    let code = unsafe { get_version(&mut version) };
    driver.check_raw(code)?;
    Ok(version)
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

/// Hardware limits and properties queried from a CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceAttributes {
    pub max_threads_per_block: i32,
    pub max_block_dim: [i32; 3],
    pub max_grid_dim: [i32; 3],
    pub max_shared_memory_per_block: i32,
    pub max_shared_memory_per_multiprocessor: i32,
    pub max_registers_per_block: i32,
    pub max_registers_per_multiprocessor: i32,
    pub warp_size: i32,
    pub clock_rate_khz: i32,
    pub memory_clock_rate_khz: i32,
    pub memory_bus_width_bits: i32,
    pub l2_cache_size: i32,
    pub multiprocessor_count: i32,
    pub max_threads_per_multiprocessor: i32,
}

/// A CUDA device discovered through the driver API.
#[derive(Debug, Clone)]
pub struct Device {
    ordinal: usize,
    name: String,
    compute_capability: (i32, i32),
    attributes: DeviceAttributes,
}

impl Device {
    /// Enumerates all CUDA devices. Returns an empty vector when the machine
    /// has no usable CUDA device.
    pub fn list() -> Result<Vec<Device>> {
        let driver = cuda_driver()?;
        driver.init()?;
        let mut count: c_int = 0;
        // SAFETY: valid out-pointer.
        let code = unsafe { (driver.cuDeviceGetCount)(&mut count) };
        if code == CUDA_ERROR_NO_DEVICE {
            return Ok(Vec::new());
        }
        driver.check_raw(code)?;
        let mut devices = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count.max(0) as usize {
            devices.push(Device::get(ordinal)?);
        }
        Ok(devices)
    }

    /// Number of CUDA devices available to this process.
    pub fn count() -> Result<usize> {
        Ok(Self::list()?.len())
    }

    /// Queries one device by zero-based ordinal.
    pub fn get(ordinal: usize) -> Result<Device> {
        let driver = cuda_driver()?;
        driver.init()?;
        let ord = c_int::try_from(ordinal).map_err(|_| {
            Error::InvalidArgument(format!("device ordinal {ordinal} is out of range"))
        })?;
        let mut raw: CUdevice = 0;
        // SAFETY: valid out-pointer and integer ordinal.
        let code = unsafe { (driver.cuDeviceGet)(&mut raw, ord) };
        driver.check_raw(code)?;

        let mut name_buf = [0 as c_char; 256];
        // SAFETY: the buffer is valid for the given length; the driver
        // NUL-terminates the name.
        let code = unsafe {
            (driver.cuDeviceGetName)(name_buf.as_mut_ptr(), name_buf.len() as c_int, raw)
        };
        driver.check_raw(code)?;
        // SAFETY: the driver guarantees NUL termination within the buffer.
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let attr = |attribute: c_int| -> i32 {
            let mut value: c_int = 0;
            // SAFETY: valid out-pointer; on error we fall back to 0.
            let code = unsafe { (driver.cuDeviceGetAttribute)(&mut value, attribute, raw) };
            if code == CUDA_SUCCESS {
                value
            } else {
                0
            }
        };

        let compute_capability = (
            attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
            attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        );
        let attributes = DeviceAttributes {
            max_threads_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).max(1),
            max_block_dim: [
                attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X),
                attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y),
                attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z),
            ],
            max_grid_dim: [
                attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X),
                attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y),
                attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z),
            ],
            max_shared_memory_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK),
            max_shared_memory_per_multiprocessor: attr(
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            ),
            max_registers_per_block: attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK),
            max_registers_per_multiprocessor: attr(
                CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
            ),
            warp_size: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE),
            clock_rate_khz: attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE),
            memory_clock_rate_khz: attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE),
            memory_bus_width_bits: attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH),
            l2_cache_size: attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
            multiprocessor_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
            max_threads_per_multiprocessor: attr(
                CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
            ),
        };

        Ok(Device {
            ordinal,
            name,
            compute_capability,
            attributes,
        })
    }

    /// Zero-based device ordinal.
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Marketing name reported by the driver, e.g. `NVIDIA GeForce RTX 4070 Laptop GPU`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// All queried hardware attributes.
    pub fn attributes(&self) -> &DeviceAttributes {
        &self.attributes
    }

    /// Compute capability as `(major, minor)`, e.g. `(8, 9)` for Ada / RTX 40.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.compute_capability
    }

    /// Streaming multiprocessor count.
    pub fn multiprocessor_count(&self) -> i32 {
        self.attributes.multiprocessor_count
    }

    /// Theoretical peak global-memory bandwidth in GB/s:
    /// `memory_clock_khz * 1e3 * 2 (DDR) * bus_width_bits / 8 / 1e9`.
    pub fn peak_memory_bandwidth_gbps(&self) -> f64 {
        let a = &self.attributes;
        (a.memory_clock_rate_khz as f64) * 1e3 * 2.0 * (a.memory_bus_width_bits as f64) / 8.0
            / 1e9
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (ordinal {}, compute capability {}.{}, {} SMs)",
            self.name,
            self.ordinal,
            self.compute_capability.0,
            self.compute_capability.1,
            self.attributes.multiprocessor_count
        )
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// Shared owner of the device's primary context.
pub(crate) struct ContextInner {
    driver: Arc<CudaDriver>,
    device: Device,
    raw: CUcontext,
}

// SAFETY: ContextInner owns one retained reference to the primary context.
// Every operation that touches the context first binds it to the calling
// thread via make_current(); the CUDA driver serialises concurrent calls.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl ContextInner {
    pub(crate) fn driver(&self) -> &Arc<CudaDriver> {
        &self.driver
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Makes this context current on the calling thread.
    pub(crate) fn make_current(&self) -> Result<()> {
        let driver = &self.driver;
        if let Some(get_current) = driver.cuCtxGetCurrent {
            let mut current: CUcontext = ptr::null_mut();
            // SAFETY: valid out-pointer.
            let code = unsafe { get_current(&mut current) };
            driver.check_raw(code)?;
            if current == self.raw {
                return Ok(());
            }
        }
        // SAFETY: self.raw is a valid retained context handle.
        let code = unsafe { (driver.cuCtxSetCurrent)(self.raw) };
        driver.check_raw(code)
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        // SAFETY: the context is current on this thread.
        let code = unsafe { (self.driver.cuCtxSynchronize)() };
        self.driver.check_raw(code)
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        let driver = &self.driver;
        // Unbind the context from this thread before releasing our reference
        // so the primary context can actually be destroyed.
        if let Some(get_current) = driver.cuCtxGetCurrent {
            let mut current: CUcontext = ptr::null_mut();
            // SAFETY: valid out-pointer.
            let code = unsafe { get_current(&mut current) };
            if code == CUDA_SUCCESS && current == self.raw {
                // SAFETY: binds "no context" to the current thread.
                unsafe {
                    (driver.cuCtxSetCurrent)(ptr::null_mut());
                }
            }
        }
        // SAFETY: balances cuDevicePrimaryCtxRetain performed in Context::new.
        unsafe {
            (driver.cuDevicePrimaryCtxRelease)(self.device.ordinal as CUdevice);
        }
    }
}

/// Free (and total) device memory reported by `cuMemGetInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free_bytes: usize,
    pub total_bytes: usize,
}

/// A CUDA context (a retained reference to a device's primary context).
///
/// Cloning a `Context` is cheap and shares the same underlying context.
/// Dropping the last clone synchronises nothing implicitly, but frees all
/// remaining device allocations first because buffers, modules and streams
/// keep their own `Arc` to the context.
#[derive(Clone)]
pub struct Context {
    inner: Arc<ContextInner>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("device", &self.inner.device.name())
            .field("ordinal", &self.inner.device.ordinal())
            .finish()
    }
}

impl Context {
    /// Creates (or retains) the primary context of `device_ordinal` and makes
    /// it current on the calling thread.
    pub fn new(device_ordinal: usize) -> Result<Context> {
        let driver = cuda_driver()?;
        driver.init()?;
        let device = Device::get(device_ordinal)?;
        let mut raw: CUcontext = ptr::null_mut();
        // SAFETY: valid out-pointer and device ordinal.
        let code =
            unsafe { (driver.cuDevicePrimaryCtxRetain)(&mut raw, device.ordinal as CUdevice) };
        driver.check_raw(code)?;
        let inner = Arc::new(ContextInner {
            driver,
            device,
            raw,
        });
        inner.make_current()?;
        Ok(Context { inner })
    }

    /// The device this context belongs to.
    pub fn device(&self) -> &Device {
        &self.inner.device
    }

    /// Blocks until all work in this context (all streams) has completed.
    pub fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    /// Queries free and total device memory.
    pub fn memory_info(&self) -> Result<MemoryInfo> {
        let driver = self.inner.driver();
        let get_info = driver.cuMemGetInfo.ok_or_else(|| {
            Error::Unsupported("cuMemGetInfo_v2 is missing from this CUDA driver".to_string())
        })?;
        self.inner.make_current()?;
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        // SAFETY: valid out-pointers and a current context.
        let code = unsafe { get_info(&mut free_bytes, &mut total_bytes) };
        driver.check_raw(code)?;
        Ok(MemoryInfo {
            free_bytes,
            total_bytes,
        })
    }

    /// Creates a new stream (created with default flags, i.e. non-blocking
    /// with respect to the legacy default stream is *not* requested).
    pub fn create_stream(&self) -> Result<Stream> {
        Stream::new(self)
    }

    /// Allocates `len` elements of `T` in device memory (uninitialised).
    pub fn alloc<T: DevicePod>(&self, len: usize) -> Result<DeviceBuffer<T>> {
        DeviceBuffer::allocate(self, len)
    }

    /// Validates and JIT-compiles a PTX module with default options.
    pub fn load_module(&self, ptx: &str) -> Result<Module> {
        Module::from_ptx(self, ptx)
    }

    /// Validates and JIT-compiles a PTX module with explicit JIT options.
    pub fn load_module_with_options(&self, ptx: &str, options: &LoadOptions) -> Result<Module> {
        Module::from_ptx_with_options(self, ptx, options)
    }

    /// Reads a `.ptx` file from disk and JIT-compiles it.
    pub fn load_module_file(&self, path: impl AsRef<Path>) -> Result<Module> {
        Module::from_ptx_file(self, path)
    }
}

// ---------------------------------------------------------------------------
// Kernel arguments
// ---------------------------------------------------------------------------

/// Opaque argument buffer used by [`KernelParam::encode`].
///
/// Every kernel argument occupies one 8-byte slot. Scalar values are stored
/// in the low bytes of the slot (the host and the GPU are little-endian), so
/// a pointer to the slot is a valid pointer to the scalar value that
/// `cuLaunchKernel` expects. Callers normally never touch this type directly.
#[derive(Debug, Clone, Default)]
pub struct ArgList {
    words: Vec<u64>,
}

impl ArgList {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of encoded arguments (slots).
    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn push_u32(&mut self, value: u32) {
        self.words.push(u64::from(value));
    }

    pub fn push_i32(&mut self, value: i32) {
        self.words.push(u64::from(value as u32));
    }

    pub fn push_u64(&mut self, value: u64) {
        self.words.push(value);
    }

    pub fn push_i64(&mut self, value: i64) {
        self.words.push(value as u64);
    }

    pub fn push_f32(&mut self, value: f32) {
        self.words.push(u64::from(value.to_bits()));
    }

    pub fn push_f64(&mut self, value: f64) {
        self.words.push(value.to_bits());
    }
}

/// Types that can be passed to [`Kernel::launch`] / [`Kernel::launch_on`].
///
/// Implemented for the scalar types (`u8`, `u16`, `u32`, `u64`, `i8`, `i16`,
/// `i32`, `i64`, `f32`, `f64`) and for [`DeviceBuffer<T>`], which passes its
/// device pointer. The encoded bytes must match the kernel's `.param`
/// declaration; the argument *count* is checked against the parsed PTX entry
/// signature, the types are the caller's responsibility (as with every CUDA
/// launcher at this level).
pub trait KernelParam {
    /// Appends this argument to `args`.
    fn encode(&self, args: &mut ArgList);
}

impl KernelParam for u8 {
    fn encode(&self, args: &mut ArgList) {
        args.words.push(u64::from(*self));
    }
}

impl KernelParam for u16 {
    fn encode(&self, args: &mut ArgList) {
        args.words.push(u64::from(*self));
    }
}

impl KernelParam for u32 {
    fn encode(&self, args: &mut ArgList) {
        args.push_u32(*self);
    }
}

impl KernelParam for u64 {
    fn encode(&self, args: &mut ArgList) {
        args.push_u64(*self);
    }
}

impl KernelParam for i8 {
    fn encode(&self, args: &mut ArgList) {
        args.words.push(u64::from(*self as u8));
    }
}

impl KernelParam for i16 {
    fn encode(&self, args: &mut ArgList) {
        args.words.push(u64::from(*self as u16));
    }
}

impl KernelParam for i32 {
    fn encode(&self, args: &mut ArgList) {
        args.push_i32(*self);
    }
}

impl KernelParam for i64 {
    fn encode(&self, args: &mut ArgList) {
        args.push_i64(*self);
    }
}

impl KernelParam for f32 {
    fn encode(&self, args: &mut ArgList) {
        args.push_f32(*self);
    }
}

impl KernelParam for f64 {
    fn encode(&self, args: &mut ArgList) {
        args.push_f64(*self);
    }
}

impl<T: DevicePod> KernelParam for DeviceBuffer<T> {
    fn encode(&self, args: &mut ArgList) {
        args.push_u64(self.device_ptr());
    }
}

// ---------------------------------------------------------------------------
// Launch configuration
// ---------------------------------------------------------------------------

/// A 3-D grid or block dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl Dim3 {
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// One-dimensional dimension `(x, 1, 1)`.
    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

    /// Two-dimensional dimension `(x, y, 1)`.
    pub const fn d2(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }

    /// Total number of threads in one block for this dimension.
    pub const fn product(self) -> u64 {
        self.x as u64 * self.y as u64 * self.z as u64
    }
}

impl Default for Dim3 {
    fn default() -> Self {
        Self::d1(1)
    }
}

/// Typed grid/block/shared-memory description of a kernel launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchConfig {
    pub grid: Dim3,
    pub block: Dim3,
    /// Dynamic shared memory requested from the driver, in bytes.
    pub shared_mem_bytes: u32,
}

impl LaunchConfig {
    /// Creates a configuration with no dynamic shared memory.
    pub const fn new(grid: Dim3, block: Dim3) -> Self {
        Self {
            grid,
            block,
            shared_mem_bytes: 0,
        }
    }

    /// Sets the dynamic shared memory size in bytes.
    pub const fn with_shared_mem(mut self, bytes: u32) -> Self {
        self.shared_mem_bytes = bytes;
        self
    }

    /// Builds a 1-D configuration that covers `num_elements` elements with
    /// `block_size` threads per block.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLaunchConfig`] when `num_elements == 0`,
    /// `block_size == 0`, or when the resulting grid would exceed CUDA's
    /// maximum 1-D grid size (`2^31 - 1` blocks).
    pub fn for_1d(num_elements: usize, block_size: u32) -> Result<Self> {
        if block_size == 0 {
            return Err(Error::InvalidLaunchConfig(
                "block size must be at least 1 thread".to_string(),
            ));
        }
        if num_elements == 0 {
            return Err(Error::InvalidLaunchConfig(
                "number of elements must be at least 1 (nothing to launch)".to_string(),
            ));
        }
        let blocks = num_elements.div_ceil(block_size as usize);
        if blocks > 0x7FFF_FFFF {
            return Err(Error::InvalidLaunchConfig(format!(
                "{num_elements} elements with block size {block_size} needs {blocks} blocks, exceeding the maximum 1-D grid size 2147483647"
            )));
        }
        Ok(Self::new(Dim3::d1(blocks as u32), Dim3::d1(block_size)))
    }

    /// Total number of threads per block.
    pub fn threads_per_block(&self) -> u64 {
        self.block.product()
    }

    /// Total number of blocks.
    pub fn total_blocks(&self) -> u64 {
        self.grid.product()
    }

    /// Checks this configuration against the device's hardware limits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidLaunchConfig`] describing the first violated
    /// limit (zero dimension, block dimension larger than the device maximum,
    /// more than `max_threads_per_block` threads, grid dimension larger than
    /// the device maximum, or dynamic shared memory larger than the device's
    /// default per-block limit of 48 KiB).
    pub fn validate(&self, device: &Device) -> Result<()> {
        let limits = &device.attributes;
        let (block, grid) = (self.block, self.grid);

        if block.x == 0 || block.y == 0 || block.z == 0 {
            return Err(Error::InvalidLaunchConfig(format!(
                "block dimensions must all be at least 1, got ({}, {}, {})",
                block.x, block.y, block.z
            )));
        }
        if grid.x == 0 || grid.y == 0 || grid.z == 0 {
            return Err(Error::InvalidLaunchConfig(format!(
                "grid dimensions must all be at least 1, got ({}, {}, {})",
                grid.x, grid.y, grid.z
            )));
        }

        let max_block = limits.max_block_dim;
        for (axis, (value, max)) in [
            ("x", (block.x, max_block[0])),
            ("y", (block.y, max_block[1])),
            ("z", (block.z, max_block[2])),
        ] {
            if max > 0 && value > max as u32 {
                return Err(Error::InvalidLaunchConfig(format!(
                    "block.{axis} = {value} exceeds the device limit {max} (maximum block dimensions are {} x {} x {})",
                    max_block[0], max_block[1], max_block[2]
                )));
            }
        }

        let threads = block.product();
        let max_threads = limits.max_threads_per_block.max(1) as u64;
        if threads > max_threads {
            return Err(Error::InvalidLaunchConfig(format!(
                "block has {threads} threads ({} x {} x {}) but the device supports at most {max_threads} threads per block",
                block.x, block.y, block.z
            )));
        }

        let max_grid = limits.max_grid_dim;
        for (axis, (value, max)) in [
            ("x", (grid.x, max_grid[0])),
            ("y", (grid.y, max_grid[1])),
            ("z", (grid.z, max_grid[2])),
        ] {
            if max > 0 && value > max as u32 {
                return Err(Error::InvalidLaunchConfig(format!(
                    "grid.{axis} = {value} exceeds the device limit {max}"
                )));
            }
        }

        let shared_limit = limits.max_shared_memory_per_block.max(0) as u32;
        if self.shared_mem_bytes > shared_limit {
            return Err(Error::InvalidLaunchConfig(format!(
                "requested {} bytes of dynamic shared memory but the device's default per-block limit is {} bytes (larger opt-in sizes are not supported)",
                self.shared_mem_bytes, shared_limit
            )));
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Module loading
// ---------------------------------------------------------------------------

/// Options controlling how PTX is handed to the driver's JIT.
///
/// The defaults only enable error- and info-log capture (16 KiB each); no
/// optimisation or register options are forced, so the driver's defaults
/// apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadOptions {
    /// `CU_JIT_OPTIMIZATION_LEVEL`, 0..=3 (higher is slower to compile, faster
    /// to run). `None` lets the driver choose.
    pub optimization_level: Option<u8>,
    /// `CU_JIT_MAX_REGISTERS`: maximum registers per thread (`None` = no cap).
    pub max_registers: Option<u32>,
    /// Enables `CU_JIT_LOG_VERBOSE` so the info log receives JIT details.
    pub verbose_log: bool,
    /// Capacity of the `CU_JIT_ERROR_LOG_BUFFER` in bytes (0 disables it).
    pub error_log_bytes: usize,
    /// Capacity of the `CU_JIT_INFO_LOG_BUFFER` in bytes (0 disables it).
    pub info_log_bytes: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            optimization_level: None,
            max_registers: None,
            verbose_log: false,
            error_log_bytes: DEFAULT_JIT_LOG_BYTES,
            info_log_bytes: DEFAULT_JIT_LOG_BYTES,
        }
    }
}

impl LoadOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_optimization_level(mut self, level: u8) -> Self {
        self.optimization_level = Some(level);
        self
    }

    pub fn with_max_registers(mut self, registers: u32) -> Self {
        self.max_registers = Some(registers);
        self
    }

    pub fn with_verbose_log(mut self, verbose: bool) -> Self {
        self.verbose_log = verbose;
        self
    }

    pub fn with_error_log_bytes(mut self, bytes: usize) -> Self {
        self.error_log_bytes = bytes;
        self
    }

    pub fn with_info_log_bytes(mut self, bytes: usize) -> Self {
        self.info_log_bytes = bytes;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(level) = self.optimization_level {
            if level > 3 {
                return Err(Error::InvalidArgument(format!(
                    "JIT optimization level must be in 0..=3, got {level}"
                )));
            }
        }
        Ok(())
    }
}

fn c_buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim_end().to_string()
}

/// A JIT-compiled PTX module loaded into a [`Context`].
///
/// Dropping the module calls `cuModuleUnload`; kernels borrowed from it
/// cannot outlive it.
pub struct Module {
    ctx: Arc<ContextInner>,
    raw: CUmodule,
    info: PtxInfo,
    info_log: String,
    error_log: String,
}

// SAFETY: every call into the driver through Module first binds its context
// to the calling thread; the handle itself is only unloaded in Drop.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl fmt::Debug for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Module")
            .field("entries", &self.info.entry_names())
            .field("target", &self.info.target)
            .field("address_size", &self.info.address_size)
            .field("info_log", &self.info_log)
            .field("error_log", &self.error_log)
            .finish()
    }
}

impl Module {
    /// Validates `ptx` and loads it with default [`LoadOptions`].
    pub fn from_ptx(ctx: &Context, ptx: &str) -> Result<Module> {
        Module::from_ptx_with_options(ctx, ptx, &LoadOptions::default())
    }

    /// Validates `ptx` and loads it through `cuModuleLoadDataEx` with the
    /// given JIT options and log buffers.
    ///
    /// # Errors
    ///
    /// * [`Error::PtxValidation`] - static validation failed (nothing was sent
    ///   to the driver);
    /// * [`Error::InvalidArgument`] - invalid option;
    /// * [`Error::JitCompilation`] - the driver's JIT rejected the module;
    ///   `error_log` contains the captured `ptxas` diagnostics;
    /// * [`Error::Cuda`] - any other non-zero `CUresult`.
    pub fn from_ptx_with_options(ctx: &Context, ptx: &str, options: &LoadOptions) -> Result<Module> {
        let info = validate_ptx(ptx)?;
        options.validate()?;
        let image = CString::new(ptx).map_err(|_| {
            Error::InvalidArgument("PTX source contains an interior NUL byte".to_string())
        })?;

        let inner = &ctx.inner;
        inner.make_current()?;
        let driver = inner.driver();

        // Fixed-size buffers: their addresses are handed to the driver and
        // must stay valid (and unmoved) until cuModuleLoadDataEx returns.
        let mut error_log = vec![0u8; options.error_log_bytes];
        let mut info_log = vec![0u8; options.info_log_bytes];

        // CUjit_option is a 4-byte enum; optionValues is an array of void*.
        let mut jit_options: Vec<c_int> = Vec::new();
        let mut jit_values: Vec<*mut c_void> = Vec::new();
        {
            let mut push_option = |option: c_int, value: usize| {
                jit_options.push(option);
                jit_values.push(value as *mut c_void);
            };
            if let Some(level) = options.optimization_level {
                push_option(CU_JIT_OPTIMIZATION_LEVEL, level as usize);
            }
            if let Some(registers) = options.max_registers {
                push_option(CU_JIT_MAX_REGISTERS, registers as usize);
            }
            if options.verbose_log {
                push_option(CU_JIT_LOG_VERBOSE, 1);
            }
            if !error_log.is_empty() {
                push_option(CU_JIT_ERROR_LOG_BUFFER, error_log.as_mut_ptr() as usize);
                push_option(CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, error_log.len());
            }
            if !info_log.is_empty() {
                push_option(CU_JIT_INFO_LOG_BUFFER, info_log.as_mut_ptr() as usize);
                push_option(CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, info_log.len());
            }
        }

        let mut raw: CUmodule = ptr::null_mut();
        // SAFETY: `image` is a NUL-terminated PTX string; the option arrays
        // and log buffers outlive the call and match the driver ABI.
        let code = if let Some(load_ex) = driver.cuModuleLoadDataEx {
            unsafe {
                load_ex(
                    &mut raw,
                    image.as_ptr() as *const c_void,
                    jit_options.len() as c_uint,
                    jit_options.as_ptr(),
                    jit_values.as_mut_ptr(),
                )
            }
        } else {
            // Very old driver without cuModuleLoadDataEx: load without options.
            let load = driver
                .cuModuleLoadData
                .expect("at least one of cuModuleLoadData / cuModuleLoadDataEx is present");
            unsafe { load(&mut raw, image.as_ptr() as *const c_void) }
        };

        let error_log_text = c_buf_to_string(&error_log);
        let info_log_text = c_buf_to_string(&info_log);

        if code != CUDA_SUCCESS {
            let (name, message) = driver.describe(code);
            return Err(Error::JitCompilation {
                code,
                name,
                error_log: if error_log_text.is_empty() {
                    format!("(the driver returned no error log: {message})")
                } else {
                    error_log_text
                },
            });
        }

        Ok(Module {
            ctx: Arc::clone(&ctx.inner),
            raw,
            info,
            info_log: info_log_text,
            error_log: error_log_text,
        })
    }

    /// Reads a PTX file and loads it with default options.
    pub fn from_ptx_file(ctx: &Context, path: impl AsRef<Path>) -> Result<Module> {
        Module::from_ptx_file_with_options(ctx, path, &LoadOptions::default())
    }

    /// Reads a PTX file and loads it with explicit JIT options.
    pub fn from_ptx_file_with_options(
        ctx: &Context,
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<Module> {
        let source = std::fs::read_to_string(path)?;
        Module::from_ptx_with_options(ctx, &source, options)
    }

    /// Metadata extracted from the PTX source (version, target, entries).
    pub fn ptx_info(&self) -> &PtxInfo {
        &self.info
    }

    /// Contents of the `CU_JIT_INFO_LOG_BUFFER` after loading (may be empty).
    pub fn info_log(&self) -> &str {
        &self.info_log
    }

    /// Contents of the `CU_JIT_ERROR_LOG_BUFFER` after a successful load
    /// (normally empty).
    pub fn error_log(&self) -> &str {
        &self.error_log
    }

    /// Resolves an exported kernel by name (`cuModuleGetFunction`).
    ///
    /// # Errors
    ///
    /// [`Error::KernelNotFound`] when the module has no entry with that name,
    /// [`Error::InvalidArgument`] when `name` is empty or contains a NUL byte.
    pub fn kernel(&self, name: &str) -> Result<Kernel<'_>> {
        if name.is_empty() {
            return Err(Error::InvalidArgument(
                "kernel name must not be empty".to_string(),
            ));
        }
        let c_name = CString::new(name).map_err(|_| {
            Error::InvalidArgument("kernel name contains an interior NUL byte".to_string())
        })?;
        let driver = self.ctx.driver();
        self.ctx.make_current()?;

        let mut raw: CUfunction = ptr::null_mut();
        // SAFETY: module handle is valid while `self` is alive; c_name is a
        // valid NUL-terminated string.
        let code = unsafe { (driver.cuModuleGetFunction)(&mut raw, self.raw, c_name.as_ptr()) };
        if code == CUDA_ERROR_NOT_FOUND {
            return Err(Error::KernelNotFound {
                name: name.to_string(),
            });
        }
        driver.check_raw(code)?;

        let entry: Option<&EntryInfo> = self.info.entry(name);
        let params: Vec<ParamInfo> = entry.map(|e| e.params.clone()).unwrap_or_default();
        let param_count = entry.map(|e| e.params.len());
        Ok(Kernel {
            module: self,
            raw,
            name: name.to_string(),
            params,
            param_count,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let driver = self.ctx.driver();
            let _ = self.ctx.make_current();
            // SAFETY: `raw` came from a successful cuModuleLoadData(Ex) and is
            // unloaded exactly once.
            unsafe {
                (driver.cuModuleUnload)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel
// ---------------------------------------------------------------------------

/// A kernel function resolved from a [`Module`]. Borrows the module so it can
/// never outlive it.
pub struct Kernel<'m> {
    module: &'m Module,
    raw: CUfunction,
    name: String,
    params: Vec<ParamInfo>,
    param_count: Option<usize>,
}

// SAFETY: launches bind the owning context on the calling thread first and
// the kernel handle stays valid for as long as the borrowed Module is alive.
unsafe impl Send for Kernel<'_> {}
unsafe impl Sync for Kernel<'_> {}

impl fmt::Debug for Kernel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name)
            .field("params", &self.params)
            .finish()
    }
}

impl<'m> Kernel<'m> {
    /// Kernel name as exported by the module.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Parameters extracted from the PTX `.entry` signature.
    pub fn params(&self) -> &[ParamInfo] {
        &self.params
    }

    /// Number of parameters the PTX `.entry` declares, if it could be parsed.
    pub fn param_count(&self) -> Option<usize> {
        self.param_count
    }

    fn func_attribute(&self, attribute: c_int) -> Option<i32> {
        let driver = self.module.ctx.driver();
        let get = driver.cuFuncGetAttribute?;
        self.module.ctx.make_current().ok()?;
        let mut value: c_int = 0;
        // SAFETY: valid function handle and out-pointer.
        let code = unsafe { get(&mut value, attribute, self.raw) };
        (code == CUDA_SUCCESS).then_some(value)
    }

    /// Registers per thread used by the JIT-compiled kernel (`CU_FUNC_ATTRIBUTE_NUM_REGS`).
    pub fn num_registers(&self) -> Option<i32> {
        self.func_attribute(CU_FUNC_ATTRIBUTE_NUM_REGS)
    }

    /// Static shared memory per block in bytes (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`).
    pub fn shared_size_bytes(&self) -> Option<i32> {
        self.func_attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
    }

    /// Local memory per thread in bytes (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`).
    pub fn local_size_bytes(&self) -> Option<i32> {
        self.func_attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
    }

    /// Maximum threads per block for this kernel (`CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK`).
    pub fn max_threads_per_block(&self) -> Option<i32> {
        self.func_attribute(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    }

    fn build_args(&self, args: &[&dyn KernelParam]) -> Result<(ArgList, Vec<*mut c_void>)> {
        if let Some(expected) = self.param_count {
            if args.len() != expected {
                let names = self
                    .params
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Error::InvalidArgument(format!(
                    "kernel '{}' expects {} argument(s) ({names}) but {} {} supplied",
                    self.name,
                    expected,
                    args.len(),
                    if args.len() == 1 { "was" } else { "were" }
                )));
            }
        }

        let mut list = ArgList::new();
        for arg in args {
            arg.encode(&mut list);
        }
        // Pointers are computed after the vector is fully built so the heap
        // buffer never moves again while the driver reads the arguments.
        let ptrs = list
            .words
            .iter_mut()
            .map(|word| word as *mut u64 as *mut c_void)
            .collect();
        Ok((list, ptrs))
    }

    fn launch_raw(
        &self,
        config: &LaunchConfig,
        args: &[&dyn KernelParam],
        stream: CUstream,
    ) -> Result<()> {
        let ctx = &self.module.ctx;
        let driver = ctx.driver();
        ctx.make_current()?;
        config.validate(ctx.device())?;

        let (_arg_storage, mut arg_ptrs) = self.build_args(args)?;
        let params_ptr = if arg_ptrs.is_empty() {
            ptr::null_mut()
        } else {
            arg_ptrs.as_mut_ptr()
        };

        // SAFETY: all handles belong to the current context; the argument
        // pointers point into `_arg_storage`, which outlives this call.
        let code = unsafe {
            (driver.cuLaunchKernel)(
                self.raw,
                config.grid.x,
                config.grid.y,
                config.grid.z,
                config.block.x,
                config.block.y,
                config.block.z,
                config.shared_mem_bytes,
                stream,
                params_ptr,
                ptr::null_mut(),
            )
        };
        driver.check_raw(code)
    }

    /// Launches the kernel on the legacy default stream and waits for the
    /// whole context to finish before returning.
    ///
    /// Because the call is synchronous, errors raised while the kernel runs
    /// are reported here and every borrowed buffer is guaranteed to stay
    /// valid until the kernel has completed.
    pub fn launch(&self, config: &LaunchConfig, args: &[&dyn KernelParam]) -> Result<()> {
        self.launch_raw(config, args, ptr::null_mut())?;
        self.module.ctx.synchronize()
    }

    /// Launches the kernel asynchronously on `stream`.
    ///
    /// The returned [`StreamGuard`] borrows the kernel, the stream and the
    /// encoded arguments until it is dropped or [`StreamGuard::synchronize`]
    /// is called, so the referenced device buffers cannot be freed while the
    /// kernel may still be reading or writing them.
    ///
    /// # Errors
    ///
    /// In addition to the errors of [`Kernel::launch`], returns
    /// [`Error::InvalidArgument`] when `stream` belongs to a different
    /// context than this kernel's module.
    pub fn launch_on<'a>(
        &'a self,
        config: &LaunchConfig,
        stream: &'a Stream,
        args: &'a [&'a dyn KernelParam],
    ) -> Result<StreamGuard<'a>> {
        if !Arc::ptr_eq(&self.module.ctx, &stream.ctx) {
            return Err(Error::InvalidArgument(
                "stream was created from a different CUDA context than the kernel's module"
                    .to_string(),
            ));
        }
        self.launch_raw(config, args, stream.raw)?;
        Ok(StreamGuard {
            stream,
            finished: false,
            _borrow: PhantomData,
        })
    }
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

/// A CUDA stream belonging to a [`Context`].
///
/// Dropping a stream synchronises it and then destroys it, so pending work
/// launched on it (through [`Kernel::launch_on`]) is complete before the
/// stream disappears.
pub struct Stream {
    ctx: Arc<ContextInner>,
    raw: CUstream,
}

// SAFETY: every driver call binds the owning context on the calling thread;
// the stream handle is only destroyed in Drop after synchronising.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stream").field("raw", &self.raw).finish()
    }
}

impl Stream {
    /// Creates a new stream in `ctx` with default flags.
    pub fn new(ctx: &Context) -> Result<Stream> {
        let inner = &ctx.inner;
        inner.make_current()?;
        let driver = inner.driver();
        let mut raw: CUstream = ptr::null_mut();
        // SAFETY: valid out-pointer; CU_STREAM_DEFAULT == 0.
        let code = unsafe { (driver.cuStreamCreate)(&mut raw, 0) };
        driver.check_raw(code)?;
        Ok(Stream {
            ctx: Arc::clone(inner),
            raw,
        })
    }

    /// Waits until all work previously queued on this stream has completed.
    pub fn synchronize(&self) -> Result<()> {
        let driver = self.ctx.driver();
        self.ctx.make_current()?;
        // SAFETY: `raw` is a valid stream handle owned by `self`.
        let code = unsafe { (driver.cuStreamSynchronize)(self.raw) };
        driver.check_raw(code)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let driver = self.ctx.driver();
            let _ = self.ctx.make_current();
            // SAFETY: synchronise first so queued kernels complete while all
            // buffers they use are still alive (the guard borrows prevent
            // earlier drops, this is a second line of defence), then destroy.
            unsafe {
                let _ = (driver.cuStreamSynchronize)(self.raw);
                let _ = (driver.cuStreamDestroy)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// RAII guard returned by [`Kernel::launch_on`].
///
/// It borrows the stream, the kernel and the argument list for `'a`. Dropping
/// the guard synchronises the stream, so buffers passed to the kernel cannot
/// be dropped while the kernel might still be using them.
pub struct StreamGuard<'a> {
    stream: &'a Stream,
    finished: bool,
    _borrow: PhantomData<&'a ()>,
}

impl fmt::Debug for StreamGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamGuard")
            .field("finished", &self.finished)
            .finish()
    }
}

impl StreamGuard<'_> {
    /// Synchronises the stream, reports any error and marks the guard as
    /// finished so `Drop` does not synchronise a second time.
    pub fn synchronize(mut self) -> Result<()> {
        let result = self.stream.synchronize();
        self.finished = true;
        result
    }
}

impl Drop for StreamGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.stream.synchronize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_device() -> Device {
        Device {
            ordinal: 0,
            name: "Synthetic GPU".to_string(),
            compute_capability: (8, 9),
            attributes: DeviceAttributes {
                max_threads_per_block: 1024,
                max_block_dim: [1024, 1024, 64],
                max_grid_dim: [2_147_483_647, 65535, 65535],
                max_shared_memory_per_block: 48 * 1024,
                max_shared_memory_per_multiprocessor: 100 * 1024,
                max_registers_per_block: 65536,
                max_registers_per_multiprocessor: 65536,
                warp_size: 32,
                clock_rate_khz: 1_605_000,
                memory_clock_rate_khz: 8_001_000,
                memory_bus_width_bits: 128,
                l2_cache_size: 32 * 1024 * 1024,
                multiprocessor_count: 36,
                max_threads_per_multiprocessor: 1536,
            },
        }
    }

    #[test]
    fn for_1d_rounds_up_to_whole_blocks() {
        let cfg = LaunchConfig::for_1d(1000, 256).unwrap();
        assert_eq!(cfg.grid, Dim3::new(4, 1, 1));
        assert_eq!(cfg.block, Dim3::new(256, 1, 1));
        assert_eq!(cfg.shared_mem_bytes, 0);
        assert_eq!(cfg.total_blocks(), 4);
        assert_eq!(cfg.threads_per_block(), 256);

        let exact = LaunchConfig::for_1d(1024, 256).unwrap();
        assert_eq!(exact.grid.x, 4);

        let one = LaunchConfig::for_1d(1, 256).unwrap();
        assert_eq!(one.grid.x, 1);
        let big = LaunchConfig::for_1d(1 << 20, 256).unwrap();
        assert_eq!(big.grid.x, 4096);
    }

    #[test]
    fn for_1d_rejects_zero_and_overflowing_grids() {
        assert!(matches!(
            LaunchConfig::for_1d(0, 256),
            Err(Error::InvalidLaunchConfig(_))
        ));
        assert!(matches!(
            LaunchConfig::for_1d(10, 0),
            Err(Error::InvalidLaunchConfig(_))
        ));
        // 2^31 blocks of size 1 is one too many.
        let too_many = (0x7FFF_FFFFusize) + 1;
        assert!(matches!(
            LaunchConfig::for_1d(too_many, 1),
            Err(Error::InvalidLaunchConfig(_))
        ));
        // Exactly 2^31 - 1 blocks is the largest legal 1-D grid.
        let max = LaunchConfig::for_1d(0x7FFF_FFFF, 1).unwrap();
        assert_eq!(max.grid.x, 0x7FFF_FFFF);
    }

    #[test]
    fn with_shared_mem_sets_bytes() {
        let cfg = LaunchConfig::new(Dim3::d1(2), Dim3::d1(64)).with_shared_mem(4096);
        assert_eq!(cfg.shared_mem_bytes, 4096);
    }

    #[test]
    fn validate_accepts_reasonable_configs() {
        let dev = synthetic_device();
        assert!(LaunchConfig::for_1d(1 << 20, 256).unwrap().validate(&dev).is_ok());
        assert!(LaunchConfig::new(Dim3::new(65535, 65535, 65535), Dim3::new(1024, 1, 1))
            .validate(&dev)
            .is_ok());
        assert!(LaunchConfig::new(Dim3::d2(10, 10), Dim3::new(32, 32, 1))
            .with_shared_mem(48 * 1024)
            .validate(&dev)
            .is_ok());
    }

    #[test]
    fn validate_rejects_zero_dimensions() {
        let dev = synthetic_device();
        let zero_block = LaunchConfig::new(Dim3::d1(1), Dim3::new(256, 0, 1));
        let err = zero_block.validate(&dev).unwrap_err();
        assert!(matches!(err, Error::InvalidLaunchConfig(_)));
        assert!(err.to_string().contains("block dimensions"), "{err}");

        let zero_grid = LaunchConfig::new(Dim3::new(1, 0, 1), Dim3::d1(256));
        let err = zero_grid.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("grid dimensions"), "{err}");
    }

    #[test]
    fn validate_rejects_block_and_grid_limits() {
        let dev = synthetic_device();

        let too_wide = LaunchConfig::new(Dim3::d1(1), Dim3::new(2048, 1, 1));
        let err = too_wide.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("block.x = 2048"), "{err}");

        let too_deep = LaunchConfig::new(Dim3::d1(1), Dim3::new(32, 32, 128));
        let err = too_deep.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("block.z = 128"), "{err}");

        let too_many_threads = LaunchConfig::new(Dim3::d1(1), Dim3::new(1024, 2, 1));
        let err = too_many_threads.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("2048 threads"), "{err}");

        let grid_y = LaunchConfig::new(Dim3::new(1, 65536, 1), Dim3::d1(256));
        let err = grid_y.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("grid.y = 65536"), "{err}");

        let grid_x = LaunchConfig::new(Dim3::new(0x8000_0000, 1, 1), Dim3::d1(256));
        let err = grid_x.validate(&dev).unwrap_err();
        assert!(err.to_string().contains("grid.x"), "{err}");
    }

    #[test]
    fn validate_rejects_excessive_shared_memory() {
        let dev = synthetic_device();
        let ok = LaunchConfig::for_1d(64, 64)
            .unwrap()
            .with_shared_mem(48 * 1024);
        assert!(ok.validate(&dev).is_ok());

        let too_much = LaunchConfig::for_1d(64, 64)
            .unwrap()
            .with_shared_mem(48 * 1024 + 1);
        let err = too_much.validate(&dev).unwrap_err();
        assert!(matches!(err, Error::InvalidLaunchConfig(_)));
        assert!(err.to_string().contains("shared memory"), "{err}");
    }

    #[test]
    fn arg_list_encodes_scalars_in_little_endian_slots() {
        let mut list = ArgList::new();
        assert!(list.is_empty());
        1u32.encode(&mut list);
        (-2i32).encode(&mut list);
        3.5f32.encode(&mut list);
        7u64.encode(&mut list);
        (-9i64).encode(&mut list);
        2.5f64.encode(&mut list);
        0xABu8.encode(&mut list);
        (-1i8).encode(&mut list);
        0x1234u16.encode(&mut list);
        (-2i16).encode(&mut list);

        assert_eq!(list.len(), 10);
        assert!(!list.is_empty());
        assert_eq!(list.words[0], 1);
        assert_eq!(list.words[1], 0xFFFF_FFFE);
        assert_eq!(list.words[2], u64::from(3.5f32.to_bits()));
        assert_eq!(list.words[3], 7);
        assert_eq!(list.words[4], (-9i64) as u64);
        assert_eq!(list.words[5], 2.5f64.to_bits());
        assert_eq!(list.words[6], 0xAB);
        assert_eq!(list.words[7], 0xFF);
        assert_eq!(list.words[8], 0x1234);
        assert_eq!(list.words[9], 0xFFFE);
    }

    #[test]
    fn load_options_validation_and_builders() {
        let defaults = LoadOptions::default();
        assert_eq!(defaults.optimization_level, None);
        assert_eq!(defaults.max_registers, None);
        assert!(!defaults.verbose_log);
        assert_eq!(defaults.error_log_bytes, DEFAULT_JIT_LOG_BYTES);
        assert_eq!(defaults.info_log_bytes, DEFAULT_JIT_LOG_BYTES);
        assert!(defaults.validate().is_ok());

        let custom = LoadOptions::new()
            .with_optimization_level(3)
            .with_max_registers(64)
            .with_verbose_log(true)
            .with_error_log_bytes(4096)
            .with_info_log_bytes(0);
        assert_eq!(custom.optimization_level, Some(3));
        assert_eq!(custom.max_registers, Some(64));
        assert!(custom.verbose_log);
        assert_eq!(custom.error_log_bytes, 4096);
        assert_eq!(custom.info_log_bytes, 0);
        assert!(custom.validate().is_ok());

        for bad in [4u8, 255] {
            let err = LoadOptions::new()
                .with_optimization_level(bad)
                .validate()
                .unwrap_err();
            assert!(matches!(err, Error::InvalidArgument(_)));
            assert!(err.to_string().contains("optimization level"), "{err}");
        }
    }

    #[test]
    fn device_display_and_peak_bandwidth() {
        let dev = synthetic_device();
        assert_eq!(dev.compute_capability(), (8, 9));
        assert_eq!(dev.ordinal(), 0);
        let text = dev.to_string();
        assert!(text.contains("Synthetic GPU"), "{text}");
        assert!(text.contains("8.9"), "{text}");
        assert!(text.contains("36 SMs"), "{text}");
        // 8001 MHz * 2 (DDR) * 128 bit / 8 = 256.032 GB/s
        let bw = dev.peak_memory_bandwidth_gbps();
        assert!((bw - 256.032).abs() < 1e-9, "{bw}");
    }

    #[test]
    fn error_display_includes_name_and_message() {
        let err = Error::Cuda {
            code: 1,
            name: "CUDA_ERROR_INVALID_VALUE".to_string(),
            message: "invalid argument".to_string(),
        };
        assert_eq!(
            err.to_string(),
            "CUDA driver error 1 (CUDA_ERROR_INVALID_VALUE): invalid argument"
        );
        assert_eq!(err.cuda_code(), Some(1));
        let not_found = Error::KernelNotFound {
            name: "foo".to_string(),
        };
        assert!(not_found.to_string().contains("'foo'"));
        assert_eq!(not_found.cuda_code(), None);
    }

    #[test]
    fn c_buf_to_string_stops_at_nul_and_trims() {
        assert_eq!(c_buf_to_string(b"hello\n\0garbage"), "hello");
        assert_eq!(c_buf_to_string(b"no nul"), "no nul");
        assert_eq!(c_buf_to_string(b""), "");
    }
}
