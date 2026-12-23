//! # cuda-oxide-ptx
//!
//! A small, safe Rust layer over the CUDA **Driver API** for loading,
//! validating, JIT-compiling and launching raw **PTX** kernels.
//!
//! * **No CUDA toolkit at build time.** The crate never links against
//!   `cudart` or `libcuda`; it opens the NVIDIA driver library at runtime
//!   (`nvcuda.dll` on Windows, `libcuda.so.1` / `libcuda.so` on Linux) with
//!   `libloading`. An NVIDIA driver is the only runtime prerequisite.
//! * **PTX first.** Kernels are PTX text: the bundled hand-written
//!   [`VECTOR_ADD_PTX`] (`src/kernels/vector_add.ptx`), your own `.ptx` files,
//!   or kernels produced by the built-in emitter in [`ptx::codegen`].
//! * **Validation before compilation.** [`validate_ptx`] checks directives,
//!   entry signatures and braces locally; the driver's JIT then compiles the
//!   module for the actual GPU and its diagnostics are captured through
//!   `CU_JIT_ERROR_LOG_BUFFER`.
//! * **RAII everywhere.** [`Context`], [`DeviceBuffer`], [`Module`] and
//!   [`Stream`] own their driver resources and release them in `Drop`.
//!   [`Kernel`] borrows its [`Module`], and asynchronous launches return a
//!   [`StreamGuard`] that keeps all buffers borrowed until the stream has
//!   synchronised.
//!
//! ## Quick start
//!
//! ```no_run
//! use cuda_oxide_ptx::{Context, DeviceBuffer, LaunchConfig, VECTOR_ADD_PTX};
//!
//! fn main() -> cuda_oxide_ptx::Result<()> {
//!     let ctx = Context::new(0)?;                       // primary context of GPU 0
//!     let a = [1.0f32, 2.0, 3.0];
//!     let b = [4.0f32, 5.0, 6.0];
//!
//!     let da = DeviceBuffer::from_slice(&ctx, &a)?;     // H2D copy
//!     let db = DeviceBuffer::from_slice(&ctx, &b)?;
//!     let dc = DeviceBuffer::<f32>::new(&ctx, a.len())?;
//!
//!     let module = ctx.load_module(VECTOR_ADD_PTX)?;    // JIT compile PTX
//!     let kernel = module.kernel("vector_add")?;        // cuModuleGetFunction
//!     let n = a.len() as u32;
//!     let config = LaunchConfig::for_1d(a.len(), 256)?; // grid = ceil(n / 256)
//!     kernel.launch(&config, &[&da, &db, &dc, &n])?;    // launch + synchronise
//!
//!     let c = dc.copy_to_vec()?;                        // D2H copy
//!     assert_eq!(c, vec![5.0, 7.0, 9.0]);
//!     Ok(())
//! }
//! ```
//!
//! ## Module map
//!
//! * [`driver`] - dynamically loaded CUDA Driver API bindings and the safe
//!   handles ([`Context`], [`Device`], [`Module`], [`Kernel`], [`Stream`],
//!   [`DeviceBuffer`], [`LaunchConfig`], [`LoadOptions`]).
//! * [`ptx`] - PTX validator/parser ([`validate_ptx`], [`PtxInfo`]) and the
//!   [`ptx::codegen`] emitter for elementwise binary kernels.
//! * [`error`] - [`Error`] and [`Result`].

#![cfg_attr(not(target_endian = "little"), allow(unused))]

#[cfg(not(target_endian = "little"))]
compile_error!("cuda-oxide-ptx currently supports little-endian targets only");

pub mod driver;
pub mod error;
pub mod ptx;

pub use driver::memory::{DeviceBuffer, DevicePod};
pub use driver::{
    cuda_driver, driver_version, ArgList, Context, CudaDriver, Device, DeviceAttributes, Dim3,
    Kernel, KernelParam, LaunchConfig, LoadOptions, MemoryInfo, Module, Stream, StreamGuard,
    DEFAULT_JIT_LOG_BYTES,
};
pub use error::{Error, Result};
pub use ptx::codegen::{
    binary_instruction, generate_binary_elementwise, generate_vector_add, generate_vector_mul,
    is_valid_kernel_name, BinaryOp, ScalarType,
};
pub use ptx::{
    describe_violations, validate_ptx, EntryInfo, ParamInfo, PtxInfo, PtxViolation,
};

/// Hand-written PTX source of the bundled `vector_add` kernel
/// (`src/kernels/vector_add.ptx`), embedded at compile time.
///
/// Calling convention: `vector_add(a: *const f32, b: *const f32, c: *mut f32, n: u32)`
/// computes `c[i] = a[i] + b[i]` for every `i < n`. Threads with a global
/// index `>= n` return immediately, so any element count and block size work.
pub const VECTOR_ADD_PTX: &str = include_str!("kernels/vector_add.ptx");

/// Default block size (threads per block) used by the examples and tests.
pub const DEFAULT_BLOCK_SIZE: u32 = 256;
