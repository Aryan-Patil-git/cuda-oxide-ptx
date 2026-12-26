# cuda-oxide-ptx

[![CI](https://github.com/Aryan-Patil-git/cuda-oxide-ptx/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Patil-git/cuda-oxide-ptx/actions/workflows/ci.yml)

A safe Rust layer over the **CUDA Driver API** for loading, validating, JIT-compiling and launching raw **PTX** kernels.

- **No CUDA toolkit required.** The crate never links against `libcuda`/`cudart` at build time. It opens the NVIDIA driver library at runtime (`nvcuda.dll` on Windows, `libcuda.so.1`/`libcuda.so` on Linux) with `libloading` and resolves the `cu*` entry points it needs. The only runtime prerequisite is an installed NVIDIA driver.
- **PTX first.** Kernels are PTX text: the hand-written [`src/kernels/vector_add.ptx`](src/kernels/vector_add.ptx), your own `.ptx` files, or kernels emitted by the built-in code generator (`ptx::codegen`).
- **Validated before compilation.** A lightweight local validator catches structural mistakes with line numbers; the driver's JIT then compiles the module for the actual GPU, and `ptxas` diagnostics are captured through `CU_JIT_ERROR_LOG_BUFFER`.
- **RAII and borrow-checked safety.** Contexts, device buffers, modules and streams own their driver resources and release them in `Drop`. Kernels borrow their module, and asynchronous stream launches return a guard that keeps every argument borrowed until the stream has been synchronised.

Verified on an **NVIDIA GeForce RTX 4070 Laptop GPU** (compute capability 8.9, driver 621.47, CUDA driver API 13.5) on Windows 11 with Rust 1.98 — see [Measured results](#measured-results-on-this-machine).

---

## Architecture

```text
cuda-oxide-ptx/
├── Cargo.toml
├── README.md
├── LICENSE
├── src/
│   ├── lib.rs                    # Public safe API, re-exports, VECTOR_ADD_PTX
│   ├── error.rs                  # Error enum (thiserror) + PtxViolation formatting
│   ├── ptx/
│   │   ├── mod.rs                # PTX validator / parser: directives, entries, params, violations
│   │   └── codegen.rs            # PTX emitter for elementwise binary kernels (add/sub/mul/div)
│   ├── driver/
│   │   ├── mod.rs                # Dynamic CUDA Driver API loader + FFI, Context, Device,
│   │   │                         #   Module, Kernel, Stream, LaunchConfig, LoadOptions, ArgList
│   │   └── memory.rs             # RAII DeviceBuffer<T> (cuMemAlloc_v2 / cuMemcpy*_v2 / cuMemFree_v2)
│   └── kernels/
│       └── vector_add.ptx        # Hand-written PTX 8.0 / sm_80 vector add kernel
├── examples/
│   ├── run_kernel.rs             # End-to-end validate → JIT → launch → verify → timing
│   └── bench_manual.rs           # Quick std::time benchmark (latency, bandwidth, copies, CPU)
├── benches/
│   └── vector_add.rs             # Criterion benchmarks (latency, bandwidth, copies, CPU reference)
└── tests/
    ├── gpu_integration.rs        # 14 tests against the real GPU (skip cleanly if no GPU/driver)
    └── no_gpu.rs                 # 9 tests that never touch the driver
```

### Data flow

```text
 PTX text ──► validate_ptx()  (local: .version/.target/.entry, params, braces, comments)
                │
                ▼
        cuModuleLoadDataEx  ──►  Module  (logs captured: CU_JIT_ERROR_LOG_BUFFER / INFO_LOG_BUFFER)
                │  cuModuleGetFunction
                ▼
             Kernel<'_>  (borrows Module; arg count checked against the parsed .entry signature)
                │  cuLaunchKernel
                ▼
 DeviceBuffer<T> ──► cuMemAlloc_v2 / cuMemcpyHtoD_v2 / cuMemcpyDtoH_v2 / cuMemFree_v2
 Context         ──► cuDevicePrimaryCtxRetain / cuCtxSetCurrent / cuCtxSynchronize
 Stream          ──► cuStreamCreate / cuStreamSynchronize / cuStreamDestroy_v2
```

### Driver API binding details

`CudaDriver` is loaded once per process (`OnceLock`) and exposes safe wrappers only. The resolved symbols are:

| Purpose | Symbols (first available wins) |
|---|---|
| Init / devices | `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceGetAttribute`, `cuDriverGetVersion`* |
| Context | `cuDevicePrimaryCtxRetain`, `cuDevicePrimaryCtxRelease_v2` / `cuDevicePrimaryCtxRelease`, `cuCtxSetCurrent`, `cuCtxGetCurrent`*, `cuCtxSynchronize` |
| Memory | `cuMemAlloc_v2` / `cuMemAlloc`, `cuMemFree_v2` / `cuMemFree`, `cuMemcpyHtoD_v2` / `cuMemcpyHtoD`, `cuMemcpyDtoH_v2` / `cuMemcpyDtoH`, `cuMemGetInfo_v2`* |
| Modules | `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuModuleGetFunction`, `cuModuleUnload` |
| Launch | `cuLaunchKernel`, `cuFuncGetAttribute`* |
| Streams | `cuStreamCreate`, `cuStreamSynchronize`, `cuStreamDestroy_v2` / `cuStreamDestroy` |
| Errors | `cuGetErrorName`, `cuGetErrorString` |

`*` = optional symbol: the feature degrades gracefully if an old driver lacks it. Optional `_v2` fallbacks keep the crate usable on pre-64-bit-cleanup drivers.

Two ABI details that were verified against the real driver (and are easy to get wrong):

1. **Calling convention.** All function pointers use `extern "system"`, which is the single native x64 calling convention on Win64/Linux and `stdcall` on 32-bit Windows — exactly CUDA's `CUDAAPI` macro.
2. **`cuModuleLoadDataEx` option array layout.** `CUjit_option` is a **4-byte C enum**, while `optionValues` is an array of `void*` (8 bytes on 64-bit). Passing the option codes as 8-byte slots makes the driver return `CUDA_ERROR_INVALID_VALUE (1)` with an empty error log. The crate keeps `jit_options: Vec<c_int>` and `jit_values: Vec<*mut c_void>` separately.

---

## Safety model

| Resource | Owner | Release | Protection against use-after-free |
|---|---|---|---|
| Context | `Context` (cloneable `Arc<ContextInner>`) | last clone calls `cuDevicePrimaryCtxRelease_v2` | every buffer/module/stream/kernel holds its own `Arc` to the context |
| Device memory | `DeviceBuffer<T>` | `Drop` → `cuMemFree_v2` | exclusive ownership; `copy_from_host` takes `&mut self`; host slices must be `bytemuck::Pod` (no invalid bit patterns) |
| Module | `Module` | `Drop` → `cuModuleUnload` | `Module::kernel()` returns `Kernel<'_>` borrowing the module |
| Kernel | borrowed `Kernel<'m>` | n/a | cannot outlive its module; argument count is checked against the parsed PTX entry |
| Stream | `Stream` | `Drop` → sync + `cuStreamDestroy_v2` | `launch_on` returns `StreamGuard<'a>` borrowing stream, kernel and arguments; `Drop` synchronises |

- **Synchronous default.** `Kernel::launch` launches on the default stream and calls `cuCtxSynchronize` before returning, so kernel execution errors are reported at the launch site and buffers can never be freed while the kernel is still running.
- **Safe async.** `Kernel::launch_on(&config, &stream, &args)` returns a `StreamGuard`. The guard's lifetime ties it to the stream, the kernel and the argument slice (which borrows the `DeviceBuffer`s); dropping the guard or calling `guard.synchronize()` waits for the stream. You cannot drop a buffer while its kernel may still be executing.
- **Context binding.** CUDA contexts are per-thread. Every operation first calls `ContextInner::make_current()` (`cuCtxGetCurrent` fast path, `cuCtxSetCurrent` otherwise), so handles can move between threads (`Send + Sync`).
- **Checked transfers.** `copy_from_host` rejects sources longer than the buffer; `copy_to_host` rejects destinations shorter than the buffer; both reject empty/non-empty mismatches with `Error::SizeMismatch` before calling the driver. Byte sizes are checked for `usize` overflow (`Error::SizeOverflow`) and zero-sized element types are rejected.
- **Checked launches.** Zero grid/block dimensions, block dimensions beyond the device maxima, more than `max_threads_per_block` threads, grid dimensions beyond device maxima, and dynamic shared memory above the 48 KiB default per-block limit are rejected with `Error::InvalidLaunchConfig` *before* `cuLaunchKernel`.
- **Validated PTX.** `validate_ptx` returns `Err(Vec<PtxViolation>)` with every problem found; `Module::from_ptx*` turns that into `Error::PtxValidation` without touching the driver.
- **What is not checked statically:** scalar argument *types* (the PTX ABI only sees bytes, e.g. a `.param .u64` could be a plain `u64` or a pointer). The argument count *is* checked. Passing a mismatched scalar type is a logic bug, like in any CUDA launcher; it cannot corrupt host Rust memory.

---

## PTX example

[`src/kernels/vector_add.ptx`](src/kernels/vector_add.ptx) is hand-written, targets PTX ISA 8.0 / `sm_80`, and is JIT-compiled by the driver for the actual GPU (`sm_89` on the RTX 4070):

```ptx
.version 8.0
.target sm_80
.address_size 64

.visible .entry vector_add(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 n
)
{
    .reg .pred %p<2>;
    .reg .b32  %r<8>;
    .reg .b64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u32 %r1, [n];                 // n
    mov.u32      %r2, %ctaid.x;            // blockIdx.x
    mov.u32      %r3, %ntid.x;             // blockDim.x
    mov.u32      %r4, %tid.x;              // threadIdx.x
    mad.lo.u32   %r2, %r2, %r3, %r4;       // i = blockIdx.x * blockDim.x + threadIdx.x
    setp.ge.u32  %p1, %r2, %r1;            // i >= n ?
    @%p1 bra.uni L_done;                   // out-of-range tail threads exit

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    mul.wide.u32 %rd4, %r2, 4;             // byte offset = i * sizeof(f32)
    add.u64      %rd1, %rd1, %rd4;         // &a[i]
    add.u64      %rd2, %rd2, %rd4;         // &b[i]
    add.u64      %rd3, %rd3, %rd4;         // &c[i]

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    add.f32       %f3, %f1, %f2;
    st.global.f32 [%rd3], %f3;

L_done:
    ret;
}
```

Threads with a global index `>= n` return immediately, so `n` does not need to be a multiple of the block size and a larger `c` allocation is never written past element `n - 1`.

### Generated kernels

`ptx::codegen` emits the same kernel shape for any combination of `BinaryOp` (`Add`, `Sub`, `Mul`, `Div`) and `ScalarType` (`F32`, `F64`, `U32`, `S32`):

```rust
use cuda_oxide_ptx::{
    generate_binary_elementwise, BinaryOp, ScalarType, Context, DeviceBuffer, KernelParam,
    LaunchConfig,
};

# fn demo(ctx: &Context) -> cuda_oxide_ptx::Result<()> {
let ptx = generate_binary_elementwise("vector_mul_f64", BinaryOp::Mul, ScalarType::F64)?;
let module = ctx.load_module(&ptx)?;
let kernel = module.kernel("vector_mul_f64")?;

let a = DeviceBuffer::from_slice(ctx, &[1.0f64, 2.0, 3.0])?;
let b = DeviceBuffer::from_slice(ctx, &[4.0f64, 5.0, 6.0])?;
let mut c = DeviceBuffer::<f64>::new(ctx, 3)?;
let n = 3u32;
kernel.launch(&LaunchConfig::for_1d(3, 256)?, &[&a, &b, &c, &n])?;
assert_eq!(c.copy_to_vec()?, vec![4.0, 10.0, 18.0]);
# Ok(())
# }
```

Instruction selection: `add`/`sub`/`mul` + `.{f32,f64,u32,s32}`, integer multiply as `mul.lo.{u32,s32}`, float division as `div.rn.{f32,f64}`, integer division as `div.{u32,s32}`. Floating-point arithmetic is IEEE round-to-nearest-even, so results are bit-identical to Rust `f32`/`f64` operations for the same inputs.

Use `generate_vector_add()` / `generate_vector_mul()` for the default `f32` kernels, or `BinaryOp::from_str` / `ScalarType::from_str` (`"add"`, `"f64"`, ...) for a small CLI.

---

## Prerequisites

- **Runtime:** an NVIDIA GPU with compute capability **>= 8.0** (the bundled/generated PTX targets `sm_80`; the driver JIT compiles it forward for newer GPUs such as `sm_89`) and a CUDA driver new enough to JIT PTX 8.0 (tested: driver 621.47, CUDA driver API 13.5, `driver_version() == 13050`).
- **No CUDA toolkit:** `nvcc`, `ptxas`, `cudart` and the CUDA SDK are **not** needed to build or run. The driver's built-in JIT (`ptxas` inside `nvcuda.dll`) does the compilation.
- **Build:** stable Rust >= 1.75 (tested with 1.98), Windows or Linux. Dependencies: `libloading`, `thiserror`, `bytemuck`; dev-only: `criterion`.
- The crate is little-endian only (enforced with `compile_error!`).

---

## Usage

```rust
use cuda_oxide_ptx::{Context, DeviceBuffer, Dim3, KernelParam, LaunchConfig, VECTOR_ADD_PTX};

fn main() -> cuda_oxide_ptx::Result<()> {
    // 1. Primary context of GPU 0 (retained and made current on this thread).
    let ctx = Context::new(0)?;
    println!("Running on {}", ctx.device().name());

    // 2. Host data -> device buffers.
    let n = 1 << 20;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - (i % 97) as f32 * 0.5).collect();
    let da = DeviceBuffer::from_slice(&ctx, &a)?;
    let db = DeviceBuffer::from_slice(&ctx, &b)?;
    let dc = DeviceBuffer::<f32>::new(&ctx, n)?;

    // 3. Validate, JIT-compile and resolve the kernel.
    let module = ctx.load_module(VECTOR_ADD_PTX)?;      // Module::from_ptx / from_ptx_file
    let kernel = module.kernel("vector_add")?;

    // 4. Launch: grid = ceil(n / block), synchronous (launch + cuCtxSynchronize).
    let config = LaunchConfig::for_1d(n, 256)?;
    let n_u32 = n as u32;
    kernel.launch(&config, &[&da, &db, &dc, &n_u32])?;

    // 5. Device -> host and verify.
    let out = dc.copy_to_vec()?;
    assert_eq!(out[0], a[0] + b[0]);
    assert_eq!(out[n - 1], a[n - 1] + b[n - 1]);
    Ok(())
}
```

### Asynchronous launches on a stream

```rust
use cuda_oxide_ptx::{Context, DeviceBuffer, KernelParam, LaunchConfig, VECTOR_ADD_PTX};

fn demo() -> cuda_oxide_ptx::Result<()> {
    let ctx = Context::new(0)?;
    let module = ctx.load_module(VECTOR_ADD_PTX)?;
    let kernel = module.kernel("vector_add")?;
    let stream = ctx.create_stream()?;

    let da = DeviceBuffer::from_slice(&ctx, &[1.0f32, 2.0, 3.0])?;
    let db = DeviceBuffer::from_slice(&ctx, &[4.0f32, 5.0, 6.0])?;
    let dc = DeviceBuffer::<f32>::new(&ctx, 3)?;
    let n = 3u32;
    let args: [&dyn KernelParam; 4] = [&da, &db, &dc, &n];
    let config = LaunchConfig::for_1d(3, 256)?;

    // The guard borrows the stream, kernel and args. Dropping it (or calling
    // `synchronize`) waits for the stream, so `dc` cannot be freed too early.
    let guard = kernel.launch_on(&config, &stream, &args)?;
    guard.synchronize()?;

    assert_eq!(dc.copy_to_vec()?, vec![5.0, 7.0, 9.0]);
    Ok(())
}
```

### JIT options and captured logs

```rust
use cuda_oxide_ptx::{Context, LoadOptions, Module, VECTOR_ADD_PTX};

# fn demo(ctx: &Context) -> cuda_oxide_ptx::Result<()> {
let options = LoadOptions::new()
    .with_optimization_level(2)      // CU_JIT_OPTIMIZATION_LEVEL (0..=3)
    .with_max_registers(32)          // CU_JIT_MAX_REGISTERS
    .with_verbose_log(true)          // CU_JIT_LOG_VERBOSE
    .with_error_log_bytes(64 * 1024) // CU_JIT_ERROR_LOG_BUFFER (+ size)
    .with_info_log_bytes(64 * 1024); // CU_JIT_INFO_LOG_BUFFER (+ size)
let module = Module::from_ptx_with_options(ctx, VECTOR_ADD_PTX, &options)?;
println!("info log: {:?}", module.info_log());
# Ok(())
# }
```

When `ptxas` rejects the module, `Module::from_ptx*` returns `Error::JitCompilation { code, name, error_log }` where `error_log` contains the captured `ptxas` diagnostics, for example:

```text
CUDA JIT compilation failed (CUDA_ERROR_INVALID_PTX, code 218): ptxas application ptx input, line 5; error   : Not a name of any known instruction: 'bogus_instruction_xyz'
ptxas fatal   : Ptx assembly aborted due to errors
```

On this driver (13.5) the *info* log stays empty for successful compiles; the *error* log is populated for ptxas failures and is therefore the useful one.

### Error type

All operations return `cuda_oxide_ptx::Result<T> = Result<T, Error>`:

| Variant | Meaning |
|---|---|
| `DriverUnavailable(String)` | driver library or required symbol missing (crate still builds/runs) |
| `Cuda { code, name, message }` | any non-zero `CUresult`, name/message from `cuGetErrorName`/`cuGetErrorString` |
| `JitCompilation { code, name, error_log }` | `ptxas` rejected validated PTX; `error_log` holds captured diagnostics |
| `PtxValidation(Vec<PtxViolation>)` | local validation failed, with line numbers |
| `PtxCodegen(String)` | invalid codegen input (e.g. bad kernel name) |
| `InvalidArgument(String)` | bad kernel name, wrong argument count, bad JIT option, interior NUL |
| `InvalidLaunchConfig(String)` | zero/large grid or block, too many threads, too much shared memory |
| `KernelNotFound { name }` | `cuModuleGetFunction` returned `CUDA_ERROR_NOT_FOUND` |
| `SizeMismatch(String)` | host slice length incompatible with `DeviceBuffer::len()` |
| `SizeOverflow(String)` | `len * size_of::<T>()` overflows `usize` |
| `Unsupported(String)` | optional driver symbol missing |
| `Io(std::io::Error)` | `.ptx` file could not be read |

---

## Commands

```powershell
# Build
cargo build
cargo build --release

# All tests: 41 unit + 9 no-GPU integration + 14 GPU integration (skip if no GPU) + 2 doc tests
cargo test

# GPU integration tests with output (shows captured ptxas error log, skip messages, timing)
cargo test --test gpu_integration -- --nocapture

# End-to-end example (prints device, timing, bandwidth and verifies bit-exactness)
cargo run --example run_kernel --release

# Quick manual benchmark (latency, bandwidth, copies, CPU reference)
cargo run --example bench_manual --release

# Criterion benchmark (latency, bandwidth, copies, CPU reference)
cargo bench
```

On a machine without an NVIDIA driver the GPU integration tests print `SKIP <test name>: no usable CUDA device (...)` and return successfully; the unit tests, `tests/no_gpu.rs` and doc tests still run.

---

## Measured results on this machine

Numbers below are from one representative run on a laptop GPU (clocks and thermal state vary between runs, so expect a few percent noise, especially for the small L2-resident cases). The 1M-element Criterion/manual runs vary more because the kernel takes only ~17–35 µs and launch overhead dominates.

Environment: Windows, Rust 1.98.0, no CUDA toolkit installed, `C:\Windows\System32\nvcuda.dll` (driver 621.47, CUDA driver API 13.5). GPU queried through the crate:

| Property | Value |
|---|---|
| Device | `NVIDIA GeForce RTX 4070 Laptop GPU` |
| Compute capability | 8.9 (Ada) |
| SMs / warp size | 36 / 32 |
| Max threads per block / per SM | 1024 / 1536 |
| Shared memory per block / per SM | 49,152 B / 102,400 B |
| L2 cache | 32 MiB |
| Memory clock / bus width | 8001 MHz (DDR) / 128-bit |
| Theoretical HBM bandwidth | 256.0 GB/s |
| Device memory (free / total at run time) | 6.90 GiB / 8.00 GiB |
| `vector_add` registers per thread | 12 |

### `cargo run --example run_kernel --release`

```text
CUDA driver version: 13050 (13.5)
CUDA devices found: 1
  - NVIDIA GeForce RTX 4070 Laptop GPU (ordinal 0, compute capability 8.9, 36 SMs)

PTX            : PTX 8.0 target sm_80 (address_size 64) entries: vector_add
Kernel         : 'vector_add' with params (a, b, c, n) | registers/thread: 12 | max threads/block: 1024

--- L2-resident working set (4 MiB per buffer) ---------------------------------------------
Elements       : 1048576 (4096 blocks x 256 threads, 12 MiB traffic per launch)
Timing         : 5 warm-up + 100 timed launches -> 17.32 us per launch (launch + sync)
Bandwidth      : 726.33 GB/s effective (283.7% of the 256.0 GB/s theoretical HBM peak)
Note           : this working set (12.0 MiB) fits inside the 32 MiB L2 cache, so L2 bandwidth (not HBM) is measured.
Verification   : PASS - all 1048576 results match the CPU reference bit-for-bit (c[0] = -100)

--- HBM-bound working set (128 MiB per buffer) ---------------------------------------------
Elements       : 33554432 (131072 blocks x 256 threads, 384 MiB traffic per launch)
Timing         : 5 warm-up + 100 timed launches -> 1774.28 us per launch (launch + sync)
Bandwidth      : 226.94 GB/s effective (88.6% of the 256.0 GB/s theoretical HBM peak)
Verification   : PASS - all 33554432 results match the CPU reference bit-for-bit (c[0] = -100)
```

Each launch moves `3 × 4 bytes` per element (read `a`, read `b`, write `c`). The 1M-element case is L2-cache resident on this GPU (32 MiB L2), which is why its effective bandwidth exceeds the HBM peak; the 33.5M-element case exceeds L2 and reaches 88.6% of the theoretical 256 GB/s HBM bandwidth.

### `cargo run --example bench_manual --release`

```text
vector_add (f32, c = a + b), block size 256, launch + ctx sync per iteration
    elements   MB moved      iters       avg us        GB/s  % of HBM  working set
        4096      0.049        200        10.67        4.61      1.8%  fits in L2
       65536      0.786        200         7.51      104.66     40.9%  fits in L2
     1048576     12.583        200        17.09      736.27    287.6%  fits in L2
     4194304     50.332         50       215.12      233.97     91.4%  exceeds L2 (HBM)
    16777216    201.327         50       900.36      223.61     87.3%  exceeds L2 (HBM)
    33554432    402.653         20      1773.62      227.02     88.7%  exceeds L2 (HBM)

Launch latency (1 block x 256 threads, 256 elements)
  default stream (launch + cuCtxSynchronize): 9.71 us
  explicit stream (launch_on + cuStreamSynchronize): 9.94 us

Host <-> device copies (128 MiB f32 buffer)
  H2D: 6.88 GB/s (19.50 ms per copy)
  D2H: 6.56 GB/s (20.47 ms per copy)

CPU reference: single-threaded f32 vector add
  4194304 elements: 2.31 ms per pass -> 21.77 GB/s equivalent (3 x 4 bytes per element)
```

### `cargo bench` (Criterion 0.5)

Criterion prints throughput in GiB/s; GB/s values in parentheses are converted (`× 1.073741824`).

| Benchmark | Time | Throughput |
|---|---|---|
| `gpu_kernel_latency/vector_add_1_block_launch_and_sync` | 9.58 µs (9.32 – 9.87 µs) | — |
| `gpu_kernel_latency/vector_add_1_block_launch_on_stream_and_sync` | 9.17 µs (9.06 – 9.28 µs) | — |
| `gpu_kernel_bandwidth/vector_add_f32/4096` | 9.17 µs | 4.99 GiB/s (5.36 GB/s), launch-latency bound |
| `gpu_kernel_bandwidth/vector_add_f32/1048576` | 15.91 µs | 736.5 GiB/s (790.8 GB/s), L2-resident |
| `gpu_kernel_bandwidth/vector_add_f32/16777216` | 900.29 µs | 208.3 GiB/s (223.6 GB/s ≈ 87.3% HBM peak) |
| `host_device_copy/h2d_64mib` | 9.17 ms | 6.82 GiB/s (7.32 GB/s) |
| `host_device_copy/d2h_64mib` | 9.39 ms | 6.66 GiB/s (7.15 GB/s) |
| `cpu_reference/vector_add_f32_single_thread/1048576` | 185.05 µs | 63.3 GiB/s (68.0 GB/s equivalent, auto-vectorised) |

Host ↔ device copies go through pageable host memory (no `cuMemHostRegister`/pinned buffers), so they are limited by the driver's staging copy (~7 GB/s on this laptop). CPU reference numbers vary with auto-vectorisation and caches; the 1M-element Criterion loop fits in CPU cache while the 4M-element manual loop is memory-bound.

### Test results

```text
Running unittests src\lib.rs        : 41 passed; 0 failed
Running tests\gpu_integration.rs    : 14 passed; 0 failed   (all run on the RTX 4070; none skipped)
Running tests\no_gpu.rs             : 9 passed; 0 failed
Doc-tests cuda_oxide_ptx            : 2 passed; 0 failed
```

The GPU integration tests cover: device discovery, tail elements for 12 lengths and 6 block sizes, a guard region after `n` that must stay untouched, reused kernels across lengths, empty/single-element inputs, size-mismatch and overflow errors, memory round trips (`u8`, `u32`, `i64`, `f64` including `-0.0`/infinities/subnormals, custom `Pod` struct), all 16 generated `BinaryOp × ScalarType` kernels, JIT options/log capture, ptxas error diagnostics, missing kernels, argument-count and launch-config validation, multiple modules, 20 reload cycles, two streams, and a timing smoke test.

---

## Limitations and notes

- **Compute capability >= 8.0 required** for the bundled/generated kernels because they declare `.target sm_80`. Older GPUs (e.g. Pascal `sm_61`) would need a different `.target`/PTX version; the crate has no target-rewriting logic.
- **Primary context only.** `Context::new(ordinal)` retains the device's primary context (one per device per process). There is no explicit `cuCtxCreate` for multiple independent contexts, and `cuDevicePrimaryCtxReset` is not exposed.
- **Streams are for kernel launches.** Host copies (`copy_from_host`/`copy_to_host`) are synchronous and use the driver's default-stream semantics; there are no pinned-memory or async-copy APIs. `launch_on` is asynchronous but returns a guard that synchronises on drop.
- **Dynamic shared memory** is validated against the default 48 KiB per-block limit; the opt-in `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ...)` path is not implemented, so larger dynamic shared memory is rejected.
- **Argument types are not checked**, only the argument count from the parsed `.entry` signature. Scalar arguments are encoded in 8-byte slots and rely on little-endian byte order (enforced at compile time).
- **Single-device oriented examples/tests.** Multi-GPU peer access, `cudaMallocManaged`, textures/surfaces, cooperative launch, graphs and `cuLaunchKernelEx` are out of scope. `CUDA_VISIBLE_DEVICES` is honoured by the driver as usual.
- **JIT info log** may be empty even with `CU_JIT_LOG_VERBOSE` on success (observed with driver 621.47 / CUDA 13.5); the error log is reliable for ptxas diagnostics.
- **The validator is not a PTX parser.** It checks structure (directives, entry signatures, params, comments, braces) and leaves instruction-level checking, type checking and optimisation to `ptxas` in the driver.
- **No cuBLAS / compiled-CUDA baseline.** The blueprint suggests comparing against cuBLAS/C++; since this crate deliberately assumes no CUDA toolkit, `cargo bench` compares against a single-threaded Rust CPU reference instead. Total kernel traffic is `3 × size_of::<T>()` bytes per element (two reads, one write), which is the basis of every GB/s figure.
- **Linux was not exercised here** (this machine is Windows), though the library names (`libcuda.so.1`/`libcuda.so`), calling convention and `_v2` symbol handling are written for it.

## License

MIT — see [LICENSE](LICENSE).
