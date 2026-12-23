//! Integration tests that exercise the real GPU through the CUDA driver.
//!
//! Every test starts by asking for a [`Context`]; if the driver library or an
//! NVIDIA GPU is unavailable the test prints a `SKIP ...` line to stderr and
//! returns successfully instead of failing. On a machine with an NVIDIA GPU
//! (compute capability >= 8.0, because the bundled PTX targets `sm_80`) all
//! tests run for real.

use std::time::Instant;

use cuda_oxide_ptx::{
    driver_version, generate_binary_elementwise, validate_ptx, BinaryOp, Context, Device,
    DeviceBuffer, DevicePod, Dim3, Error, Kernel, KernelParam, LaunchConfig, LoadOptions, Module,
    ScalarType, DEFAULT_BLOCK_SIZE, VECTOR_ADD_PTX,
};

/// Returns a context for GPU 0, or `None` (with a clear message) when the
/// test must be skipped.
fn gpu_context(test_name: &str) -> Option<Context> {
    match Context::new(0) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("SKIP {test_name}: no usable CUDA device ({e})");
            None
        }
    }
}

fn launch_vector_add(ctx: &Context, kernel: &Kernel<'_>, a: &[f32], b: &[f32], block: u32) -> Vec<f32> {
    let da = DeviceBuffer::from_slice(ctx, a).expect("upload a");
    let db = DeviceBuffer::from_slice(ctx, b).expect("upload b");
    let dc = DeviceBuffer::<f32>::new(ctx, a.len()).expect("allocate c");
    let n = a.len() as u32;
    let config = LaunchConfig::for_1d(a.len(), block).expect("launch config");
    kernel
        .launch(&config, &[&da, &db, &dc, &n])
        .expect("launch vector_add");
    dc.copy_to_vec().expect("download c")
}

fn make_inputs(n: usize) -> (Vec<f32>, Vec<f32>) {
    let a = (0..n)
        .map(|i| ((i % 1024) as f32) * 0.25 - 100.0)
        .collect();
    let b = (0..n).map(|i| ((i * 7) % 997) as f32 * 0.5).collect();
    (a, b)
}

fn cpu_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn assert_f32_bits_eq(got: &[f32], want: &[f32], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{context}: mismatch at index {i}: got {g} ({:#010x}), want {w} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

// ---------------------------------------------------------------------------
// Device / context discovery
// ---------------------------------------------------------------------------

#[test]
fn device_info_and_context() {
    let Some(ctx) = gpu_context("device_info_and_context") else {
        return;
    };
    let device = ctx.device();
    let (major, minor) = device.compute_capability();
    println!(
        "device: {} | cc {}.{} | driver {}",
        device.name(),
        major,
        minor,
        driver_version().unwrap()
    );
    assert!(!device.name().is_empty());
    assert_eq!(device.ordinal(), 0);
    assert!(
        major >= 8,
        "bundled PTX targets sm_80, which needs compute capability >= 8.0, found {major}.{minor}"
    );

    let attrs = device.attributes();
    assert!(attrs.max_threads_per_block >= 1);
    assert!(attrs.max_block_dim.iter().all(|&d| d >= 1));
    assert!(attrs.max_grid_dim.iter().all(|&d| d > 0));
    assert!(attrs.max_shared_memory_per_block > 0);
    assert!(attrs.multiprocessor_count > 0);
    assert!(attrs.warp_size > 0);
    assert!(attrs.memory_clock_rate_khz > 0);
    assert!(attrs.memory_bus_width_bits > 0);
    assert!(attrs.l2_cache_size > 0);
    let peak = device.peak_memory_bandwidth_gbps();
    assert!(peak > 1.0 && peak < 100_000.0, "implausible peak bandwidth {peak}");
    println!(
        "SMs: {}, peak bandwidth: {:.1} GB/s, shared/block: {} B",
        attrs.multiprocessor_count, peak, attrs.max_shared_memory_per_block
    );

    let devices = Device::list().expect("device enumeration");
    assert!(!devices.is_empty());
    assert!(devices.iter().any(|d| d.name() == device.name()));
    assert_eq!(Device::count().unwrap(), devices.len());
    assert_eq!(devices[0].compute_capability(), (major, minor));

    let version = driver_version().expect("driver version");
    assert!(version >= 11000, "unexpectedly old CUDA driver {version}");

    let mem = ctx.memory_info().expect("memory info");
    assert!(mem.total_bytes > 0);
    assert!(mem.free_bytes <= mem.total_bytes);
    ctx.synchronize().expect("context synchronize");

    // Invalid ordinals fail cleanly instead of panicking.
    assert!(Device::get(9_999).is_err());
    assert!(Context::new(9_999).is_err());
}

// ---------------------------------------------------------------------------
// Bundled hand-written vector_add kernel
// ---------------------------------------------------------------------------

#[test]
fn vector_add_matches_cpu_for_block_multiples() {
    let Some(ctx) = gpu_context("vector_add_matches_cpu_for_block_multiples") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).expect("load vector_add.ptx");
    let kernel = module.kernel("vector_add").expect("resolve vector_add");
    assert_eq!(kernel.name(), "vector_add");
    assert_eq!(kernel.param_count(), Some(4));
    let names: Vec<&str> = kernel.params().iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["a", "b", "c", "n"]);

    let (a, b) = make_inputs(64 * DEFAULT_BLOCK_SIZE as usize);
    let expected = cpu_add(&a, &b);
    let got = launch_vector_add(&ctx, &kernel, &a, &b, DEFAULT_BLOCK_SIZE);
    assert_f32_bits_eq(&got, &expected, "vector_add 64 blocks");

    let first = got[0];
    assert_eq!(first, a[0] + b[0]);
}

#[test]
fn vector_add_handles_non_multiple_lengths_tail() {
    let Some(ctx) = gpu_context("vector_add_handles_non_multiple_lengths_tail") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).expect("load vector_add.ptx");
    let kernel = module.kernel("vector_add").expect("resolve vector_add");

    let lengths = [1usize, 2, 3, 7, 31, 32, 33, 255, 257, 1000, 4097, 100_003];
    for &n in &lengths {
        let (a, b) = make_inputs(n);
        let expected = cpu_add(&a, &b);
        let got = launch_vector_add(&ctx, &kernel, &a, &b, 256);
        assert_f32_bits_eq(&got, &expected, &format!("vector_add n={n} block=256"));
    }

    // Odd block sizes exercise the same tail path (including 1 thread/block).
    for &block in &[1u32, 33, 64, 128, 1000, 1024] {
        let n = 2711;
        let (a, b) = make_inputs(n);
        let expected = cpu_add(&a, &b);
        let got = launch_vector_add(&ctx, &kernel, &a, &b, block);
        assert_f32_bits_eq(&got, &expected, &format!("vector_add n={n} block={block}"));
    }
}

#[test]
fn vector_add_never_writes_past_n() {
    let Some(ctx) = gpu_context("vector_add_never_writes_past_n") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).expect("load vector_add.ptx");
    let kernel = module.kernel("vector_add").expect("resolve vector_add");

    const SENTINEL: f32 = -12345.5;
    let n = 1000usize;
    let guard = 64usize;
    let capacity = n + guard;
    let (a, b) = make_inputs(n);

    let da = DeviceBuffer::from_slice(&ctx, &a).unwrap();
    let db = DeviceBuffer::from_slice(&ctx, &b).unwrap();
    let mut host_c = vec![SENTINEL; capacity];
    // Fill c with the sentinel through a normal upload...
    let mut dc = DeviceBuffer::from_slice(&ctx, &host_c).unwrap();
    // ...and also exercise the "copy a shorter prefix" path with the same data.
    dc.copy_from_host(&host_c).unwrap();
    host_c.fill(0.0); // reuse the host vector as the destination

    let config = LaunchConfig::for_1d(n, 256).unwrap();
    let n_u32 = n as u32;
    kernel.launch(&config, &[&da, &db, &dc, &n_u32]).unwrap();
    dc.copy_to_host(&mut host_c).unwrap();

    let expected = cpu_add(&a, &b);
    assert_f32_bits_eq(&host_c[..n], &expected, "tail guard: computed prefix");
    for (i, value) in host_c[n..].iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            SENTINEL.to_bits(),
            "kernel wrote past n at c[{}] (value {value})",
            n + i
        );
    }

    // Same guard check with a tiny n (single active thread in a 256-thread block).
    let n = 3usize;
    let tiny_capacity = 300usize;
    let mut host_c = vec![SENTINEL; tiny_capacity];
    let dc = DeviceBuffer::from_slice(&ctx, &host_c).unwrap();
    kernel
        .launch(
            &LaunchConfig::for_1d(n, 256).unwrap(),
            &[&da, &db, &dc, &(n as u32)],
        )
        .unwrap();
    dc.copy_to_host(&mut host_c).unwrap();
    assert_f32_bits_eq(&host_c[..n], &cpu_add(&a[..n], &b[..n]), "tail guard n=3");
    assert!(host_c[n..].iter().all(|v| v.to_bits() == SENTINEL.to_bits()));
}

#[test]
fn vector_add_reuses_kernel_across_lengths() {
    let Some(ctx) = gpu_context("vector_add_reuses_kernel_across_lengths") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).expect("load vector_add.ptx");
    let kernel = module.kernel("vector_add").expect("resolve vector_add");

    // One set of buffers sized for the largest n; launch repeatedly with
    // different n values and verify only the first n elements are written.
    let capacity = 2048usize;
    let (a_full, b_full) = make_inputs(capacity);
    let da = DeviceBuffer::from_slice(&ctx, &a_full).unwrap();
    let db = DeviceBuffer::from_slice(&ctx, &b_full).unwrap();

    for &n in &[1usize, 2, 17, 255, 256, 257, 1000, 2048] {
        const SENTINEL: f32 = 777.25;
        let dc = DeviceBuffer::from_slice(&ctx, &vec![SENTINEL; capacity]).unwrap();
        let config = LaunchConfig::for_1d(n, 256).unwrap();
        let n_u32 = n as u32;
        kernel.launch(&config, &[&da, &db, &dc, &n_u32]).unwrap();
        let got = dc.copy_to_vec().unwrap();
        assert_f32_bits_eq(
            &got[..n],
            &cpu_add(&a_full[..n], &b_full[..n]),
            &format!("reused kernel n={n}"),
        );
        assert!(
            got[n..].iter().all(|v| v.to_bits() == SENTINEL.to_bits()),
            "n={n}: wrote past n"
        );
    }
}

// ---------------------------------------------------------------------------
// Empty / short inputs and buffer size validation
// ---------------------------------------------------------------------------

#[test]
fn empty_and_short_inputs_and_size_validation() {
    let Some(ctx) = gpu_context("empty_and_short_inputs_and_size_validation") else {
        return;
    };

    // Zero-length buffers are valid, hold no allocation and copy nothing.
    let mut empty = DeviceBuffer::<f32>::new(&ctx, 0).expect("allocate empty buffer");
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.size_bytes(), 0);
    assert_eq!(empty.device_ptr(), 0);
    empty.copy_from_host(&[]).expect("empty -> empty is a no-op");
    empty.copy_to_host(&mut []).expect("empty -> empty is a no-op");
    assert_eq!(empty.copy_to_vec().unwrap().len(), 0);

    // Copying real data into an empty buffer is rejected.
    let err = empty.copy_from_host(&[1.0f32]).unwrap_err();
    assert!(matches!(err, Error::SizeMismatch(_)), "{err:?}");
    assert!(err.to_string().contains("0 elements"), "{err}");

    // Zero elements cannot be launched.
    let err = LaunchConfig::for_1d(0, 256).unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");

    // A non-empty buffer rejects oversized uploads, undersized downloads and
    // stays unchanged after a failed upload attempt.
    let mut buf = DeviceBuffer::from_slice(&ctx, &[5.0f32, 6.0]).unwrap();
    assert_eq!(buf.len(), 2);
    assert_eq!(buf.size_bytes(), 8);
    assert_eq!(buf.device_ptr() % 256, 0, "cuMemAlloc returns 256-byte aligned memory");
    let err = buf.copy_from_host(&[1.0, 2.0, 3.0]).unwrap_err();
    assert!(matches!(err, Error::SizeMismatch(_)), "{err:?}");
    assert_eq!(err.to_string(), "size mismatch: cannot copy 3 elements from the host into a device buffer of 2 elements");
    assert_eq!(buf.copy_to_vec().unwrap(), vec![5.0, 6.0]);

    let mut small = [0.0f32; 1];
    let err = buf.copy_to_host(&mut small).unwrap_err();
    assert!(matches!(err, Error::SizeMismatch(_)), "{err:?}");
    assert!(err.to_string().contains("has 1 elements"), "{err}");

    // A destination larger than the buffer is fine: only `len` elements are written.
    let mut large = [9.0f32; 4];
    buf.copy_to_host(&mut large).unwrap();
    assert_eq!(large, [5.0, 6.0, 9.0, 9.0]);

    // A source shorter than the buffer overwrites only its prefix.
    buf.copy_from_host(&[7.0f32]).unwrap();
    assert_eq!(buf.copy_to_vec().unwrap(), vec![7.0, 6.0]);

    // Single-element launch through the real kernel.
    let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
    let kernel = module.kernel("vector_add").unwrap();
    let got = launch_vector_add(&ctx, &kernel, &[2.5], &[-0.5], 256);
    assert_eq!(got, vec![2.0]);

    // Byte-size overflow is caught before touching the driver.
    let err = DeviceBuffer::<u64>::new(&ctx, usize::MAX / 8 + 1).err().unwrap();
    assert!(matches!(err, Error::SizeOverflow(_)), "{err:?}");
    let err = DeviceBuffer::<u32>::new(&ctx, usize::MAX).err().unwrap();
    assert!(matches!(err, Error::SizeOverflow(_)), "{err:?}");
}

// ---------------------------------------------------------------------------
// Memory round trips
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct Pixel {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
}

#[test]
fn memory_roundtrip_for_multiple_types() {
    let Some(ctx) = gpu_context("memory_roundtrip_for_multiple_types") else {
        return;
    };

    // u8: every byte value.
    let bytes: Vec<u8> = (0..=255u8).collect();
    let mut d_bytes = DeviceBuffer::from_slice(&ctx, &bytes).unwrap();
    assert_eq!(d_bytes.copy_to_vec().unwrap(), bytes);
    d_bytes.copy_from_host(&[0xAA, 0xBB, 0xCC]).unwrap();
    let got = d_bytes.copy_to_vec().unwrap();
    assert_eq!(&got[..3], &[0xAA, 0xBB, 0xCC]);
    assert_eq!(&got[3..], &bytes[3..]);

    // u32 / u64 / i64 patterns.
    let words: Vec<u32> = (0..1024u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let d_words = DeviceBuffer::from_slice(&ctx, &words).unwrap();
    assert_eq!(d_words.size_bytes(), 4096);
    assert_eq!(d_words.copy_to_vec().unwrap(), words);

    let longs: Vec<i64> = (0..257i64).map(|i| (i - 128) * 1_000_000_007).collect();
    let d_longs = DeviceBuffer::from_slice(&ctx, &longs).unwrap();
    assert_eq!(d_longs.size_bytes(), 257 * 8);
    assert_eq!(d_longs.copy_to_vec().unwrap(), longs);

    // f64 including negative zero, infinities and subnormals (bit-exact).
    let doubles: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        std::f64::consts::PI,
    ];
    let d_doubles = DeviceBuffer::from_slice(&ctx, &doubles).unwrap();
    let got = d_doubles.copy_to_vec().unwrap();
    for (g, w) in got.iter().zip(doubles.iter()) {
        assert_eq!(g.to_bits(), w.to_bits());
    }

    // Custom #[repr(C)] Pod struct: 4 bytes per Pixel, tightly packed.
    assert_eq!(std::mem::size_of::<Pixel>(), 4);
    let pixels: Vec<Pixel> = (0..64u8)
        .map(|i| Pixel {
            r: i,
            g: i.wrapping_mul(3),
            b: i.wrapping_mul(7),
            a: 255 - i,
        })
        .collect();
    let mut d_pixels = DeviceBuffer::from_slice(&ctx, &pixels).unwrap();
    assert_eq!(d_pixels.size_bytes(), 256);
    assert_eq!(d_pixels.copy_to_vec().unwrap(), pixels);

    // Round trip several times to make sure nothing is consumed or leaked.
    for round in 0..5u8 {
        let updated: Vec<Pixel> = pixels
            .iter()
            .map(|p| Pixel {
                r: p.r.wrapping_add(round),
                ..*p
            })
            .collect();
        d_pixels.copy_from_host(&updated).unwrap();
        assert_eq!(d_pixels.copy_to_vec().unwrap(), updated);
    }
}

// ---------------------------------------------------------------------------
// PTX code generator on the real GPU
// ---------------------------------------------------------------------------

fn f32_expected(op: BinaryOp, a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x + y,
            BinaryOp::Sub => x - y,
            BinaryOp::Mul => x * y,
            BinaryOp::Div => x / y,
        })
        .collect()
}

fn f64_expected(op: BinaryOp, a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x + y,
            BinaryOp::Sub => x - y,
            BinaryOp::Mul => x * y,
            BinaryOp::Div => x / y,
        })
        .collect()
}

fn u32_expected(op: BinaryOp, a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x.wrapping_add(y),
            BinaryOp::Sub => x.wrapping_sub(y),
            BinaryOp::Mul => x.wrapping_mul(y),
            BinaryOp::Div => x / y,
        })
        .collect()
}

fn s32_expected(op: BinaryOp, a: &[i32], b: &[i32]) -> Vec<i32> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| match op {
            BinaryOp::Add => x.wrapping_add(y),
            BinaryOp::Sub => x.wrapping_sub(y),
            BinaryOp::Mul => x.wrapping_mul(y),
            BinaryOp::Div => x / y,
        })
        .collect()
}

fn run_generated<T: DevicePod + KernelParam>(
    ctx: &Context,
    op: BinaryOp,
    ty: ScalarType,
    a: &[T],
    b: &[T],
    expected: &[T],
) {
    let name = ty.kernel_name(op);
    let ptx = generate_binary_elementwise(name, op, ty).expect("codegen");
    let parsed = validate_ptx(&ptx).expect("generated PTX validates");
    assert_eq!(parsed.entry_names(), vec![name]);

    let module = ctx
        .load_module(&ptx)
        .unwrap_or_else(|e| panic!("generated kernel {name} failed to JIT-compile: {e}\n{ptx}"));
    let kernel = module.kernel(name).expect("entry resolves");
    assert_eq!(kernel.param_count(), Some(4));

    let da = DeviceBuffer::from_slice(ctx, a).unwrap();
    let db = DeviceBuffer::from_slice(ctx, b).unwrap();
    let dc = DeviceBuffer::<T>::new(ctx, a.len()).unwrap();
    let n = a.len() as u32;
    let config = LaunchConfig::for_1d(a.len(), 256).unwrap();
    kernel
        .launch(&config, &[&da, &db, &dc, &n])
        .unwrap_or_else(|e| panic!("launch of {name} failed: {e}"));
    let got = dc.copy_to_vec().unwrap();

    assert_eq!(got.len(), expected.len());
    let got_bytes = bytemuck::cast_slice::<T, u8>(&got);
    let want_bytes = bytemuck::cast_slice::<T, u8>(expected);
    assert_eq!(
        got_bytes, want_bytes,
        "wrong results for generated kernel {name} ({op} on {ty})"
    );
}

#[test]
fn generated_kernels_run_on_gpu() {
    let Some(ctx) = gpu_context("generated_kernels_run_on_gpu") else {
        return;
    };

    // 37 elements: deliberately not a multiple of the 256-thread block.
    let n = 37usize;
    let a32: Vec<f32> = (0..n)
        .map(|i| match i % 4 {
            0 => (i as f32) * 1.5 - 20.0,
            1 => 0.0,
            2 => -0.125 * (i as f32),
            _ => 1024.0 + i as f32,
        })
        .collect();
    let b32: Vec<f32> = (0..n)
        .map(|i| match i % 3 {
            0 => 1.5 + (i % 5) as f32,
            1 => -2.0 - (i % 7) as f32 * 0.5,
            _ => 0.0625 * (i as f32 + 1.0),
        })
        .collect();

    for op in BinaryOp::ALL {
        let expected = f32_expected(op, &a32, &b32);
        run_generated(&ctx, op, ScalarType::F32, &a32, &b32, &expected);
    }

    let a64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.123456789 - 2.5).collect();
    let b64: Vec<f64> = (0..n).map(|i| 1.0 + ((i * 13) % 11) as f64 * 0.375).collect();
    for op in BinaryOp::ALL {
        let expected = f64_expected(op, &a64, &b64);
        run_generated(&ctx, op, ScalarType::F64, &a64, &b64, &expected);
    }

    let au: Vec<u32> = vec![0, 1, 7, 0xFFFF_FFFE, 4_000_000_000, 123_456_789, 42, 0x8000_0000, 999, 5];
    let bu: Vec<u32> = vec![1, 3, 5, 7, 3, 987_654_321, 0xFFFF_FFFF, 2, 1000, 9];
    for op in BinaryOp::ALL {
        let expected = u32_expected(op, &au, &bu);
        run_generated(&ctx, op, ScalarType::U32, &au, &bu, &expected);
    }

    let ai: Vec<i32> = vec![-7, 0, 13, -100_000, 12_345, -2_000_000_000, 100, -1, 77, 1_000_000];
    let bi: Vec<i32> = vec![2, 5, -4, 3, -7, 1_000, -25, 2, 3, 999];
    for op in BinaryOp::ALL {
        let expected = s32_expected(op, &ai, &bi);
        run_generated(&ctx, op, ScalarType::S32, &ai, &bi, &expected);
    }

    // Generated kernel with an empty parameter list and a large-ish length.
    let big_a: Vec<f32> = (0..100_003).map(|i| i as f32 * 0.5).collect();
    let big_b: Vec<f32> = (0..100_003).map(|i| -(i as f32) * 0.25).collect();
    let expected = f32_expected(BinaryOp::Mul, &big_a, &big_b);
    run_generated(&ctx, BinaryOp::Mul, ScalarType::F32, &big_a, &big_b, &expected);
}

// ---------------------------------------------------------------------------
// Loading options, files, errors
// ---------------------------------------------------------------------------

#[test]
fn module_loading_options_logs_and_files() {
    let Some(ctx) = gpu_context("module_loading_options_logs_and_files") else {
        return;
    };

    // Explicit JIT options + verbose log capture.
    let options = LoadOptions::new()
        .with_optimization_level(2)
        .with_verbose_log(true)
        .with_info_log_bytes(64 * 1024)
        .with_error_log_bytes(64 * 1024);
    let module = Module::from_ptx_with_options(&ctx, VECTOR_ADD_PTX, &options)
        .expect("load with explicit JIT options");
    println!("JIT info log (verbose): {:?}", module.info_log());
    println!("JIT error log: {:?}", module.error_log());
    assert!(module.error_log().is_empty());
    let info = module.ptx_info();
    assert_eq!(info.version, (8, 0));
    assert_eq!(info.target, "sm_80");
    assert_eq!(info.address_size, Some(64));
    assert_eq!(info.entry_names(), vec!["vector_add"]);

    // The explicitly-optimised module still runs correctly.
    let kernel = module.kernel("vector_add").unwrap();
    let (a, b) = make_inputs(1000);
    let got = launch_vector_add(&ctx, &kernel, &a, &b, 256);
    assert_f32_bits_eq(&got, &cpu_add(&a, &b), "optimised module");

    // max_registers option.
    let capped = LoadOptions::new().with_max_registers(32).with_info_log_bytes(0);
    let module_capped = Module::from_ptx_with_options(&ctx, VECTOR_ADD_PTX, &capped).unwrap();
    let kernel_capped = module_capped.kernel("vector_add").unwrap();
    let got = launch_vector_add(&ctx, &kernel_capped, &a, &b, 256);
    assert_f32_bits_eq(&got, &cpu_add(&a, &b), "register-capped module");

    // Invalid option values are rejected before calling the driver.
    let bad = LoadOptions::new().with_optimization_level(7);
    let err = Module::from_ptx_with_options(&ctx, VECTOR_ADD_PTX, &bad).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err:?}");
    assert!(err.to_string().contains("optimization level"), "{err}");
    assert!(module.kernel("does_not_exist").is_err());

    // Loading directly from the bundled file.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kernels/vector_add.ptx");
    let file_module = Module::from_ptx_file(&ctx, path).expect("load .ptx file");
    assert_eq!(file_module.ptx_info(), module.ptx_info());
    let file_kernel = file_module.kernel("vector_add").unwrap();
    let got = launch_vector_add(&ctx, &file_kernel, &a, &b, 128);
    assert_f32_bits_eq(&got, &cpu_add(&a, &b), "file-loaded module");

    // Loading through Context::load_module_file from a temporary copy.
    let temp_path = std::env::temp_dir().join(format!(
        "cuda_oxide_ptx_test_{}_vector_add.ptx",
        std::process::id()
    ));
    std::fs::write(&temp_path, VECTOR_ADD_PTX).unwrap();
    let temp_module = ctx.load_module_file(&temp_path).expect("load temp file");
    assert_eq!(temp_module.kernel("vector_add").unwrap().param_count(), Some(4));
    let _ = std::fs::remove_file(&temp_path);

    // Missing file -> I/O error.
    let missing = Module::from_ptx_file(&ctx, "this/file/does/not/exist.ptx").unwrap_err();
    assert!(matches!(missing, Error::Io(_)), "{missing:?}");
}

#[test]
fn ptx_errors_are_reported_with_diagnostics() {
    let Some(ctx) = gpu_context("ptx_errors_are_reported_with_diagnostics") else {
        return;
    };

    // 1. Static validation failure: never reaches the driver.
    let no_version = ".target sm_80\n.address_size 64\n.entry k() { ret; }\n";
    let err = Module::from_ptx(&ctx, no_version).unwrap_err();
    match &err {
        Error::PtxValidation(violations) => {
            assert!(violations.iter().any(|v| v.message.contains(".version")));
        }
        other => panic!("expected PtxValidation, got {other:?}"),
    }
    assert!(err.to_string().contains(".version"), "{err}");

    let malformed = ".version 8.0\n.target sm_80\n.entry k(.u64 a) {\n  ret;\n}\n";
    let err = Module::from_ptx(&ctx, malformed).unwrap_err();
    assert!(matches!(err, Error::PtxValidation(_)), "{err:?}");
    assert!(err.to_string().contains("line 3"), "{err}");

    // 2. Passes local validation, but ptxas rejects the instruction. The
    //    captured CU_JIT_ERROR_LOG_BUFFER text must be in the error.
    let bad_instruction = "\
.version 8.0
.target sm_80
.address_size 64
.visible .entry broken(.param .u64 a) {
    bogus_instruction_xyz %rd1, %rd2;
    ret;
}
";
    let err = Module::from_ptx(&ctx, bad_instruction).unwrap_err();
    match &err {
        Error::JitCompilation {
            code,
            name,
            error_log,
        } => {
            assert_ne!(*code, 0);
            assert!(name.starts_with("CUDA_ERROR_"), "unexpected error name {name}");
            assert!(
                error_log.contains("bogus_instruction_xyz"),
                "error log did not name the bad instruction: {error_log:?}"
            );
            println!("captured JIT error log for bad PTX:\n{error_log}");
        }
        other => panic!("expected JitCompilation, got {other:?}"),
    }
    assert!(err.cuda_code().is_some());
    assert!(err.to_string().contains("bogus_instruction_xyz"), "{err}");

    // 3. Valid PTX that references an entry in the parameter list only is
    //    still loadable; asking for a kernel that does not exist gives
    //    KernelNotFound instead of a generic CUDA error.
    let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
    match module.kernel("vector_sub").unwrap_err() {
        Error::KernelNotFound { name } => assert_eq!(name, "vector_sub"),
        other => panic!("expected KernelNotFound, got {other:?}"),
    }
    assert!(matches!(
        module.kernel("").unwrap_err(),
        Error::InvalidArgument(_)
    ));
    assert!(matches!(
        module.kernel("bad\0name").unwrap_err(),
        Error::InvalidArgument(_)
    ));
    // Existing kernel still works after all those failures.
    let kernel = module.kernel("vector_add").unwrap();
    let got = launch_vector_add(&ctx, &kernel, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 256);
    assert_eq!(got, vec![5.0, 7.0, 9.0]);
}

// ---------------------------------------------------------------------------
// Launch configuration and argument validation
// ---------------------------------------------------------------------------

#[test]
fn launch_argument_and_config_errors() {
    let Some(ctx) = gpu_context("launch_argument_and_config_errors") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
    let kernel = module.kernel("vector_add").unwrap();

    let n = 512usize;
    let (a, b) = make_inputs(n);
    let da = DeviceBuffer::from_slice(&ctx, &a).unwrap();
    let db = DeviceBuffer::from_slice(&ctx, &b).unwrap();
    let dc = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
    let n_u32 = n as u32;
    let config = LaunchConfig::for_1d(n, 256).unwrap();

    // Too few arguments.
    let err = kernel.launch(&config, &[&da, &db, &dc]).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err:?}");
    let text = err.to_string();
    assert!(text.contains("expects 4 argument(s) (a, b, c, n)"), "{text}");
    assert!(text.contains("but 3 were supplied"), "{text}");

    // Too many arguments.
    let err = kernel.launch(&config, &[&da, &db, &dc, &n_u32, &n_u32]).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "{err:?}");
    assert!(err.to_string().contains("but 5 were supplied"), "{err}");

    // Zero grid/block dimensions.
    let err = kernel
        .launch(&LaunchConfig::new(Dim3::new(0, 1, 1), Dim3::d1(256)), &[&da, &db, &dc, &n_u32])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("grid dimensions"), "{err}");

    let err = kernel
        .launch(&LaunchConfig::new(Dim3::d1(2), Dim3::new(0, 1, 1)), &[&da, &db, &dc, &n_u32])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("block dimensions"), "{err}");

    // Block larger than the device's max threads per block.
    let too_big = LaunchConfig::new(Dim3::d1(1), Dim3::new(2048, 1, 1));
    let err = kernel.launch(&too_big, &[&da, &db, &dc, &n_u32]).unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("exceeds the device limit"), "{err}");

    let too_many_threads = LaunchConfig::new(Dim3::d1(1), Dim3::new(1024, 2, 1));
    let err = kernel
        .launch(&too_many_threads, &[&da, &db, &dc, &n_u32])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("threads per block"), "{err}");

    // Grid y beyond the device limit.
    let grid_y = LaunchConfig::new(Dim3::new(1, 65536, 1), Dim3::d1(256));
    let err = kernel.launch(&grid_y, &[&da, &db, &dc, &n_u32]).unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("grid.y"), "{err}");

    // Dynamic shared memory above the default per-block limit.
    let too_much_smem = LaunchConfig::for_1d(n, 256)
        .unwrap()
        .with_shared_mem(48 * 1024 + 1);
    let err = kernel
        .launch(&too_much_smem, &[&da, &db, &dc, &n_u32])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidLaunchConfig(_)), "{err:?}");
    assert!(err.to_string().contains("shared memory"), "{err}");

    // None of the rejected launches should have written to c; a valid launch
    // with some dynamic shared memory still works.
    let ok_with_smem = LaunchConfig::for_1d(n, 256).unwrap().with_shared_mem(1024);
    kernel
        .launch(&ok_with_smem, &[&da, &db, &dc, &n_u32])
        .expect("launch with 1 KiB of dynamic shared memory");
    let got = dc.copy_to_vec().unwrap();
    assert_f32_bits_eq(&got, &cpu_add(&a, &b), "launch with shared memory");

    // Kernel introspection reports plausible attributes when available.
    if let Some(regs) = kernel.num_registers() {
        assert!(regs > 0 && regs < 256, "unexpected register count {regs}");
    }
    if let Some(local) = kernel.local_size_bytes() {
        assert_eq!(local, 0, "vector_add spills nothing to local memory");
    }
    if let Some(max_threads) = kernel.max_threads_per_block() {
        assert!(max_threads >= 256);
    }
}

// ---------------------------------------------------------------------------
// Multiple modules / unload & reload
// ---------------------------------------------------------------------------

#[test]
fn multiple_modules_and_reload_cycles() {
    let Some(ctx) = gpu_context("multiple_modules_and_reload_cycles") else {
        return;
    };

    // Two modules loaded at the same time, interleaved launches.
    let n = 1500usize;
    let (a, b) = make_inputs(n);
    let da = DeviceBuffer::from_slice(&ctx, &a).unwrap();
    let db = DeviceBuffer::from_slice(&ctx, &b).unwrap();
    let d_sum = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
    let d_prod = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
    let n_u32 = n as u32;
    let config = LaunchConfig::for_1d(n, 256).unwrap();

    let add_ptx = VECTOR_ADD_PTX.to_string();
    let mul_ptx = generate_binary_elementwise("vector_mul", BinaryOp::Mul, ScalarType::F32).unwrap();

    let add_module = ctx.load_module(&add_ptx).unwrap();
    {
        let mul_module = ctx.load_module(&mul_ptx).unwrap();
        let add_kernel = add_module.kernel("vector_add").unwrap();
        let mul_kernel = mul_module.kernel("vector_mul").unwrap();

        for _ in 0..3 {
            add_kernel
                .launch(&config, &[&da, &db, &d_sum, &n_u32])
                .unwrap();
            mul_kernel
                .launch(&config, &[&da, &db, &d_prod, &n_u32])
                .unwrap();
        }
        let sum = d_sum.copy_to_vec().unwrap();
        let prod = d_prod.copy_to_vec().unwrap();
        assert_f32_bits_eq(&sum, &cpu_add(&a, &b), "add in first module");
        let expected_prod: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
        assert_f32_bits_eq(&prod, &expected_prod, "mul in second module");
        // `mul_module` (and `mul_kernel`) are dropped here, unloading only it.
    }

    // The first module must still be usable after the second was unloaded.
    let add_kernel = add_module.kernel("vector_add").unwrap();
    add_kernel
        .launch(&config, &[&da, &db, &d_sum, &n_u32])
        .unwrap();
    assert_f32_bits_eq(&d_sum.copy_to_vec().unwrap(), &cpu_add(&a, &b), "surviving module");

    // Reload cycles: repeated load -> resolve -> launch -> unload.
    for round in 0..20 {
        let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
        let kernel = module.kernel("vector_add").unwrap();
        let got = launch_vector_add(&ctx, &kernel, &a[..333], &b[..333], 96);
        assert_f32_bits_eq(&got, &cpu_add(&a[..333], &b[..333]), &format!("reload round {round}"));
    }

    // Many modules alive simultaneously (separate allocations, no handle reuse issues).
    let mut modules = Vec::new();
    for _ in 0..8 {
        modules.push(ctx.load_module(&add_ptx).unwrap());
    }
    let kernels: Vec<Kernel<'_>> = modules.iter().map(|m| m.kernel("vector_add").unwrap()).collect();
    kernels[3]
        .launch(&config, &[&da, &db, &d_sum, &n_u32])
        .unwrap();
    let sum = d_sum.copy_to_vec().unwrap();
    assert_f32_bits_eq(&sum, &cpu_add(&a, &b), "third of eight modules");
    drop(kernels);
    drop(modules);
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

#[test]
fn streams_execute_asynchronously_and_synchronize() {
    let Some(ctx) = gpu_context("streams_execute_asynchronously_and_synchronize") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
    let kernel = module.kernel("vector_add").unwrap();

    let stream1 = ctx.create_stream().expect("create stream 1");
    let stream2 = ctx.create_stream().expect("create stream 2");

    let n1 = 1000usize;
    let n2 = 4097usize;
    let (a1, b1) = make_inputs(n1);
    let (a2, b2): (Vec<f32>, Vec<f32>) = {
        let (a, b) = make_inputs(n2);
        (a.iter().map(|x| -x).collect(), b.iter().map(|y| y + 3.0).collect())
    };

    let da1 = DeviceBuffer::from_slice(&ctx, &a1).unwrap();
    let db1 = DeviceBuffer::from_slice(&ctx, &b1).unwrap();
    let dc1 = DeviceBuffer::<f32>::new(&ctx, n1).unwrap();
    let da2 = DeviceBuffer::from_slice(&ctx, &a2).unwrap();
    let db2 = DeviceBuffer::from_slice(&ctx, &b2).unwrap();
    let dc2 = DeviceBuffer::<f32>::new(&ctx, n2).unwrap();

    let cfg1 = LaunchConfig::for_1d(n1, 256).unwrap();
    let cfg2 = LaunchConfig::for_1d(n2, 128).unwrap();
    let n1_u32 = n1 as u32;
    let n2_u32 = n2 as u32;
    let args1: [&dyn KernelParam; 4] = [&da1, &db1, &dc1, &n1_u32];
    let args2: [&dyn KernelParam; 4] = [&da2, &db2, &dc2, &n2_u32];

    // Queue both launches without waiting, then wait explicitly.
    {
        let guard1 = kernel.launch_on(&cfg1, &stream1, &args1).expect("launch on stream 1");
        let guard2 = kernel.launch_on(&cfg2, &stream2, &args2).expect("launch on stream 2");
        guard1.synchronize().expect("stream 1 synchronize");
        drop(guard2); // Drop synchronizes stream 2.
    }

    assert_f32_bits_eq(&dc1.copy_to_vec().unwrap(), &cpu_add(&a1, &b1), "stream 1 result");
    assert_f32_bits_eq(&dc2.copy_to_vec().unwrap(), &cpu_add(&a2, &b2), "stream 2 result");

    // Chain several launches on one stream; the guard of the last launch
    // waits for all previously queued work as well.
    let (a3, b3) = make_inputs(777);
    let da3 = DeviceBuffer::from_slice(&ctx, &a3).unwrap();
    let db3 = DeviceBuffer::from_slice(&ctx, &b3).unwrap();
    let dc3 = DeviceBuffer::<f32>::new(&ctx, 777).unwrap();
    let n3 = 777u32;
    let cfg3 = LaunchConfig::for_1d(777, 64).unwrap();
    let args3: [&dyn KernelParam; 4] = [&da3, &db3, &dc3, &n3];
    for _ in 0..10 {
        let guard = kernel.launch_on(&cfg3, &stream1, &args3).unwrap();
        drop(guard);
    }
    assert_f32_bits_eq(&dc3.copy_to_vec().unwrap(), &cpu_add(&a3, &b3), "chained stream launches");

    // Stream::synchronize on an idle stream is fine, and dropping streams works.
    stream1.synchronize().unwrap();
    stream2.synchronize().unwrap();
    let stream3 = ctx.create_stream().unwrap();
    {
        let guard = kernel.launch_on(&cfg1, &stream3, &args1).unwrap();
        drop(guard);
    }
    assert_f32_bits_eq(&dc1.copy_to_vec().unwrap(), &cpu_add(&a1, &b1), "stream 3 result");
    drop(stream3);
}

// ---------------------------------------------------------------------------
// Timing smoke test (not a benchmark; just proves repeated launches are fast)
// ---------------------------------------------------------------------------

#[test]
fn repeated_launches_timing_smoke() {
    let Some(ctx) = gpu_context("repeated_launches_timing_smoke") else {
        return;
    };
    let module = ctx.load_module(VECTOR_ADD_PTX).unwrap();
    let kernel = module.kernel("vector_add").unwrap();

    let n = 1usize << 20;
    let (a, b) = make_inputs(n);
    let da = DeviceBuffer::from_slice(&ctx, &a).unwrap();
    let db = DeviceBuffer::from_slice(&ctx, &b).unwrap();
    let dc = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
    let n_u32 = n as u32;
    let config = LaunchConfig::for_1d(n, DEFAULT_BLOCK_SIZE).unwrap();

    for _ in 0..5 {
        kernel.launch(&config, &[&da, &db, &dc, &n_u32]).unwrap();
    }
    let start = Instant::now();
    const ITERS: usize = 50;
    for _ in 0..ITERS {
        kernel.launch(&config, &[&da, &db, &dc, &n_u32]).unwrap();
    }
    let elapsed = start.elapsed();
    let bytes = 3.0 * n as f64 * 4.0 * ITERS as f64;
    let gbps = bytes / elapsed.as_secs_f64() / 1e9;
    println!(
        "1 Mi-element vector_add: {:.2} us/launch, {:.1} GB/s effective over {ITERS} launches",
        elapsed.as_secs_f64() * 1e6 / ITERS as f64,
        gbps
    );

    assert_f32_bits_eq(&dc.copy_to_vec().unwrap(), &cpu_add(&a, &b), "timed result");
    // Extremely generous sanity bound: even a slow GPU should beat 1 GB/s.
    assert!(gbps > 1.0, "implausibly low effective bandwidth {gbps} GB/s");
}
