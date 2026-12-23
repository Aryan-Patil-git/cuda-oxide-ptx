//! End-to-end example: load `vector_add.ptx`, JIT-compile it with the CUDA
//! driver, launch it on `1 << 20` floats (plus a larger, HBM-bound size),
//! verify against a CPU reference and report latency and effective memory
//! bandwidth.
//!
//! Run with:
//!
//! ```text
//! cargo run --example run_kernel --release
//! ```

use std::time::Instant;

use cuda_oxide_ptx::{
    driver_version, validate_ptx, Context, Device, DeviceBuffer, Error, Kernel, KernelParam,
    LaunchConfig, Result, DEFAULT_BLOCK_SIZE, VECTOR_ADD_PTX,
};

const SMALL_ELEMENTS: usize = 1 << 20; // 4 MiB per buffer: L2-resident on modern GPUs
const LARGE_ELEMENTS: usize = 1 << 25; // 128 MiB per buffer: HBM-bound
const WARMUP_LAUNCHES: usize = 5;
const TIMED_LAUNCHES: usize = 100;

fn main() {
    if let Err(err) = run() {
        eprintln!("run_kernel failed: {err}");
        if matches!(err, Error::DriverUnavailable(_)) {
            eprintln!(
                "No CUDA driver library / NVIDIA GPU is available on this machine, so the example cannot run."
            );
        }
        std::process::exit(1);
    }
}

struct CaseResult {
    elements: usize,
    grid_x: u32,
    block_x: u32,
    avg_us: f64,
    bandwidth_gbps: f64,
    mismatches: usize,
    max_abs_diff: f32,
    c0: f32,
}

fn run_case(
    ctx: &Context,
    kernel: &Kernel<'_>,
    elements: usize,
    block_size: u32,
    warmup: usize,
    timed: usize,
) -> Result<CaseResult> {
    // Host data and CPU reference.
    let host_a: Vec<f32> = (0..elements)
        .map(|i| ((i % 1024) as f32) * 0.25 - 100.0)
        .collect();
    let host_b: Vec<f32> = (0..elements)
        .map(|i| ((i * 7) % 997) as f32 * 0.5)
        .collect();
    let reference: Vec<f32> = host_a.iter().zip(host_b.iter()).map(|(a, b)| a + b).collect();

    // Device buffers (H2D uploads happen in from_slice).
    let dev_a = DeviceBuffer::from_slice(ctx, &host_a)?;
    let dev_b = DeviceBuffer::from_slice(ctx, &host_b)?;
    let dev_c = DeviceBuffer::<f32>::new(ctx, elements)?;

    let config = LaunchConfig::for_1d(elements, block_size)?;
    let n_u32 = elements as u32;
    let args: [&dyn KernelParam; 4] = [&dev_a, &dev_b, &dev_c, &n_u32];

    for _ in 0..warmup {
        kernel.launch(&config, &args)?;
    }

    // Each `launch` includes cuCtxSynchronize, so this is end-to-end latency
    // (launch overhead + kernel execution + sync).
    let start = Instant::now();
    for _ in 0..timed {
        kernel.launch(&config, &args)?;
    }
    let elapsed = start.elapsed();
    let avg_secs = elapsed.as_secs_f64() / timed as f64;
    let traffic_bytes = 3.0 * (elements as f64) * std::mem::size_of::<f32>() as f64;
    let bandwidth_gbps = traffic_bytes / avg_secs / 1e9;

    // Download and verify bit-for-bit against the CPU reference.
    let mut host_c = vec![0.0f32; elements];
    dev_c.copy_to_host(&mut host_c)?;
    let mut mismatches = 0usize;
    let mut max_abs_diff = 0.0f32;
    for (got, want) in host_c.iter().zip(reference.iter()) {
        if got.to_bits() != want.to_bits() {
            mismatches += 1;
            max_abs_diff = max_abs_diff.max((got - want).abs());
        }
    }

    Ok(CaseResult {
        elements,
        grid_x: config.grid.x,
        block_x: config.block.x,
        avg_us: avg_secs * 1e6,
        bandwidth_gbps,
        mismatches,
        max_abs_diff,
        c0: host_c[0],
    })
}

fn run() -> Result<()> {
    // --- 1. Discover the driver and device ---------------------------------
    let version = driver_version()?;
    println!(
        "CUDA driver version: {} ({})",
        version,
        format_driver_version(version)
    );

    let devices = Device::list()?;
    println!("CUDA devices found: {}", devices.len());
    for device in &devices {
        println!("  - {device}");
    }
    let device = Device::get(0)?;
    let cc = device.compute_capability();
    let attrs = device.attributes();
    let peak_bw = device.peak_memory_bandwidth_gbps();
    println!();
    println!("Selected device : {}", device.name());
    println!("Compute capability: {}.{}", cc.0, cc.1);
    println!(
        "SMs: {} | warp size: {} | max threads/block: {} | max threads/SM: {}",
        attrs.multiprocessor_count,
        attrs.warp_size,
        attrs.max_threads_per_block,
        attrs.max_threads_per_multiprocessor
    );
    println!(
        "Shared memory/block: {} B | L2 cache: {} MiB | memory bus: {}-bit @ {} MHz (theoretical peak {:.1} GB/s)",
        attrs.max_shared_memory_per_block,
        attrs.l2_cache_size / (1024 * 1024),
        attrs.memory_bus_width_bits,
        attrs.memory_clock_rate_khz / 1000,
        peak_bw
    );

    // --- 2. Create a context on the GPU ------------------------------------
    let ctx = Context::new(0)?;
    let mem = ctx.memory_info()?;
    println!(
        "Context ready  : {:.2} GiB free / {:.2} GiB total device memory",
        mem.free_bytes as f64 / 1024.0_f64.powi(3),
        mem.total_bytes as f64 / 1024.0_f64.powi(3)
    );

    // --- 3. Validate + JIT-compile the PTX and resolve the kernel ----------
    let info = validate_ptx(VECTOR_ADD_PTX)?;
    println!();
    println!("PTX            : {info}");
    let module = ctx.load_module(VECTOR_ADD_PTX)?;
    if !module.error_log().is_empty() {
        println!("JIT error log  : {}", module.error_log());
    }
    if !module.info_log().is_empty() {
        println!("JIT info log   : {}", module.info_log());
    }
    let kernel = module.kernel("vector_add")?;
    let params: Vec<&str> = kernel.params().iter().map(|p| p.name.as_str()).collect();
    println!(
        "Kernel         : '{}' with params ({}) | registers/thread: {} | max threads/block: {}",
        kernel.name(),
        params.join(", "),
        kernel
            .num_registers()
            .map(|r| r.to_string())
            .unwrap_or_else(|| "n/a".to_string()),
        kernel
            .max_threads_per_block()
            .map(|r| r.to_string())
            .unwrap_or_else(|| "n/a".to_string()),
    );

    // --- 4. Run and verify -------------------------------------------------
    let cases = [
        (SMALL_ELEMENTS, "L2-resident working set (4 MiB per buffer)"),
        (LARGE_ELEMENTS, "HBM-bound working set (128 MiB per buffer)"),
    ];
    let mut failed = false;

    for (elements, label) in cases {
        let result = run_case(
            &ctx,
            &kernel,
            elements,
            DEFAULT_BLOCK_SIZE,
            WARMUP_LAUNCHES,
            TIMED_LAUNCHES,
        )?;
        let traffic_bytes = 3.0 * result.elements as f64 * 4.0;
        println!();
        println!("--- {label} ---------------------------------------------");
        println!(
            "Elements       : {} ({} blocks x {} threads, {} MiB traffic per launch)",
            result.elements,
            result.grid_x,
            result.block_x,
            traffic_bytes / (1024.0 * 1024.0)
        );
        println!(
            "Timing         : {} warm-up + {} timed launches -> {:.2} us per launch (launch + sync)",
            WARMUP_LAUNCHES, TIMED_LAUNCHES, result.avg_us
        );
        println!(
            "Bandwidth      : {:.2} GB/s effective ({:.1}% of the {:.1} GB/s theoretical HBM peak)",
            result.bandwidth_gbps,
            100.0 * result.bandwidth_gbps / peak_bw,
            peak_bw
        );
        if result.elements <= SMALL_ELEMENTS {
            println!(
                "Note           : this working set ({:.1} MiB) fits inside the {} MiB L2 cache, so L2 bandwidth (not HBM) is measured.",
                traffic_bytes / (1024.0 * 1024.0),
                attrs.l2_cache_size / (1024 * 1024)
            );
        }
        if result.mismatches == 0 {
            println!(
                "Verification   : PASS - all {} results match the CPU reference bit-for-bit (c[0] = {})",
                result.elements, result.c0
            );
        } else {
            failed = true;
            println!(
                "Verification   : FAIL - {} mismatches, max |GPU - CPU| = {:e}",
                result.mismatches, result.max_abs_diff
            );
        }
    }

    if failed {
        eprintln!("vector_add produced incorrect results");
        std::process::exit(2);
    }
    Ok(())
}

fn format_driver_version(version: i32) -> String {
    format!("{}.{}", version / 1000, (version % 1000) / 10)
}
