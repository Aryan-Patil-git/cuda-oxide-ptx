//! Small standalone benchmark with plain `std::time::Instant` (no Criterion),
//! handy for a quick look at latency, HBM/L2 bandwidth and copy throughput.
//!
//! ```text
//! cargo run --example bench_manual --release
//! ```

use std::hint::black_box;
use std::time::Instant;

use cuda_oxide_ptx::{
    Context, DeviceBuffer, Error, KernelParam, LaunchConfig, Result, DEFAULT_BLOCK_SIZE,
    VECTOR_ADD_PTX,
};

fn main() {
    if let Err(err) = run() {
        eprintln!("bench_manual failed: {err}");
        if matches!(err, Error::DriverUnavailable(_)) {
            eprintln!("SKIP: no CUDA driver / NVIDIA GPU available on this machine.");
            return;
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let ctx = Context::new(0)?;
    let device = ctx.device();
    let attrs = device.attributes();
    let peak_bw = device.peak_memory_bandwidth_gbps();
    let l2_bytes = attrs.l2_cache_size.max(0) as u64;
    println!("Device: {}", device.name());
    println!(
        "Theoretical HBM bandwidth: {:.1} GB/s | L2 cache: {} MiB | SMs: {}",
        peak_bw,
        l2_bytes / (1024 * 1024),
        attrs.multiprocessor_count
    );

    let module = ctx.load_module(VECTOR_ADD_PTX)?;
    let kernel = module.kernel("vector_add")?;

    // --- Kernel throughput at several working-set sizes --------------------
    println!();
    println!("vector_add (f32, c = a + b), block size {DEFAULT_BLOCK_SIZE}, launch + ctx sync per iteration");
    println!(
        "{:>12} {:>10} {:>10} {:>12} {:>11} {:>9}  working set",
        "elements", "MB moved", "iters", "avg us", "GB/s", "% of HBM"
    );
    for &n in &[1usize << 12, 1 << 16, 1 << 20, 1 << 22, 1 << 24, 1 << 25] {
        let traffic = 3.0 * n as f64 * 4.0;
        let iters = if n <= 1 << 20 {
            200
        } else if n <= 1 << 24 {
            50
        } else {
            20
        };
        let host_a = vec![1.0f32; n];
        let host_b = vec![2.0f32; n];
        let da = DeviceBuffer::from_slice(&ctx, &host_a)?;
        let db = DeviceBuffer::from_slice(&ctx, &host_b)?;
        let dc = DeviceBuffer::<f32>::new(&ctx, n)?;
        let config = LaunchConfig::for_1d(n, DEFAULT_BLOCK_SIZE)?;
        let n_u32 = n as u32;
        let args: [&dyn KernelParam; 4] = [&da, &db, &dc, &n_u32];
        for _ in 0..5 {
            kernel.launch(&config, &args)?;
        }
        let start = Instant::now();
        for _ in 0..iters {
            kernel.launch(&config, &args)?;
        }
        let secs = start.elapsed().as_secs_f64() / iters as f64;
        let gbps = traffic / secs / 1e9;
        let working_set = if (traffic as u64) <= l2_bytes {
            "fits in L2"
        } else {
            "exceeds L2 (HBM)"
        };
        println!(
            "{:>12} {:>10.3} {:>10} {:>12.2} {:>11.2} {:>8.1}%  {}",
            n,
            traffic / 1e6,
            iters,
            secs * 1e6,
            gbps,
            100.0 * gbps / peak_bw,
            working_set
        );
    }

    // --- Launch latency (single block, 1 element per thread) ---------------
    println!();
    println!("Launch latency (1 block x 256 threads, 256 elements)");
    {
        let n = 256usize;
        let da = DeviceBuffer::from_slice(&ctx, &vec![1.0f32; n])?;
        let db = DeviceBuffer::from_slice(&ctx, &vec![2.0f32; n])?;
        let dc = DeviceBuffer::<f32>::new(&ctx, n)?;
        let n_u32 = n as u32;
        let config = LaunchConfig::for_1d(n, 256)?;
        let args: [&dyn KernelParam; 4] = [&da, &db, &dc, &n_u32];
        let stream = ctx.create_stream()?;

        for _ in 0..20 {
            kernel.launch(&config, &args)?;
        }
        let iters = 500;
        let start = Instant::now();
        for _ in 0..iters {
            kernel.launch(&config, &args)?;
        }
        let default_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..20 {
            let guard = kernel.launch_on(&config, &stream, &args)?;
            guard.synchronize()?;
        }
        let start = Instant::now();
        for _ in 0..iters {
            let guard = kernel.launch_on(&config, &stream, &args)?;
            guard.synchronize()?;
        }
        let stream_us = start.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("  default stream (launch + cuCtxSynchronize): {default_us:.2} us");
        println!("  explicit stream (launch_on + cuStreamSynchronize): {stream_us:.2} us");
    }

    // --- Host <-> device copy bandwidth ------------------------------------
    println!();
    println!("Host <-> device copies (128 MiB f32 buffer)");
    {
        let n = 1usize << 25;
        let host_src = vec![1.0f32; n];
        let mut host_dst = vec![0.0f32; n];
        let mut device_buf = DeviceBuffer::<f32>::new(&ctx, n)?;
        let bytes = (n * 4) as f64;
        let iters = 20;

        device_buf.copy_from_host(&host_src)?;
        let start = Instant::now();
        for _ in 0..iters {
            device_buf.copy_from_host(black_box(&host_src))?;
        }
        let h2d_secs = start.elapsed().as_secs_f64() / iters as f64;

        let start = Instant::now();
        for _ in 0..iters {
            device_buf.copy_to_host(black_box(&mut host_dst))?;
        }
        let d2h_secs = start.elapsed().as_secs_f64() / iters as f64;

        println!(
            "  H2D: {:.2} GB/s ({:.2} ms per copy)",
            bytes / h2d_secs / 1e9,
            h2d_secs * 1e3
        );
        println!(
            "  D2H: {:.2} GB/s ({:.2} ms per copy)",
            bytes / d2h_secs / 1e9,
            d2h_secs * 1e3
        );
    }

    // --- CPU reference (single thread) -------------------------------------
    println!();
    println!("CPU reference: single-threaded f32 vector add");
    {
        let n = 1usize << 22;
        let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
        let b: Vec<f32> = (0..n).map(|i| 1.0 - (i % 97) as f32 * 0.5).collect();
        let mut c = vec![0.0f32; n];
        let traffic = 3.0 * n as f64 * 4.0;
        // Warm up the pages.
        for ((x, y), z) in a.iter().zip(&b).zip(c.iter_mut()) {
            *z = x + y;
        }
        let iters = 10;
        let start = Instant::now();
        for _ in 0..iters {
            for ((x, y), z) in black_box(&a).iter().zip(black_box(&b).iter()).zip(c.iter_mut()) {
                *z = x + y;
            }
        }
        let secs = start.elapsed().as_secs_f64() / iters as f64;
        println!(
            "  {} elements: {:.2} ms per pass -> {:.2} GB/s equivalent (3 x 4 bytes per element)",
            n,
            secs * 1e3,
            traffic / secs / 1e9
        );
    }

    Ok(())
}
