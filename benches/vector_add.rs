//! Criterion benchmarks: kernel latency, effective memory bandwidth, host <->
//! device copies and a single-threaded CPU reference for comparison.
//!
//! Run with `cargo bench` (or `cargo bench -- --quick` for a fast pass).
//! If no CUDA device is available the GPU benchmarks are skipped with a
//! message and the CPU reference still runs.

use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use cuda_oxide_ptx::{Context, DeviceBuffer, KernelParam, LaunchConfig, VECTOR_ADD_PTX};

/// Bytes moved per `vector_add` element: read a, read b, write c (f32 each).
const BYTES_PER_VECTOR_ADD_ELEMENT: u64 = 12;

fn cpu_vector_add(a: &[f32], b: &[f32], c: &mut [f32]) {
    for ((x, y), z) in a.iter().zip(b.iter()).zip(c.iter_mut()) {
        *z = *x + *y;
    }
}

fn benchmark_gpu(c: &mut Criterion) {
    let ctx = match Context::new(0) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("cuda-oxide-ptx: skipping GPU benchmarks (no usable CUDA device: {e})");
            return;
        }
    };
    let module = match ctx.load_module(VECTOR_ADD_PTX) {
        Ok(module) => module,
        Err(e) => {
            eprintln!("cuda-oxide-ptx: skipping GPU benchmarks (PTX module failed to load: {e})");
            return;
        }
    };
    let kernel = module.kernel("vector_add").expect("vector_add entry exists");
    let block = 256u32;

    // --- Kernel latency: a single block, dominated by launch + sync cost. ---
    {
        let n = block as usize;
        let a = DeviceBuffer::from_slice(&ctx, &[1.0f32; 256]).unwrap();
        let b = DeviceBuffer::from_slice(&ctx, &[2.0f32; 256]).unwrap();
        let d = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
        let n_u32 = n as u32;
        let config = LaunchConfig::for_1d(n, block).unwrap();
        let args: [&dyn KernelParam; 4] = [&a, &b, &d, &n_u32];
        kernel.launch(&config, &args).unwrap(); // warm-up / JIT

        let mut group = c.benchmark_group("gpu_kernel_latency");
        group.sample_size(50);
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("vector_add_1_block_launch_and_sync", |bencher| {
            bencher.iter(|| {
                kernel.launch(&config, black_box(&args)).unwrap();
            });
        });

        let stream = ctx.create_stream().unwrap();
        group.bench_function("vector_add_1_block_launch_on_stream_and_sync", |bencher| {
            bencher.iter(|| {
                let guard = kernel
                    .launch_on(&config, &stream, black_box(&args))
                    .unwrap();
                guard.synchronize().unwrap();
            });
        });
        group.finish();
    }

    // --- Bandwidth at several working-set sizes (L2-resident -> HBM). ---
    for &n in &[1usize << 12, 1 << 20, 1 << 24] {
        let host_a = vec![1.0f32; n];
        let host_b = vec![2.0f32; n];
        let a = DeviceBuffer::from_slice(&ctx, &host_a).unwrap();
        let b = DeviceBuffer::from_slice(&ctx, &host_b).unwrap();
        let d = DeviceBuffer::<f32>::new(&ctx, n).unwrap();
        let n_u32 = n as u32;
        let config = LaunchConfig::for_1d(n, block).unwrap();
        let args: [&dyn KernelParam; 4] = [&a, &b, &d, &n_u32];
        kernel.launch(&config, &args).unwrap(); // warm-up / JIT

        let mut group = c.benchmark_group("gpu_kernel_bandwidth");
        group.throughput(Throughput::Bytes(n as u64 * BYTES_PER_VECTOR_ADD_ELEMENT));
        group.sample_size(if n >= 1 << 24 { 10 } else { 50 });
        group.measurement_time(Duration::from_secs(2));
        group.bench_function(BenchmarkId::new("vector_add_f32", n), |bencher| {
            bencher.iter(|| {
                kernel.launch(&config, black_box(&args)).unwrap();
            });
        });
        group.finish();
    }

    // --- Host <-> device transfer bandwidth (64 MiB f32 buffer). ---
    {
        let n = 1usize << 24;
        let host_src = vec![1.0f32; n];
        let mut host_dst = vec![0.0f32; n];
        let mut device = DeviceBuffer::<f32>::new(&ctx, n).unwrap();

        let mut group = c.benchmark_group("host_device_copy");
        group.throughput(Throughput::Bytes(n as u64 * 4));
        group.sample_size(20);
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("h2d_64mib", |bencher| {
            bencher.iter(|| {
                device.copy_from_host(black_box(&host_src)).unwrap();
            });
        });
        group.bench_function("d2h_64mib", |bencher| {
            bencher.iter(|| {
                device.copy_to_host(black_box(&mut host_dst)).unwrap();
            });
        });
        group.finish();
    }
}

fn benchmark_cpu(c: &mut Criterion) {
    let n = 1usize << 20;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let b: Vec<f32> = (0..n).map(|i| 1.0 - (i % 97) as f32 * 0.5).collect();
    let mut out = vec![0.0f32; n];

    let mut group = c.benchmark_group("cpu_reference");
    group.throughput(Throughput::Bytes(n as u64 * BYTES_PER_VECTOR_ADD_ELEMENT));
    group.sample_size(30);
    group.measurement_time(Duration::from_secs(2));
    group.bench_function(BenchmarkId::new("vector_add_f32_single_thread", n), |bencher| {
        bencher.iter(|| {
            cpu_vector_add(black_box(&a), black_box(&b), black_box(&mut out));
        });
    });
    group.finish();
}

criterion_group!(benches, benchmark_gpu, benchmark_cpu);
criterion_main!(benches);
