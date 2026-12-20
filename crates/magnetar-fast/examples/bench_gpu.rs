use magnetar_fast::field::{mle_eval, Gf128};
use magnetar_fast::gpu::{
    device_name, gf128_mul_batch_cuda, sumcheck_product2_sum_cuda,
};
use magnetar_fast::ligerito::{commit, open_multilinear, verify_multilinear};
use magnetar_fast::transcript::Transcript;
use std::time::Instant;

fn main() {
    println!("=== MagnetarVM CUDA GPU Benchmark ===");
    match device_name() {
        Some(name) => println!("GPU Device: {name}"),
        None => {
            println!("GPU Device: NONE (falling back to CPU — build with `--features cuda` and unset MAGNETAR_NO_GPU)");
        }
    }

    // 1. Verify & benchmark GF(2^128) batch multiply (4M elements)
    let n_mul = 1usize << 22;
    let a: Vec<Gf128> = (0..n_mul)
        .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0xdead_beef_cafe_babe))
        .collect();
    let b: Vec<Gf128> = (0..n_mul)
        .map(|i| Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x0123_4567_89ab_cdef))
        .collect();
    let tc = Instant::now();
    let cpu_mul: Vec<Gf128> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
    let cpu_mul_ms = tc.elapsed().as_secs_f64() * 1000.0;
    if let Some(gpu_mul) = {
        let tg = Instant::now();
        let res = gf128_mul_batch_cuda(&a, &b);
        let ms = tg.elapsed().as_secs_f64() * 1000.0;
        res.map(|v| (v, ms))
    } {
        assert_eq!(gpu_mul.0, cpu_mul, "GF(2^128) mul mismatch!");
        println!(
            "GF(2^128) mul 2^22: CPU={cpu_mul_ms:.1} ms | GPU={:.1} ms (speedup={:.2}x) [EXACT MATCH]",
            gpu_mul.1,
            cpu_mul_ms / gpu_mul.1
        );
    }

    // 2. Verify & benchmark Sumcheck product2 reduction
    for log_n in [18usize, 20, 22] {
        let len = 1usize << log_n;
        let f: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x1111))
            .collect();
        let g: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x2222))
            .collect();
        let tc = Instant::now();
        let cpu_res = Gf128::product2_sum(&f, &g);
        let cpu_ms = tc.elapsed().as_secs_f64() * 1000.0;
        if let Some((gpu_res, gpu_ms)) = {
            let tg = Instant::now();
            let res = sumcheck_product2_sum_cuda(&f, &g);
            let ms = tg.elapsed().as_secs_f64() * 1000.0;
            res.map(|v| (v, ms))
        } {
            assert_eq!(gpu_res, cpu_res, "sumcheck product2 mismatch at 2^{log_n}!");
            println!(
                "Sumcheck prod2 2^{log_n}: CPU={cpu_ms:.1} ms | GPU={gpu_ms:.1} ms (speedup={:.2}x) [EXACT MATCH]",
                cpu_ms / gpu_ms
            );
        } else {
            println!("Sumcheck prod2 2^{log_n}: CPU={cpu_ms:.1} ms | GPU=disabled");
        }
    }

    // 3. Ligerito commit + open + verify (2^18, 2^20, 2^22)
    for log_size in [18usize, 20, 22] {
        let len = 1usize << log_size;
        let poly: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x12345))
            .collect();
        let point: Vec<Gf128> = (0..log_size)
            .map(|i| Gf128(0xabc0 + (i as u128) * 0x10101))
            .collect();
        let value = mle_eval(&poly, &point);

        // Warmup once on first size
        let tc = Instant::now();
        let state = commit(&poly).unwrap();
        let commit_ms = tc.elapsed().as_secs_f64() * 1000.0;
        let cm = state.commitment();

        let to = Instant::now();
        let mut pt = Transcript::new(b"bench-gpu");
        let proof = open_multilinear(state, &poly, &point, value, &mut pt).unwrap();
        let open_ms = to.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        let mut vt = Transcript::new(b"bench-gpu");
        verify_multilinear(&cm, &point, value, &proof, &mut vt).unwrap();
        let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;

        println!(
            "Ligerito 2^{log_size} ({} MiB): commit={commit_ms:.1} ms, open={open_ms:.1} ms, verify={verify_ms:.2} ms, root={:02x}{:02x}{:02x}{:02x}..",
            (len * 16) / (1024 * 1024),
            cm.root[0], cm.root[1], cm.root[2], cm.root[3]
        );
    }
}
