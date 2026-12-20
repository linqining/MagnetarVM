use magnetar_fast::field::{mle_eval, Gf128};
use magnetar_fast::gpu::{
    device_name, gf128_mul_batch_cuda, prove_eq_r1cs_gruen_cuda, prove_product2_rounds_cuda,
};
use magnetar_fast::ligerito::{commit, open_multilinear, verify_multilinear};
use magnetar_fast::sumcheck::{prove_eq_r1cs_gruen, prove_product2, verify_sumcheck, SumcheckProof};
use magnetar_fast::transcript::Transcript;
use std::time::Instant;

fn main() {
    println!("=== MagnetarVM CUDA GPU Benchmark (Phase B: Resident Prover) ===");
    match device_name() {
        Some(name) => println!("GPU Device: {name}"),
        None => {
            println!("GPU Device: NONE (CPU mode)");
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
    if let Some(gpu_mul) = {
        let tg = Instant::now();
        let res = gf128_mul_batch_cuda(&a, &b);
        let ms = tg.elapsed().as_secs_f64() * 1000.0;
        res.map(|v| (v, ms))
    } {
        let tc = Instant::now();
        let cpu_mul: Vec<Gf128> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
        let cpu_mul_ms = tc.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(gpu_mul.0, cpu_mul, "GF(2^128) mul mismatch!");
        println!(
            "GF(2^128) mul 2^22: CPU={cpu_mul_ms:.1} ms | GPU={:.1} ms (speedup={:.2}x) [EXACT MATCH]",
            gpu_mul.1,
            cpu_mul_ms / gpu_mul.1
        );
    }

    // 2. Verify & benchmark GPU-resident multi-round Product2 Sumcheck
    for log_n in [18usize, 20, 22] {
        let len = 1usize << log_n;
        let f: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x1111))
            .collect();
        let g: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x2222))
            .collect();
        let initial_claim = f
            .iter()
            .zip(g.iter())
            .fold(Gf128::ZERO, |acc, (&x, &y)| acc + x * y);

        let mut gt = Transcript::new(b"sc-prod2-bench");
        if let Some((rounds, challenges, f_out, g_out)) = {
            let tg = Instant::now();
            let res = prove_product2_rounds_cuda(&f, &g, log_n, &mut gt);
            let ms = tg.elapsed().as_secs_f64() * 1000.0;
            res.map(|v| {
                println!("Sumcheck prod2 (all {log_n} rounds) 2^{log_n}: GPU={ms:.1} ms");
                v
            })
        } {
            let mut vt = Transcript::new(b"sc-prod2-bench");
            let proof = SumcheckProof { rounds };
            let (v_ch, v_claim) =
                verify_sumcheck(&proof, initial_claim, log_n, 2, &mut vt).expect("verify failed");
            assert_eq!(v_ch, challenges, "prod2 challenges mismatch!");
            assert_eq!(gt.challenge_gf128(), vt.challenge_gf128(), "prod2 post-call transcript mismatch!");
            assert_eq!(f_out.len(), 1);
            assert_eq!(g_out.len(), 1);
            assert_eq!(v_claim, f_out[0] * g_out[0], "prod2 final claim mismatch!");
            println!(
                "  [VERIFIED: claim={:016x}..]",
                (v_claim.0 as u64)
            );
        } else {
            let mut ct = Transcript::new(b"sc-prod2-bench");
            let tc = Instant::now();
            let (proof, _, f0, g0) = prove_product2(f, g, log_n, &mut ct);
            let ms = tc.elapsed().as_secs_f64() * 1000.0;
            println!(
                "Sumcheck prod2 (all {log_n} rounds) 2^{log_n}: CPU={ms:.1} ms [claim={:016x}..]",
                ((f0 * g0).0 as u64)
            );
            let _ = proof;
        }
    }

    // 3. Verify & benchmark GPU-resident multi-round Gruen eq-R1CS Sumcheck
    for log_n in [18usize, 20, 22] {
        let len = 1usize << log_n;
        let av: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x3333))
            .collect();
        let bv: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x4444))
            .collect();
        let cv: Vec<Gf128> = av.iter().zip(bv.iter()).map(|(&x, &y)| x * y).collect();
        let tau: Vec<Gf128> = (0..log_n)
            .map(|i| Gf128(0x5550 + (i as u128) * 0x10103))
            .collect();
        let claim = Gf128::ZERO;

        let mut gt = Transcript::new(b"sc-gruen-bench");
        if let Some((proof, ch, a0, b0, c0)) = {
            let tg = Instant::now();
            let res = prove_eq_r1cs_gruen_cuda(&av, &bv, &cv, &tau, claim, &mut gt);
            let ms = tg.elapsed().as_secs_f64() * 1000.0;
            res.map(|v| {
                println!("Gruen eq-R1CS (all {log_n} rounds) 2^{log_n}: GPU={ms:.1} ms");
                v
            })
        } {
            let mut vt = Transcript::new(b"sc-gruen-bench");
            let (v_ch, v_claim) =
                verify_sumcheck(&proof, claim, log_n, 3, &mut vt).expect("gruen verify failed");
            assert_eq!(v_ch, ch, "gruen challenges mismatch!");
            assert_eq!(gt.challenge_gf128(), vt.challenge_gf128(), "gruen post-call transcript mismatch!");
            let eq_r = magnetar_fast::field::eq_eval(&tau, &ch);
            assert_eq!(v_claim, eq_r * (a0 * b0 + c0), "gruen final claim mismatch!");
            println!("  [VERIFIED: eq*(a*b+c)={:016x}..]", (v_claim.0 as u64));
        } else {
            let mut ct = Transcript::new(b"sc-gruen-bench");
            let tc = Instant::now();
            let (_, ch, a0, b0, c0) = prove_eq_r1cs_gruen(av, bv, cv, &tau, claim, &mut ct);
            let ms = tc.elapsed().as_secs_f64() * 1000.0;
            let eq_r = magnetar_fast::field::eq_eval(&tau, &ch);
            println!(
                "Gruen eq-R1CS (all {log_n} rounds) 2^{log_n}: CPU={ms:.1} ms [eq*(a*b+c)={:016x}..]",
                ((eq_r * (a0 * b0 + c0)).0 as u64)
            );
        }
    }

    // 4. Ligerito commit + open + verify (2^18, 2^20, 2^22)
    for log_size in [18usize, 20, 22] {
        let len = 1usize << log_size;
        let poly: Vec<Gf128> = (0..len)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x12345))
            .collect();
        let point: Vec<Gf128> = (0..log_size)
            .map(|i| Gf128(0xabc0 + (i as u128) * 0x10101))
            .collect();
        let value = mle_eval(&poly, &point);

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
