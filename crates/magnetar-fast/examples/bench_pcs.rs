use magnetar_fast::field::{mle_eval, Gf128};
use magnetar_fast::ligerito::{commit, open_multilinear, verify_multilinear};
use magnetar_fast::mosaic::{
    commit_mosaic, eval_bit_component, open_mosaic, verify_mosaic, BitClaim, MosaicLayout,
};
use magnetar_fast::peak_rss_bytes;
use magnetar_fast::transcript::Transcript;
use std::time::Instant;

fn main() {
    // 1. Microbenchmark Gf128 multiply
    let mut acc = Gf128(0x0123_4567_89ab_cdef_fedc_ba98_7654_3211);
    let step = Gf128(0xdead_beef_cafe_babe_1357_9bdf_2468_ace1);
    let n_mul = 10_000_000usize;
    let t0 = Instant::now();
    for _ in 0..n_mul {
        acc *= step;
    }
    let mul_ns = t0.elapsed().as_nanos() as f64 / n_mul as f64;
    println!("Gf128 scalar mul (dependent chain): {mul_ns:.2} ns (sink={acc})");

    // Warm up rayon thread pool
    let warm: Vec<Gf128> = vec![Gf128::ONE; 1 << 14];
    let _ = commit(&warm).unwrap();

    // 2. Benchmark Multilinear Ligerito (120-bit UDR) at 2^19 (8 MiB = 2^16 cycles), 2^21 (32 MiB = 2^18), 2^23 (128 MiB = 2^20)
    for log_size in [19usize, 21, 23] {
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
        let mut pt = Transcript::new(b"bench-ligerito");
        let proof = open_multilinear(state, &poly, &point, value, &mut pt).unwrap();
        let open_ms = to.elapsed().as_secs_f64() * 1000.0;

        let proof_bytes = bincode::serialize(&proof).unwrap().len();

        let tv = Instant::now();
        let mut vt = Transcript::new(b"bench-ligerito");
        verify_multilinear(&cm, &point, value, &proof, &mut vt).unwrap();
        let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;

        let rss_mib = peak_rss_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "Ligerito 2^{log_size} ({} MiB msg): commit={commit_ms:.1} ms, open={open_ms:.1} ms, verify={verify_ms:.2} ms, proof={:.1} KiB, peak_rss={rss_mib:.1} MiB",
            (len * 16) / (1024 * 1024),
            proof_bytes as f64 / 1024.0
        );
    }

    // 3. Benchmark MosaicPCS + Ring Switching at 2^16 cycles (1024 bits/cycle = 2^26 bits = 8 MiB, 25 claims!)
    for log_cycles in [16usize] {
        // Exact Magnetar component sizes: 8 direct 64b segments (log_cycles+6 each),
        // 6 reg addr comps (log_cycles+3), 1 reg inc (log_cycles+6),
        // 4 ram addr comps (log_cycles+4), 1 ram inc (log_cycles+6),
        // 4 rom addr comps (log_cycles+4) => 24 components, total <= 1024 bits/cycle!
        let mut comp_bits = Vec::new();
        for _ in 0..8 {
            comp_bits.push(log_cycles + 6);
        }
        for _ in 0..6 {
            comp_bits.push(log_cycles + 3);
        }
        comp_bits.push(log_cycles + 6);
        for _ in 0..4 {
            comp_bits.push(log_cycles + 4);
        }
        comp_bits.push(log_cycles + 6);
        for _ in 0..4 {
            comp_bits.push(log_cycles + 4);
        }
        let layout = MosaicLayout::from_log_bits(&comp_bits).unwrap();
        let packed: Vec<Gf128> = (0..layout.packed_len())
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x55aa_aa55))
            .collect();
        let claims: Vec<BitClaim> = layout
            .components
            .iter()
            .map(|spec| {
                let pt: Vec<Gf128> = (0..spec.log_bits)
                    .map(|j| Gf128(((spec.id as u128 + 1) << 32) ^ (j as u128 * 97 + 11)))
                    .collect();
                let words = &packed[spec.word_offset..spec.word_offset + spec.word_len()];
                let val = eval_bit_component(words, &pt);
                BitClaim {
                    comp_id: spec.id,
                    point: pt,
                    value: val,
                }
            })
            .collect();

        let tc = Instant::now();
        let committed = commit_mosaic(layout.clone(), packed).unwrap();
        let cm = committed.commitment();
        let commit_ms = tc.elapsed().as_secs_f64() * 1000.0;

        let to = Instant::now();
        let mut pt = Transcript::new(b"bench-mosaic");
        let proof = open_mosaic(committed, &claims, &mut pt).unwrap();
        let open_ms = to.elapsed().as_secs_f64() * 1000.0;

        let proof_bytes = bincode::serialize(&proof).unwrap().len();
        // Warm up inv_moore OnceLock
        let mut vt0 = Transcript::new(b"bench-mosaic");
        verify_mosaic(&layout, &cm, &claims, &proof, &mut vt0).unwrap();
        let tv = Instant::now();
        let mut vt = Transcript::new(b"bench-mosaic");
        verify_mosaic(&layout, &cm, &claims, &proof, &mut vt).unwrap();
        let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;

        println!(
            "MosaicPCS 2^{log_cycles} cycles (24 comps, 2^{} bits = {} MiB): commit={commit_ms:.1} ms, open={open_ms:.1} ms, verify={verify_ms:.2} ms, proof={:.1} KiB",
            layout.total_log_bits,
            (layout.packed_len() * 16) / (1024 * 1024),
            proof_bytes as f64 / 1024.0
        );
    }
}
