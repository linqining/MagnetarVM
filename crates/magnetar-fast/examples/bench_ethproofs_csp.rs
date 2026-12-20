//! Ethproofs Client-Side Proving (CSP) Benchmark Harness for MagnetarVM.
//!
//! Runs the 7 compiled bare-metal RV64IMAC guest ELFs (`benchmarks/ethproofs_csp/guests`)
//! across every canonical `ethproofs.org/csp-benchmarks` target and input size:
//! - `sha256` (`128, 256, 512, 1024, 2048` bytes)
//! - `keccak` (`128, 256, 512, 1024, 2048` bytes)
//! - `blake3` (`128, 256, 512, 1024, 2048` bytes)
//! - `ecdsa_secp256k1` (`32` bytes; hint-accelerated GLV and `_det` deterministic)
//! - `ecdsa_p256` (`32` bytes; hint-accelerated 4-bit window and `_det` deterministic)
//! - `poseidon` (`2, 4, 8, 12, 16` BN254 Fr elements)
//! - `poseidon2` (`2, 4, 8, 12, 16` BN254 Fr elements)
//!
//! Emits JSON matching `privacy-ethereum/csp-benchmarks` `utils::bench::Metrics` schema.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use magnetar_fast::elf::load_elf64_riscv;
use magnetar_fast::magnetar::{
    prove_magnetar, prove_magnetar_zk, verify_magnetar, verify_magnetar_zk,
};
use magnetar_fast::mosaic::warm_up_ring_switch;
use magnetar_fast::precompile::keccak::keccak_f1600;
use magnetar_fast::precompile::PrecompileConfig;
use magnetar_fast::rng::ZkRng;
use magnetar_fast::rv64i::{
    cached_dual_cpu_r1cs, execute_to_halt_auto_pad, preprocess_rv64i_with_precompiles, HintTape,
};
use magnetar_guest::ec::{
    add_mod, from_be_bytes, inv_mod_prime, mul_mod, p256, reduce_mod, secp256k1, to_be_bytes, U256,
};
use magnetar_guest::poseidon::{poseidon2_hash_fr, poseidon_hash_fr};
use magnetar_guest::precompile::{blake3 as guest_blake3, sha256 as guest_sha256};

const RAM_ADDR_BITS: usize = 20; // 8 MiB sparse RAM window matching memory.x

struct Cli {
    target: String,
    size: Option<usize>,
    zk: bool,
    runs: usize,
    threads: Option<usize>,
    mem_only: bool,
    json_out: Option<PathBuf>,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut target = "all".to_string();
    let mut size = None;
    let mut zk = true;
    let mut runs = 3usize;
    let mut threads = None;
    let mut mem_only = false;
    let mut json_out = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                target = args[i].clone();
            }
            "--size" => {
                i += 1;
                size = Some(args[i].parse().expect("invalid --size"));
            }
            "--mode" => {
                i += 1;
                zk = match args[i].as_str() {
                    "zk" => true,
                    "none" => false,
                    other => panic!("invalid --mode {other}"),
                };
            }
            "--runs" => {
                i += 1;
                runs = args[i].parse().expect("invalid --runs");
            }
            "--threads" => {
                i += 1;
                threads = Some(args[i].parse().expect("invalid --threads"));
            }
            "--mem-only" => mem_only = true,
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(&args[i]));
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }
    Cli {
        target,
        size,
        zk,
        runs,
        threads,
        mem_only,
        json_out,
    }
}

fn guest_elf_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/ethproofs_csp/guests/target/riscv64imac-unknown-none-elf/release")
        .join(name)
}

fn push_bytes_hint(tape: &mut Vec<u64>, data: &[u8]) {
    tape.push(data.len() as u64);
    for chunk in data.chunks(8) {
        let mut buf = [0u8; 8];
        buf[..chunk.len()].copy_from_slice(chunk);
        tape.push(u64::from_le_bytes(buf));
    }
}

fn push_raw_32(tape: &mut Vec<u64>, b: &[u8; 32]) {
    for chunk in b.chunks_exact(8) {
        tape.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
}

fn push_u256_le(tape: &mut Vec<u64>, v: U256) {
    tape.extend_from_slice(&v);
}

fn deterministic_bytes(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5a) & 0xff) as u8)
        .collect()
}

fn host_keccak256(data: &[u8]) -> [u8; 32] {
    let mut state = [0u64; 25];
    let mut pos = 0usize;
    let rate = 136usize;
    while pos + rate <= data.len() {
        for i in 0..17 {
            let w = u64::from_le_bytes(data[pos + i * 8..pos + (i + 1) * 8].try_into().unwrap());
            state[i] ^= w;
        }
        keccak_f1600(&mut state);
        pos += rate;
    }
    let mut pad = [0u8; 136];
    let rem = data.len() - pos;
    pad[..rem].copy_from_slice(&data[pos..]);
    pad[rem] ^= 0x01;
    pad[rate - 1] ^= 0x80;
    for i in 0..17 {
        let w = u64::from_le_bytes(pad[i * 8..(i + 1) * 8].try_into().unwrap());
        state[i] ^= w;
    }
    keccak_f1600(&mut state);
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&state[i].to_le_bytes());
    }
    out
}

struct MetricRow {
    name: &'static str,
    feat: Option<String>,
    target: String,
    input_size: usize,
    prove_ns: u128,
    verify_ns: u128,
    executed_cycles: u64,
    padded_cycles: u64,
    precompile_calls: usize,
    proof_size: usize,
    preprocessing_size: usize,
    peak_memory: usize,
    zk: bool,
}

impl MetricRow {
    fn to_json(&self) -> String {
        let feat_json = match &self.feat {
            Some(f) => format!("\"{f}\""),
            None => "null".to_string(),
        };
        format!(
            concat!(
                "{{",
                "\"name\":\"{}\",",
                "\"feat\":{},",
                "\"target\":\"{}\",",
                "\"input_size\":{},",
                "\"proof_duration\":{},",
                "\"verify_duration\":{},",
                "\"cycles\":{},",
                "\"padded_cycles\":{},",
                "\"precompile_calls\":{},",
                "\"proof_size\":{},",
                "\"preprocessing_size\":{},",
                "\"num_constraints\":0,",
                "\"peak_memory\":{},",
                "\"acceleration\":\"precompile\",",
                "\"proving_system\":\"Magnetar\",",
                "\"field_curve\":\"F2^128\",",
                "\"iop\":\"Twist & Shout + Virtual Spartan\",",
                "\"pcs\":\"MosaicPCS + Ligerito\",",
                "\"arithm\":\"R1CS\",",
                "\"is_zkvm\":true,",
                "\"is_zk\":{},",
                "\"security_bits\":128,",
                "\"is_pq\":true,",
                "\"is_maintained\":true,",
                "\"is_audited\":\"not_audited\",",
                "\"isa\":\"RISC-V RV64IMAC\"",
                "}}"
            ),
            self.name,
            feat_json,
            self.target,
            self.input_size,
            self.prove_ns,
            self.verify_ns,
            self.executed_cycles,
            self.padded_cycles,
            self.precompile_calls,
            self.proof_size,
            self.preprocessing_size,
            self.peak_memory,
            self.zk,
        )
    }
}

fn median_u128(mut v: Vec<u128>) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn run_case(
    elf_name: &str,
    target_label: &str,
    feat: Option<&str>,
    input_size: usize,
    hint_words: Vec<u64>,
    expected_digest: [u8; 32],
    max_cycles: usize,
    cli: &Cli,
) -> MetricRow {
    let elf_bytes = fs::read(guest_elf_path(elf_name))
        .unwrap_or_else(|e| panic!("failed to read ELF {elf_name}: {e} (run build_guests.sh)"));
    let elf_size = elf_bytes.len();
    let loaded = load_elf64_riscv(&elf_bytes, RAM_ADDR_BITS).expect("load_elf64_riscv failed");
    let init_ram = loaded
        .to_sparse_initial_ram()
        .expect("to_sparse_initial_ram failed");
    let p_cfg = PrecompileConfig::auto(&loaded.program);
    let mut cfg = loaded.config.clone();
    cfg.max_cycles = max_cycles as u64;
    let rom = preprocess_rv64i_with_precompiles(&loaded.program, &cfg, RAM_ADDR_BITS, p_cfg)
        .expect("preprocess failed");
    let r1cs = cached_dual_cpu_r1cs(rom.rom_base, rom.ram_base);

    let run_exec = || {
        let mut tape = HintTape::new(hint_words.clone());
        let seg = execute_to_halt_auto_pad(&rom, &init_ram, &mut tape, max_cycles)
            .unwrap_or_else(|e| panic!("exec failed for {target_label}/{input_size}: {e}"));
        let got = seg.public_io_digest;
        assert_eq!(
            got, expected_digest,
            "public output digest mismatch for {target_label}/{input_size}"
        );
        seg.trace
    };

    if cli.mem_only {
        let trace = run_exec();
        let exec_cyc = trace.executed_cycles as u64;
        let pad_cyc = trace.num_cycles as u64;
        let calls = trace.sha256_events.len()
            + trace.keccak_events.len()
            + trace.blake3_events.len()
            + trace.uint256_events.len();
        let tp = Instant::now();
        let (proof_size, verify_ns) = if cli.zk {
            let mut rng = ZkRng::from_seed([0xA5u8; 32]);
            let (proof, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
            let prove_ns = tp.elapsed().as_nanos();
            let tv = Instant::now();
            verify_magnetar_zk(&rom, &init_ram, &proof, Some(&r1cs)).unwrap();
            let vns = tv.elapsed().as_nanos();
            eprintln!(
                "MEMONLY {target_label} feat={} size={input_size} prove={:.2}ms verify={:.2}ms proof={}B",
                feat.unwrap_or("-"),
                prove_ns as f64 / 1e6,
                vns as f64 / 1e6,
                proof.serialized_size()
            );
            (proof.serialized_size(), vns)
        } else {
            let (proof, _) = prove_magnetar(&rom, trace, Some(&r1cs)).unwrap();
            let prove_ns = tp.elapsed().as_nanos();
            let tv = Instant::now();
            verify_magnetar(&rom, &init_ram, &proof, Some(&r1cs)).unwrap();
            let vns = tv.elapsed().as_nanos();
            eprintln!(
                "MEMONLY {target_label} feat={} size={input_size} prove={:.2}ms verify={:.2}ms proof={}B",
                feat.unwrap_or("-"),
                prove_ns as f64 / 1e6,
                vns as f64 / 1e6,
                proof.serialized_size()
            );
            (proof.serialized_size(), vns)
        };
        let peak_memory = magnetar_fast::peak_rss_bytes() as usize;
        return MetricRow {
            name: "magnetar",
            feat: feat.map(String::from),
            target: target_label.to_string(),
            input_size,
            prove_ns: 0,
            verify_ns,
            executed_cycles: exec_cyc,
            padded_cycles: pad_cyc,
            precompile_calls: calls,
            proof_size,
            preprocessing_size: elf_size,
            peak_memory,
            zk: cli.zk,
        };
    }

    // 1 warmup run (not timed)
    let wtrace = run_exec();
    let exec_cyc = wtrace.executed_cycles as u64;
    let pad_cyc = wtrace.num_cycles as u64;
    let calls = wtrace.sha256_events.len()
        + wtrace.keccak_events.len()
        + wtrace.blake3_events.len()
        + wtrace.uint256_events.len();
    if cli.zk {
        let mut rng = ZkRng::from_seed([0x11u8; 32]);
        let (p, _) = prove_magnetar_zk(&rom, wtrace, Some(&r1cs), &mut rng).unwrap();
        verify_magnetar_zk(&rom, &init_ram, &p, Some(&r1cs)).unwrap();
    } else {
        let (p, _) = prove_magnetar(&rom, wtrace, Some(&r1cs)).unwrap();
        verify_magnetar(&rom, &init_ram, &p, Some(&r1cs)).unwrap();
    }

    let mut prove_samples = Vec::with_capacity(cli.runs);
    let mut verify_samples = Vec::with_capacity(cli.runs);
    let mut proof_size = 0usize;
    for r_idx in 0..cli.runs {
        let trace = run_exec();
        let tp = Instant::now();
        if cli.zk {
            let mut rng = ZkRng::from_seed([r_idx as u8 + 0x20; 32]);
            let (p, _) = prove_magnetar_zk(&rom, trace, Some(&r1cs), &mut rng).unwrap();
            prove_samples.push(tp.elapsed().as_nanos());
            proof_size = p.serialized_size();
            let tv = Instant::now();
            verify_magnetar_zk(&rom, &init_ram, &p, Some(&r1cs)).unwrap();
            verify_samples.push(tv.elapsed().as_nanos());
        } else {
            let (p, _) = prove_magnetar(&rom, trace, Some(&r1cs)).unwrap();
            prove_samples.push(tp.elapsed().as_nanos());
            proof_size = p.serialized_size();
            let tv = Instant::now();
            verify_magnetar(&rom, &init_ram, &p, Some(&r1cs)).unwrap();
            verify_samples.push(tv.elapsed().as_nanos());
        }
    }

    let prove_ns = median_u128(prove_samples);
    let verify_ns = median_u128(verify_samples);
    let peak_memory = magnetar_fast::peak_rss_bytes() as usize;
    println!(
        "{:<10} feat={:<14} in={:>4} | {:>4} [{:>2}] | prove {:>8.2} ms | verify {:>6.2} ms | proof {:>7.1} KiB | cyc {:>7} (pad 2^{:<2}) | calls {:>5} | elf {:>5.1} KiB",
        target_label,
        feat.unwrap_or("-"),
        input_size,
        if cli.zk { "ZK" } else { "NONE" },
        rayon::current_num_threads(),
        prove_ns as f64 / 1e6,
        verify_ns as f64 / 1e6,
        proof_size as f64 / 1024.0,
        exec_cyc,
        pad_cyc.trailing_zeros(),
        calls,
        elf_size as f64 / 1024.0,
    );

    MetricRow {
        name: "magnetar",
        feat: feat.map(String::from),
        target: target_label.to_string(),
        input_size,
        prove_ns,
        verify_ns,
        executed_cycles: exec_cyc,
        padded_cycles: pad_cyc,
        precompile_calls: calls,
        proof_size,
        preprocessing_size: elf_size,
        peak_memory,
        zk: cli.zk,
    }
}

fn make_ecdsa_secp256k1_case(use_hints: bool) -> (Vec<u64>, [u8; 32]) {
    let g = secp256k1::generator();
    let sk: U256 = [0x1234_5678_9abc_def1, 0x42, 0, 0];
    let pk = secp256k1::scalar_mul(&g, sk);
    let k: U256 = [0xfedc_ba98_7654_3211, 0x99, 0, 0];
    let msg_hash = guest_sha256(b"ethproofs-csp-ecdsa-secp256k1");
    let z = reduce_mod(from_be_bytes(&msg_hash), secp256k1::N);
    let r_pt = secp256k1::scalar_mul(&g, k);
    let r = reduce_mod(r_pt.x, secp256k1::N);
    let k_inv = inv_mod_prime(k, secp256k1::N).unwrap();
    let s = mul_mod(
        k_inv,
        add_mod(z, mul_mod(r, sk, secp256k1::N), secp256k1::N),
        secp256k1::N,
    );
    let pk_x = to_be_bytes(pk.x);
    let pk_y = to_be_bytes(pk.y);
    let r_b = to_be_bytes(r);
    let s_b = to_be_bytes(s);

    let mut tape = Vec::new();
    tape.push(if use_hints { 1 } else { 0 });
    push_raw_32(&mut tape, &msg_hash);
    push_raw_32(&mut tape, &pk_x);
    push_raw_32(&mut tape, &pk_y);
    push_raw_32(&mut tape, &r_b);
    push_raw_32(&mut tape, &s_b);
    if use_hints {
        let slopes = secp256k1::generate_ecdsa_slope_hints(&msg_hash, &r_b, &s_b, &pk);
        for sl in slopes {
            push_u256_le(&mut tape, sl);
        }
    }
    let mut pub_buf = [0u8; 96];
    pub_buf[0..32].copy_from_slice(&msg_hash);
    pub_buf[32..64].copy_from_slice(&pk_x);
    pub_buf[64..96].copy_from_slice(&pk_y);
    (tape, guest_sha256(&pub_buf))
}

fn make_ecdsa_p256_case(use_hints: bool) -> (Vec<u64>, [u8; 32]) {
    let g = p256::generator();
    let sk: U256 = [0x0102_0304_0506_0709, 0x77, 0, 0];
    let pk = p256::scalar_mul(&g, sk);
    let k: U256 = [0x9988_7766_5544_3321, 0x55, 0, 0];
    let msg_hash = guest_sha256(b"ethproofs-csp-ecdsa-secp256r1");
    let z = reduce_mod(from_be_bytes(&msg_hash), p256::N);
    let r_pt = p256::scalar_mul(&g, k);
    let r = reduce_mod(r_pt.x, p256::N);
    let k_inv = inv_mod_prime(k, p256::N).unwrap();
    let s = mul_mod(
        k_inv,
        add_mod(z, mul_mod(r, sk, p256::N), p256::N),
        p256::N,
    );
    let pk_x = to_be_bytes(pk.x);
    let pk_y = to_be_bytes(pk.y);
    let r_b = to_be_bytes(r);
    let s_b = to_be_bytes(s);

    let mut tape = Vec::new();
    tape.push(if use_hints { 1 } else { 0 });
    push_raw_32(&mut tape, &msg_hash);
    push_raw_32(&mut tape, &pk_x);
    push_raw_32(&mut tape, &pk_y);
    push_raw_32(&mut tape, &r_b);
    push_raw_32(&mut tape, &s_b);
    if use_hints {
        let slopes = p256::generate_ecdsa_slope_hints(&msg_hash, &r_b, &s_b, &pk);
        for sl in slopes {
            push_u256_le(&mut tape, sl);
        }
    }
    let mut pub_buf = [0u8; 96];
    pub_buf[0..32].copy_from_slice(&msg_hash);
    pub_buf[32..64].copy_from_slice(&pk_x);
    pub_buf[64..96].copy_from_slice(&pk_y);
    (tape, guest_sha256(&pub_buf))
}

fn main() {
    let cli = parse_cli();
    if let Some(t) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }
    warm_up_ring_switch();

    let byte_sizes: Vec<usize> = match cli.size {
        Some(s) => vec![s],
        None => vec![128, 256, 512, 1024, 2048],
    };
    let field_sizes: Vec<usize> = match cli.size {
        Some(s) => vec![s],
        None => vec![2, 4, 8, 12, 16],
    };

    let want = |name: &str| cli.target == "all" || cli.target == name;
    let mut rows = Vec::new();

    if want("sha256") {
        for &sz in &byte_sizes {
            let msg = deterministic_bytes(sz);
            let mut tape = Vec::new();
            push_bytes_hint(&mut tape, &msg);
            let expected = guest_sha256(&msg);
            rows.push(run_case("sha256", "sha256", None, sz, tape, expected, 1 << 20, &cli));
        }
    }
    if want("keccak") {
        for &sz in &byte_sizes {
            let msg = deterministic_bytes(sz);
            let mut tape = Vec::new();
            push_bytes_hint(&mut tape, &msg);
            let expected = host_keccak256(&msg);
            rows.push(run_case("keccak", "keccak", None, sz, tape, expected, 1 << 20, &cli));
        }
    }
    if want("blake3") {
        for &sz in &byte_sizes {
            let msg = deterministic_bytes(sz);
            let mut tape = Vec::new();
            push_bytes_hint(&mut tape, &msg);
            let expected = guest_blake3(&msg);
            rows.push(run_case("blake3", "blake3", None, sz, tape, expected, 1 << 20, &cli));
        }
    }
    if want("ecdsa_secp256k1") {
        let (tape, expected) = make_ecdsa_secp256k1_case(true);
        rows.push(run_case(
            "ecdsa_secp256k1",
            "ecdsa",
            Some("secp256k1"),
            32,
            tape,
            expected,
            1 << 21,
            &cli,
        ));
    }
    if want("ecdsa_p256") {
        let (tape, expected) = make_ecdsa_p256_case(true);
        rows.push(run_case(
            "ecdsa_p256",
            "ecdsa",
            Some("secp256r1"),
            32,
            tape,
            expected,
            1 << 21,
            &cli,
        ));
    }
    if cli.target == "ecdsa_secp256k1_det" {
        let (tape, expected) = make_ecdsa_secp256k1_case(false);
        rows.push(run_case(
            "ecdsa_secp256k1",
            "ecdsa",
            Some("secp256k1-det"),
            32,
            tape,
            expected,
            1 << 21,
            &cli,
        ));
    }
    if cli.target == "ecdsa_p256_det" {
        let (tape, expected) = make_ecdsa_p256_case(false);
        rows.push(run_case(
            "ecdsa_p256",
            "ecdsa",
            Some("secp256r1-det"),
            32,
            tape,
            expected,
            1 << 21,
            &cli,
        ));
    }
    if want("poseidon") {
        for &sz in &field_sizes {
            let inputs: Vec<U256> = (0..sz)
                .map(|i| [(i as u64 + 1) * 0x1234_5678, i as u64 + 7, 0, 0])
                .collect();
            let mut tape = vec![sz as u64];
            for &x in &inputs {
                push_u256_le(&mut tape, x);
            }
            let expected = to_be_bytes(poseidon_hash_fr(&inputs));
            rows.push(run_case("poseidon", "poseidon", None, sz, tape, expected, 1 << 21, &cli));
        }
    }
    if want("poseidon2") {
        for &sz in &field_sizes {
            let inputs: Vec<U256> = (0..sz)
                .map(|i| [(i as u64 + 1) * 0x1234_5678, i as u64 + 7, 0, 0])
                .collect();
            let mut tape = vec![sz as u64];
            for &x in &inputs {
                push_u256_le(&mut tape, x);
            }
            let expected = to_be_bytes(poseidon2_hash_fr(&inputs));
            rows.push(run_case("poseidon2", "poseidon2", None, sz, tape, expected, 1 << 21, &cli));
        }
    }

    if let Some(ref out_path) = cli.json_out {
        if let Some(parent) = out_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let body = rows
            .iter()
            .map(MetricRow::to_json)
            .collect::<Vec<_>>()
            .join(",\n  ");
        fs::write(out_path, format!("[\n  {body}\n]\n")).expect("write json_out failed");
    }
}
