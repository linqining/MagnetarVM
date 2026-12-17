#![feature(portable_simd, iter_array_chunks)]
#![allow(dead_code)]

use std::time::Instant;

use num_traits::Zero;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use stwo::core::air::Component;
use stwo::core::channel::{Blake2sChannel, Blake2sM31Channel};
use stwo::core::circle::CirclePoint;
use stwo::core::fields::m31::BaseField;
use stwo::core::fields::qm31::SecureField;
use stwo::core::fri::FriConfig;
use stwo::core::pcs::{CommitmentSchemeVerifier, PcsConfig, TreeVec};
use stwo::core::poly::circle::CanonicCoset;
use stwo::core::proof::StarkProof;
use stwo::core::vcs_lifted::blake2_merkle::{Blake2sM31MerkleChannel, Blake2sMerkleChannel};
use stwo::core::verifier::verify;
use stwo::prover::backend::simd::SimdBackend;
use stwo::prover::poly::circle::{CircleEvaluation, PolyOps};
use stwo::prover::poly::BitReversedOrder;
use stwo::prover::{prove, CommitmentSchemeProver};
use stwo_constraint_framework::TraceLocationAllocator;
use stwo_examples::wide_fibonacci::{
    generate_trace as fib_generate_trace, FibInput, WideFibonacciComponent, WideFibonacciEval,
};

mod blake;

const CSV_HEADER: &str = "system,tier,workload,scale,units,hash,security_bits,zk_mode,threads,commit_ms,prove_ms,verify_ms,proof_bytes,peak_rss_mib,throughput_unit,throughput_val";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    Pcs,
    Blake,
    Fib,
    All,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CfgSel {
    Default96,
    Aligned120,
    Both,
}

struct Cli {
    suite: Suite,
    workload: Option<String>,
    scale: Option<usize>,
    cfg_sel: CfgSel,
    threads: Option<usize>,
    print_header: bool,
}

fn parse_cli() -> Cli {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut suite = Suite::All;
    let mut workload = None;
    let mut scale = None;
    let mut cfg_sel = CfgSel::Both;
    let mut threads = None;
    let mut print_header = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => {
                i += 1;
                suite = match args.get(i).map(|s| s.as_str()) {
                    Some("pcs") => Suite::Pcs,
                    Some("blake") => Suite::Blake,
                    Some("fib") => Suite::Fib,
                    Some("all") => Suite::All,
                    other => panic!("invalid --suite: {other:?}"),
                };
            }
            "--workload" => {
                i += 1;
                workload = Some(args[i].clone());
            }
            "--scale" => {
                i += 1;
                scale = Some(args[i].parse().expect("invalid --scale integer"));
            }
            "--config" => {
                i += 1;
                cfg_sel = match args.get(i).map(|s| s.as_str()) {
                    Some("default_96b") => CfgSel::Default96,
                    Some("aligned_120b") => CfgSel::Aligned120,
                    Some("both") => CfgSel::Both,
                    other => panic!("invalid --config: {other:?}"),
                };
            }
            "--threads" => {
                i += 1;
                threads = Some(args[i].parse().expect("invalid --threads integer"));
            }
            "--no-header" => {
                print_header = false;
            }
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    Cli {
        suite,
        workload,
        scale,
        cfg_sel,
        threads,
        print_header,
    }
}

fn want_workload(cli: &Cli, name: &str) -> bool {
    match &cli.workload {
        None => true,
        Some(w) => w == name,
    }
}

fn selected_configs(sel: CfgSel) -> Vec<(&'static str, PcsConfig)> {
    let default_96b = PcsConfig {
        pow_bits: 26,
        fri_config: FriConfig::new(0, 1, 70, 1),
        lifting_log_size: None,
    };
    let aligned_120b = PcsConfig {
        pow_bits: 20,
        fri_config: FriConfig::new(0, 2, 50, 1),
        lifting_log_size: None,
    };
    match sel {
        CfgSel::Default96 => vec![("default_96b", default_96b)],
        CfgSel::Aligned120 => vec![("aligned_120b", aligned_120b)],
        CfgSel::Both => vec![("default_96b", default_96b), ("aligned_120b", aligned_120b)],
    }
}

#[allow(clippy::too_many_arguments)]
fn print_row(
    tier: &str,
    workload: &str,
    scale: usize,
    units: &str,
    security_bits: u32,
    threads: usize,
    commit_ms: f64,
    prove_ms: f64,
    verify_ms: f64,
    proof_bytes: usize,
    throughput_unit: &str,
    throughput_val: f64,
) {
    // `peak_rss_mib` is reported as 0.00 here and populated from `/usr/bin/time -l`
    // in `run_stage_a.sh` per isolated subprocess.
    println!(
        "stwo,{tier},{workload},{scale},{units},blake2s,{security_bits},none,{threads},{commit_ms:.3},{prove_ms:.3},{verify_ms:.3},{proof_bytes},0.00,{throughput_unit},{throughput_val:.4}"
    );
}

fn run_circle_pcs_mib(mib: usize, config: PcsConfig, threads: usize) {
    assert!(mib.is_power_of_two());
    // 16 M31 columns (4 bytes per element in RAM => 64 bytes/row).
    // 1 MiB = 2^20 B = 16,384 rows -> log_size = 14.
    const N_COLS: usize = 16;
    let log_size = 14 + mib.trailing_zeros();
    let domain = CanonicCoset::new(log_size);
    let big_domain = CanonicCoset::new(log_size + config.fri_config.log_blowup_factor);
    let twiddles = SimdBackend::precompute_twiddles(big_domain.half_coset());

    let mut rng = SmallRng::seed_from_u64(0x9A);
    let evals: Vec<CircleEvaluation<SimdBackend, BaseField, BitReversedOrder>> = (0..N_COLS)
        .map(|_| {
            CircleEvaluation::new(
                domain.circle_domain(),
                (0..1usize << log_size).map(|_| rng.gen()).collect(),
            )
        })
        .collect();

    let channel = &mut Blake2sChannel::default();
    let mut pcs = CommitmentSchemeProver::<SimdBackend, Blake2sMerkleChannel>::new(config, &twiddles);

    // Preprocessed tree 0 (empty) so verifier lifting tree structure matches `CommitmentSchemeVerifier`.
    let mut tb0 = pcs.tree_builder();
    tb0.extend_evals(vec![]);
    tb0.commit(channel);

    let t_commit = Instant::now();
    let mut tb1 = pcs.tree_builder();
    tb1.extend_evals(evals);
    tb1.commit(channel);
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;

    let roots = pcs.roots();
    let oods_point = CirclePoint::<SecureField>::get_random_point(channel);
    let sample_points = TreeVec::new(vec![vec![], vec![vec![oods_point]; N_COLS]]);

    let t_open = Instant::now();
    let ext_proof = pcs.prove_values(sample_points.clone(), channel);
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;
    let prove_ms = commit_ms + open_ms;

    let stark_proof = StarkProof(ext_proof.proof);
    let proof_bytes = stark_proof.size_estimate();

    let mut v_best_ms = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        let v_channel = &mut Blake2sChannel::default();
        let mut verifier = CommitmentSchemeVerifier::<Blake2sMerkleChannel>::new(config);
        verifier.commit(roots[0], &[], v_channel);
        verifier.commit(roots[1], &[log_size; N_COLS], v_channel);
        let v_point = CirclePoint::<SecureField>::get_random_point(v_channel);
        let v_samples = TreeVec::new(vec![vec![], vec![vec![v_point]; N_COLS]]);
        verifier
            .verify_values(v_samples, stark_proof.0.clone(), v_channel)
            .expect("Stwo circle_pcs verification failed");
        v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
    }

    let throughput = (mib as f64) / (prove_ms / 1000.0);
    print_row(
        "tier1_pcs",
        "circle_pcs",
        mib,
        "MiB",
        config.security_bits(),
        threads,
        commit_ms,
        prove_ms,
        v_best_ms,
        proof_bytes,
        "MiB/s",
        throughput,
    );
}

fn run_blake2s(instances: usize, config: PcsConfig, threads: usize) {
    assert!(instances.is_power_of_two());
    let log_n_instances = instances.trailing_zeros();

    let tp = Instant::now();
    let proof = blake::air::prove_blake::<Blake2sMerkleChannel>(log_n_instances, config);
    let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
    let proof_bytes = proof.stark_proof.size_estimate();

    let mut v_best_ms = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        blake::air::verify_blake::<Blake2sMerkleChannel>(proof.clone())
            .expect("Stwo blake2s verification failed");
        v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
    }
    let throughput = (instances as f64) / (prove_ms / 1000.0);
    print_row(
        "tier2_hash",
        "blake2s",
        instances,
        "instances",
        config.security_bits(),
        threads,
        0.0,
        prove_ms,
        v_best_ms,
        proof_bytes,
        "inst/s",
        throughput,
    );
}

fn run_wide_fibonacci(total_steps: usize, config: PcsConfig, threads: usize) {
    const FIB_SEQUENCE_LENGTH: usize = 128;
    assert!(total_steps.is_power_of_two() && total_steps >= FIB_SEQUENCE_LENGTH);
    let n_rows = total_steps / FIB_SEQUENCE_LENGTH;
    let log_n_rows = n_rows.trailing_zeros();

    let inputs: Vec<FibInput> = (0..n_rows)
        .map(|i| FibInput {
            a: BaseField::from_u32_unchecked(1),
            b: BaseField::from_u32_unchecked((i as u32) + 2),
        })
        .collect();

    let twiddles = SimdBackend::precompute_twiddles(
        CanonicCoset::new(log_n_rows + 1 + config.fri_config.log_blowup_factor)
            .circle_domain()
            .half_coset,
    );

    let prover_channel = &mut Blake2sM31Channel::default();
    let mut commitment_scheme =
        CommitmentSchemeProver::<SimdBackend, Blake2sM31MerkleChannel>::new(config, &twiddles);

    let mut tb0 = commitment_scheme.tree_builder();
    tb0.extend_evals(vec![]);
    tb0.commit(prover_channel);

    let t_commit = Instant::now();
    let trace = fib_generate_trace::<FIB_SEQUENCE_LENGTH, SimdBackend>(&inputs);
    let mut tb1 = commitment_scheme.tree_builder();
    tb1.extend_evals(trace);
    tb1.commit(prover_channel);
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1e3;

    let component = WideFibonacciComponent::new(
        &mut TraceLocationAllocator::default(),
        WideFibonacciEval::<FIB_SEQUENCE_LENGTH> { log_n_rows },
        SecureField::zero(),
    );

    let t_prove = Instant::now();
    let proof = prove::<SimdBackend, Blake2sM31MerkleChannel>(
        &[&component],
        prover_channel,
        commitment_scheme,
    )
    .expect("wide_fibonacci prove failed");
    let open_ms = t_prove.elapsed().as_secs_f64() * 1e3;
    let prove_ms = commit_ms + open_ms;
    let proof_bytes = proof.size_estimate();

    let sizes = component.trace_log_degree_bounds();
    let mut v_best_ms = f64::INFINITY;
    for _ in 0..3 {
        let tv = Instant::now();
        let verifier_channel = &mut Blake2sM31Channel::default();
        let mut verifier_cs = CommitmentSchemeVerifier::<Blake2sM31MerkleChannel>::new(config);
        verifier_cs.commit(proof.commitments[0], &sizes[0], verifier_channel);
        verifier_cs.commit(proof.commitments[1], &sizes[1], verifier_channel);
        verify(
            &[&component],
            verifier_channel,
            &mut verifier_cs,
            proof.clone(),
        )
        .expect("wide_fibonacci verify failed");
        v_best_ms = v_best_ms.min(tv.elapsed().as_secs_f64() * 1e3);
    }

    let mstep_s = (total_steps as f64) / 1e6 / (prove_ms / 1000.0);
    print_row(
        "tier2_arith",
        "wide_fibonacci",
        total_steps,
        "steps",
        config.security_bits(),
        threads,
        commit_ms,
        prove_ms,
        v_best_ms,
        proof_bytes,
        "Mstep/s",
        mstep_s,
    );
}

fn main() {
    let cli = parse_cli();
    if let Some(t) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }
    let threads = rayon::current_num_threads();

    if cli.print_header {
        println!("{CSV_HEADER}");
    }

    let configs = selected_configs(cli.cfg_sel);
    let in_pcs = matches!(cli.suite, Suite::Pcs | Suite::All);
    let in_blake = matches!(cli.suite, Suite::Blake | Suite::All);
    let in_fib = matches!(cli.suite, Suite::Fib | Suite::All);

    if in_pcs && want_workload(&cli, "circle_pcs") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![1, 4, 16, 64],
        };
        for mib in scales {
            for &(_, cfg) in &configs {
                run_circle_pcs_mib(mib, cfg, threads);
            }
        }
    }

    if in_blake && want_workload(&cli, "blake2s") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![256, 1024, 4096],
        };
        for inst in scales {
            for &(_, cfg) in &configs {
                run_blake2s(inst, cfg, threads);
            }
        }
    }

    if in_fib && want_workload(&cli, "wide_fibonacci") {
        let scales = match cli.scale {
            Some(s) => vec![s],
            None => vec![65536, 262144, 1048576],
        };
        for steps in scales {
            for &(_, cfg) in &configs {
                run_wide_fibonacci(steps, cfg, threads);
            }
        }
    }
}
