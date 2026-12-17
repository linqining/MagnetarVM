use magnetar_fast::guest_wire::{
    encode_committed_zk_proof, encode_preprocessed_rom, encode_sparse_initial_ram,
};
use magnetar_sdk::{ProofKind, ProverClient, StdinBuilder};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;

fn hash_balances(balances: &[u64]) -> [u8; 32] {
    let mut h = Sha256::new();
    for &b in balances {
        h.update(b.to_le_bytes());
    }
    h.finalize().into()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let export_dir = args
        .windows(2)
        .find(|w| w[0] == "--export-wasm-fixture")
        .map(|w| w[1].clone());

    let elf_path = Path::new(
        "examples/apps/rollup-batch/guest/target/riscv64im-unknown-none-elf/release/rollup-batch-guest",
    );
    let fallback_path =
        Path::new("../guest/target/riscv64im-unknown-none-elf/release/rollup-batch-guest");
    let path = if elf_path.exists() {
        elf_path
    } else {
        fallback_path
    };
    let elf_bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "failed to read guest ELF at {}: {e}\nBuild it first with:\n  cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/rollup-batch/guest/Cargo.toml",
            path.display()
        );
    });

    // 16 initial accounts with balances
    let initial_balances: Vec<u64> = (0..16).map(|i| 10_000 + i * 500).collect();
    // 32 deterministic token transfers
    let txs: Vec<(u64, u64, u64)> = (0..32)
        .map(|i| (i % 16, (i * 5 + 3) % 16, 100 + (i % 7) * 25))
        .collect();

    let pre_root = hash_balances(&initial_balances);
    let mut post_balances = initial_balances.clone();
    for &(from, to, amt) in &txs {
        post_balances[from as usize] -= amt;
        post_balances[to as usize] += amt;
    }
    let post_root = hash_balances(&post_balances);

    let mut pub_h = Sha256::new();
    pub_h.update(pre_root);
    pub_h.update(post_root);
    pub_h.update((txs.len() as u64).to_le_bytes());
    let expected_digest: [u8; 32] = pub_h.finalize().into();

    let mut stdin = StdinBuilder::new();
    stdin.write_u64(initial_balances.len() as u64);
    for &b in &initial_balances {
        stdin.write_u64(b);
    }
    stdin.write_u64(txs.len() as u64);
    for &(from, to, amt) in &txs {
        stdin.write_u64(from).write_u64(to).write_u64(amt);
    }

    let client = ProverClient::new();
    let (pk, vk) = client.setup_elf(&elf_bytes).expect("setup_elf");

    let t_prove = Instant::now();
    let bundle = client.prove(&pk, &stdin).zk().run().expect("prove zk");
    let prove_ms = t_prove.elapsed().as_secs_f64() * 1e3;

    let t_ver = Instant::now();
    client.verify(&vk, &bundle).expect("verify zk");
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;

    assert_eq!(bundle.public_outputs.as_bytes(), &expected_digest);
    println!("=== MagnetarVM Rollup-Batch Demo (16 accounts, 32 txs) ===");
    println!("Cycles:     {}", bundle.executed_cycles);
    println!("120-bit ZK: prove = {:.2} ms | verify = {:.2} ms", prove_ms, verify_ms);
    println!("Pre-Root:   {:02x?}", &pre_root[..8]);
    println!("Post-Root:  {:02x?}", &post_root[..8]);
    println!("VERIFIED OK");

    if let Some(dir) = export_dir {
        let out = Path::new(&dir);
        std::fs::create_dir_all(out).expect("create export dir");
        if let ProofKind::SingleZk(ref zk_proof) = bundle.kind {
            std::fs::write(out.join("demo_rom.bin"), encode_preprocessed_rom(pk.rom()))
                .expect("write demo_rom.bin");
            std::fs::write(
                out.join("demo_ram.bin"),
                encode_sparse_initial_ram(pk.initial_ram()),
            )
            .expect("write demo_ram.bin");
            std::fs::write(
                out.join("demo_proof.bin"),
                encode_committed_zk_proof(zk_proof),
            )
            .expect("write demo_proof.bin");
            println!("Exported WASM verifier fixture to {}", out.display());
        }
    }
}
