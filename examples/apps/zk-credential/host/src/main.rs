use magnetar_sdk::{ProverClient, StdinBuilder};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;

fn sha256_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(left);
    h.update(right);
    h.finalize().into()
}

fn main() {
    let elf_path = Path::new(
        "examples/apps/zk-credential/guest/target/riscv64im-unknown-none-elf/release/zk-credential-guest",
    );
    let fallback_path =
        Path::new("../guest/target/riscv64im-unknown-none-elf/release/zk-credential-guest");
    let path = if elf_path.exists() {
        elf_path
    } else {
        fallback_path
    };
    let elf_bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "failed to read guest ELF at {}: {e}\nBuild it first with:\n  cargo run --release -p cargo-magnetar -- build --manifest-path examples/apps/zk-credential/guest/Cargo.toml",
            path.display()
        );
    });

    // Public policy
    let current_year = 2026u64;
    let min_age = 18u64;
    let scope = 0x2026_0001u64;

    // Private user credential
    let secret_key = [0x42u8; 32];
    let birth_year = 1998u64;
    let salt = [0x99u8; 32];

    let mut leaf_h = Sha256::new();
    leaf_h.update(secret_key);
    leaf_h.update(birth_year.to_le_bytes());
    leaf_h.update(salt);
    let my_leaf: [u8; 32] = leaf_h.finalize().into();

    // Build a depth-4 Merkle tree (16 members); user sits at index 5
    let depth = 4usize;
    let leaf_index = 5u64;
    let siblings: [[u8; 32]; 4] = [
        Sha256::digest(b"member-4").into(),
        Sha256::digest(b"subtree-6-7").into(),
        Sha256::digest(b"subtree-0-3").into(),
        Sha256::digest(b"subtree-8-15").into(),
    ];
    let mut cur = my_leaf;
    let mut idx = leaf_index;
    for sib in &siblings {
        cur = if (idx & 1) == 0 {
            sha256_pair(&cur, sib)
        } else {
            sha256_pair(sib, &cur)
        };
        idx >>= 1;
    }
    let merkle_root = cur;

    let mut null_h = Sha256::new();
    null_h.update(b"nullifier");
    null_h.update(secret_key);
    null_h.update(scope.to_le_bytes());
    let nullifier: [u8; 32] = null_h.finalize().into();

    let mut pub_h = Sha256::new();
    pub_h.update(merkle_root);
    pub_h.update(nullifier);
    pub_h.update(current_year.to_le_bytes());
    pub_h.update(min_age.to_le_bytes());
    pub_h.update(scope.to_le_bytes());
    let expected_digest: [u8; 32] = pub_h.finalize().into();

    let mut stdin = StdinBuilder::new();
    stdin
        .write_u64(current_year)
        .write_u64(min_age)
        .write_u64(scope)
        .write_fixed(&secret_key)
        .write_u64(birth_year)
        .write_fixed(&salt)
        .write_u64(depth as u64)
        .write_u64(leaf_index);
    for sib in &siblings {
        stdin.write_fixed(sib);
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
    println!("=== MagnetarVM ZK-Credential Demo ===");
    println!("Cycles:      {}", bundle.executed_cycles);
    println!("120-bit ZK:  prove = {:.2} ms | verify = {:.2} ms", prove_ms, verify_ms);
    println!("Merkle Root: {:02x?}", &merkle_root[..8]);
    println!("Nullifier:   {:02x?}", &nullifier[..8]);
    println!("VERIFIED OK (identity & exact birth year remain completely hidden)");
}
