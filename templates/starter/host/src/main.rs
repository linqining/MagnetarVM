use magnetar_sdk::{ProverClient, StdinBuilder};
use std::path::Path;

fn main() {
    let elf_path = Path::new("../guest/target/riscv64im-unknown-none-elf/release/starter-guest");
    let elf_bytes = std::fs::read(elf_path).unwrap_or_else(|e| {
        panic!(
            "failed to read guest ELF at {}: {e}\nBuild it first: cargo run -p cargo-magnetar -- build --manifest-path guest/Cargo.toml",
            elf_path.display()
        );
    });

    let client = ProverClient::new();
    let (pk, vk) = client.setup_elf(&elf_bytes).expect("setup_elf");

    let secret = b"magnetar-zkvm-starter";
    let mut stdin = StdinBuilder::new();
    stdin.write_bytes(secret);

    // 1. Fast dry-run execution
    let exec = client.execute(&pk, &stdin).expect("execute");
    println!(
        "Executed {} virtual cycles (padded 2^{})",
        exec.executed_cycles, exec.log_cycles
    );
    assert!(exec.public_outputs.matches_sha256_of(secret));

    // 2. 120-bit Zero-Knowledge proof & verification
    let bundle = client.prove(&pk, &stdin).zk().run().expect("prove");
    client.verify(&vk, &bundle).expect("verify");
    println!(
        "120-bit ZK proof verified! public_outputs={:02x?}",
        bundle.public_outputs.as_bytes()
    );
}
