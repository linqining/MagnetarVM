#![no_std]
#![no_main]

extern crate alloc;

use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    // Public policy parameters (also included in the final commitment)
    let current_year = io::read_u64();
    let min_age = io::read_u64();
    let scope = io::read_u64();

    // Private identity witness (hidden in 120-bit ZK)
    let secret_key = io::read_fixed::<32>();
    let birth_year = io::read_u64();
    let salt = io::read_fixed::<32>();

    // Enforce age policy: current_year >= birth_year && (current_year - birth_year) >= min_age
    assert!(current_year >= birth_year, "invalid birth_year");
    assert!(current_year - birth_year >= min_age, "age below threshold");

    // Compute leaf = SHA-256(secret_key || birth_year_le || salt)
    let mut leaf_h = precompile::Sha256Hasher::new();
    leaf_h.update(&secret_key);
    leaf_h.update(&birth_year.to_le_bytes());
    leaf_h.update(&salt);
    let mut cur = leaf_h.finalize();

    // Verify Merkle inclusion path
    let depth = io::read_u64() as usize;
    let mut leaf_index = io::read_u64();
    for _ in 0..depth {
        let sibling = io::read_fixed::<32>();
        let mut node_h = precompile::Sha256Hasher::new();
        if (leaf_index & 1) == 0 {
            node_h.update(&cur);
            node_h.update(&sibling);
        } else {
            node_h.update(&sibling);
            node_h.update(&cur);
        }
        cur = node_h.finalize();
        leaf_index >>= 1;
    }
    let merkle_root = cur;

    // Compute deterministic nullifier = SHA-256("nullifier" || secret_key || scope_le)
    let mut null_h = precompile::Sha256Hasher::new();
    null_h.update(b"nullifier");
    null_h.update(&secret_key);
    null_h.update(&scope.to_le_bytes());
    let nullifier = null_h.finalize();

    // Commit public statement: SHA-256(merkle_root || nullifier || current_year || min_age || scope)
    let mut pub_h = precompile::Sha256Hasher::new();
    pub_h.update(&merkle_root);
    pub_h.update(&nullifier);
    pub_h.update(&current_year.to_le_bytes());
    pub_h.update(&min_age.to_le_bytes());
    pub_h.update(&scope.to_le_bytes());
    let public_digest = pub_h.finalize();

    io::commit_digest(&public_digest);
}
