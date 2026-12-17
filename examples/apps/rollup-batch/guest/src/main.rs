#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec::Vec;
use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn hash_balances(balances: &[u64]) -> [u8; 32] {
    let mut h = precompile::Sha256Hasher::new();
    for &b in balances {
        h.update(&b.to_le_bytes());
    }
    h.finalize()
}

fn main() {
    let num_accounts = io::read_u64() as usize;
    let mut balances = Vec::with_capacity(num_accounts);
    let mut supply_before: u128 = 0;
    for _ in 0..num_accounts {
        let bal = io::read_u64();
        supply_before += bal as u128;
        balances.push(bal);
    }

    let pre_state_root = hash_balances(&balances);

    let tx_count = io::read_u64() as usize;
    for _ in 0..tx_count {
        let from = io::read_u64() as usize;
        let to = io::read_u64() as usize;
        let amount = io::read_u64();

        assert!(from < num_accounts && to < num_accounts, "account OOB");
        assert!(balances[from] >= amount, "insufficient balance");
        balances[from] -= amount;
        balances[to] = balances[to].checked_add(amount).expect("balance overflow");
    }

    let mut supply_after: u128 = 0;
    for &b in &balances {
        supply_after += b as u128;
    }
    assert_eq!(supply_before, supply_after, "supply conservation violated");

    let post_state_root = hash_balances(&balances);

    let mut pub_h = precompile::Sha256Hasher::new();
    pub_h.update(&pre_state_root);
    pub_h.update(&post_state_root);
    pub_h.update(&(tx_count as u64).to_le_bytes());
    let digest = pub_h.finalize();

    io::commit_digest(&digest);
}
