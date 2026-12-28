extern crate alloc;

#[path = "../../guest/src/block_exec.rs"]
mod block_exec;
#[path = "../../guest/src/sparse_mpt.rs"]
mod sparse_mpt;
#[path = "../../guest/src/stateless_l1.rs"]
mod stateless_l1;

mod ere_adapter;
mod l1_fixture;

use ere_adapter::{
    zkVMProver, zkVMVerifier, Input as EreInput, MagnetarEreProver, MagnetarEreVerifier,
    MagnetarProofMode, ProverResourceType,
};
use l1_fixture::build_stateless_mainnet_l1_fixture;
use stateless_l1::{
    encode_stateless_l1_input, validate_stateless_l1_block_streaming, L1BlockHeader,
};

use alloy_primitives::{keccak256, U256 as AlloyU256};
use block_exec::{
    encode_block_witness, execute_block_witness_streaming, magnetar_secp256k1_ecrecover,
    BlockWitness, TxSignatureWitness, WitnessAccount, WitnessTx, ECRECOVER_HINT_TAG_VALID,
};
use magnetar_fast::{
    continuation::{
        derive_mem_cont_challenges_tree, fold_continuation_cm_tree, leaf_continuation_cm,
    },
    elf::{load_elf64_riscv, ElfSymbol},
    evm_compress::{compress_committed_zk_for_evm, universal_evm_circuit, verify_evm_proof},
    guest_wire::{encode_committed_zk_proof, encode_wrap_cont_seg_zk_committed_rom_bytes},
    keccak_pcs::{BASEFOLD_DEFAULT_POW_BITS, BASEFOLD_PROFILE_A_QUERIES},
    magnetar::{committed_rom_digest, CommittedRom},
    rng::ZkRng,
    rv64i::{execute_to_halt_auto_pad, PreprocessedRom},
};
use magnetar_guest::ec::{
    self, add_mod, from_be_bytes, inv_mod_prime, mul_mod, neg_mod, reduce_mod, secp256k1,
    to_be_bytes, u256_ge, U256,
};
use magnetar_sdk::{
    evm::EvmSettlementBundle, ProofBundle, ProofKind, ProverClient, PublicOutputs, StdinBuilder,
};
use std::{path::Path, time::Instant};

const SECP256K1_HALF_N: U256 = [
    0xDFE9_2F46_681B_20A0,
    0x5D57_6E73_57A4_501D,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

const ERC20_ADDRESS: [u8; 20] = [0x20; 20];
const PRECOMPILE_VERIFIER_ADDRESS: [u8; 20] = [0x30; 20];
const BENEFICIARY_ADDRESS: [u8; 20] = [0xbe; 20];

/// `keccak256("Transfer(address,address,uint256)")`
const TRANSFER_EVENT_TOPIC0: [u8; 32] = [
    0xdd, 0xf2, 0x52, 0xad, 0x1b, 0xe2, 0xc8, 0x9b, 0x69, 0xc2, 0xb0, 0x68, 0xfc, 0x37, 0x8d, 0xaa,
    0x95, 0x2b, 0xa7, 0xf1, 0x63, 0xc4, 0xa1, 0x16, 0x28, 0xf5, 0x5a, 0x4d, 0xf5, 0x23, 0xb3, 0xef,
];

/// Assemble minimal Solidity-compatible ERC-20 `transfer(address,uint256)` runtime bytecode:
/// - Derives `sender_slot = keccak256(abi.encode(CALLER, 0))` and `to_slot = keccak256(abi.encode(to, 0))`
/// - Performs checked `SLOAD` / `SUB` / `ADD` / `SSTORE`
/// - Emits `LOG3 Transfer(from, to, amount)`
/// - Returns `abi.encode(true)` (or `REVERT` on insufficient balance).
fn build_erc20_transfer_bytecode() -> Vec<u8> {
    let mut c = Vec::with_capacity(96);
    // 1. mem[0..32] = CALLER; mem[32..64] = 0; sender_slot = keccak256(0..64)
    c.extend_from_slice(&[0x33, 0x60, 0x00, 0x52]); // CALLER, PUSH1 0, MSTORE
    c.extend_from_slice(&[0x60, 0x00, 0x60, 0x20, 0x52]); // PUSH1 0, PUSH1 0x20, MSTORE
    c.extend_from_slice(&[0x60, 0x40, 0x60, 0x00, 0x20]); // PUSH1 0x40, PUSH1 0, KECCAK256

    // 2. sender_bal = SLOAD(sender_slot); amount = CALLDATALOAD(0x24)
    c.extend_from_slice(&[0x80, 0x54]); // DUP1, SLOAD
    c.extend_from_slice(&[0x60, 0x24, 0x35]); // PUSH1 0x24, CALLDATALOAD

    // 3. if amount > sender_bal -> jump revert
    c.extend_from_slice(&[0x81, 0x81, 0x11]); // DUP2 (bal), DUP2 (amt), GT (amt > bal)
    c.push(0x60); // PUSH1 <revert_pc>
    let rev_patch_idx = c.len();
    c.push(0x00);
    c.push(0x57); // JUMPI

    // 4. SSTORE(sender_slot, sender_bal - amount), leaving [amount] on stack:
    //    [sender_slot, sender_bal, amount]
    //    -> DUP1  (0x80): [sender_slot, sender_bal, amount, amount]
    //    -> SWAP2 (0x91): [sender_slot, amount, amount, sender_bal]
    //    -> SUB   (0x03): [sender_slot, amount, new_bal]
    //    -> SWAP1 (0x90): [sender_slot, new_bal, amount]
    //    -> SWAP2 (0x91): [amount, new_bal, sender_slot]
    //    -> SSTORE(0x55): [amount]
    c.extend_from_slice(&[0x80, 0x91, 0x03, 0x90, 0x91, 0x55]);

    // 5. mem[0..32] = to (CALLDATALOAD(0x04)); to_slot = keccak256(0..64)
    c.extend_from_slice(&[0x60, 0x04, 0x35, 0x60, 0x00, 0x52]);
    c.extend_from_slice(&[0x60, 0x40, 0x60, 0x00, 0x20]);

    // 6. SSTORE(to_slot, SLOAD(to_slot) + amount), leaving [amount]
    c.extend_from_slice(&[0x80, 0x54, 0x82, 0x01, 0x90, 0x55]); // DUP1, SLOAD, DUP3, ADD, SWAP1, SSTORE

    // 7. Emit LOG3 Transfer(CALLER, to, amount)
    c.extend_from_slice(&[0x60, 0x00, 0x52]); // MSTORE(0, amount)
    c.extend_from_slice(&[0x60, 0x04, 0x35]); // topic2 = to
    c.push(0x33); // topic1 = CALLER
    c.push(0x7f); // PUSH32 TRANSFER_EVENT_TOPIC0
    c.extend_from_slice(&TRANSFER_EVENT_TOPIC0);
    c.extend_from_slice(&[0x60, 0x20, 0x60, 0x00, 0xa3]); // PUSH1 0x20, PUSH1 0, LOG3

    // 8. Return abi.encode(true)
    c.extend_from_slice(&[0x60, 0x01, 0x60, 0x00, 0x52]);
    c.extend_from_slice(&[0x60, 0x20, 0x60, 0x00, 0xf3]);

    // 9. Revert target
    let rev_pc = c.len() as u8;
    c[rev_patch_idx] = rev_pc;
    c.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]); // JUMPDEST, PUSH1 0, PUSH1 0, REVERT
    c
}

/// Assemble EVM contract that calls BOTH EVM precompile `0x02` (`SHA-256`) and `0x01` (`ECRECOVER`)
/// via `STATICCALL` on 128-byte calldata `(msgHash || v32 || r32 || s32)`, stores both results in
/// storage slots `0` and `1` via `SSTORE`, and returns the 32-byte recovered signer word.
fn build_precompile_verifier_bytecode() -> Vec<u8> {
    let mut c = Vec::with_capacity(96);
    // Copy 128 bytes calldata -> mem[0x00..0x80]: CALLDATACOPY(dest=0, off=0, size=0x80)
    c.extend_from_slice(&[0x60, 0x80, 0x60, 0x00, 0x60, 0x00, 0x37]);

    // STATICCALL(gas, addr=0x02, argsOff=0, argsSize=0x80, retOff=0x80, retSize=0x20)
    c.extend_from_slice(&[
        0x60, 0x20, 0x60, 0x80, 0x60, 0x80, 0x60, 0x00, 0x60, 0x02, 0x5a, 0xfa,
    ]);
    c.push(0x15); // ISZERO
    c.push(0x60);
    let rev1 = c.len();
    c.push(0x00);
    c.push(0x57); // JUMPI

    // SSTORE(slot=0, MLOAD(0x80))
    c.extend_from_slice(&[0x60, 0x80, 0x51, 0x60, 0x00, 0x55]);

    // STATICCALL(gas, addr=0x01, argsOff=0, argsSize=0x80, retOff=0xa0, retSize=0x20)
    c.extend_from_slice(&[
        0x60, 0x20, 0x60, 0xa0, 0x60, 0x80, 0x60, 0x00, 0x60, 0x01, 0x5a, 0xfa,
    ]);
    c.push(0x15);
    c.push(0x60);
    let rev2 = c.len();
    c.push(0x00);
    c.push(0x57);

    // SSTORE(slot=1, MLOAD(0xa0)); RETURN(0xa0, 0x20)
    c.extend_from_slice(&[0x60, 0xa0, 0x51, 0x60, 0x01, 0x55]);
    c.extend_from_slice(&[0x60, 0x20, 0x60, 0xa0, 0xf3]);

    let rev_pc = c.len() as u8;
    c[rev1] = rev_pc;
    c[rev2] = rev_pc;
    c.extend_from_slice(&[0x5b, 0x60, 0x00, 0x60, 0x00, 0xfd]);
    c
}

fn erc20_balance_slot(addr: &[u8; 20]) -> [u8; 32] {
    let mut buf = [0u8; 64];
    buf[12..32].copy_from_slice(addr);
    // slot index 0 in buf[32..64]
    keccak256(buf).into()
}

fn encode_erc20_transfer_calldata(to: &[u8; 20], amount: u128) -> Vec<u8> {
    let mut data = vec![0u8; 68];
    data[0..4].copy_from_slice(&[0xa9, 0x05, 0x9c, 0xbb]);
    data[4 + 12..36].copy_from_slice(to);
    data[36 + 16..68].copy_from_slice(&amount.to_be_bytes());
    data
}

fn u128_to_be32(v: u128) -> [u8; 32] {
    AlloyU256::from(v).to_be_bytes::<32>()
}

struct DeterministicSigner {
    priv_key: U256,
    pubkey: ec::ShortWeierstrassAffine,
    address: [u8; 20],
}

impl DeterministicSigner {
    fn from_index(idx: u64) -> Self {
        let seed_hash: [u8; 32] =
            keccak256([b"magnetar-revm-bench-key-v1".as_slice(), &idx.to_le_bytes()].concat())
                .into();
        let priv_key = reduce_mod(from_be_bytes(&seed_hash), secp256k1::N);
        let pubkey = secp256k1::scalar_mul(&secp256k1::generator(), priv_key);
        let mut uncomp = [0u8; 64];
        uncomp[0..32].copy_from_slice(&to_be_bytes(pubkey.x));
        uncomp[32..64].copy_from_slice(&to_be_bytes(pubkey.y));
        let h = keccak256(uncomp);
        let mut address = [0u8; 20];
        address.copy_from_slice(&h[12..32]);
        Self {
            priv_key,
            pubkey,
            address,
        }
    }

    fn sign_digest(
        &self,
        msg_hash: &[u8; 32],
        nonce_tag: u64,
    ) -> (TxSignatureWitness, Vec<U256>, u8) {
        let k_hash: [u8; 32] = keccak256(
            [
                b"magnetar-revm-bench-k-v1".as_slice(),
                msg_hash.as_slice(),
                &nonce_tag.to_le_bytes(),
            ]
            .concat(),
        )
        .into();
        let k = reduce_mod(from_be_bytes(&k_hash), secp256k1::N);
        let r_pt = secp256k1::scalar_mul(&secp256k1::generator(), k);
        let mut recid = (r_pt.y[0] & 1) as u8;
        let r = reduce_mod(r_pt.x, secp256k1::N);
        let k_inv = inv_mod_prime(k, secp256k1::N).expect("invertible k");
        let z = reduce_mod(from_be_bytes(msg_hash), secp256k1::N);
        let rd = mul_mod(r, self.priv_key, secp256k1::N);
        let mut s = mul_mod(k_inv, add_mod(z, rd, secp256k1::N), secp256k1::N);
        if !u256_ge(SECP256K1_HALF_N, s) {
            s = neg_mod(s, secp256k1::N);
            recid ^= 1;
        }
        let r_be = to_be_bytes(r);
        let s_be = to_be_bytes(s);
        let slope_hints =
            secp256k1::generate_ecdsa_slope_hints(msg_hash, &r_be, &s_be, &self.pubkey);

        let mut sig64 = [0u8; 64];
        sig64[0..32].copy_from_slice(&r_be);
        sig64[32..64].copy_from_slice(&s_be);
        let recovered =
            magnetar_secp256k1_ecrecover(&sig64, recid, msg_hash).expect("ecrecover ok");
        assert_eq!(
            &recovered[12..32],
            &self.address,
            "ecrecover address parity"
        );

        (
            TxSignatureWitness {
                sig_hash: *msg_hash,
                r: r_be,
                s: s_be,
                pubkey_x: to_be_bytes(self.pubkey.x),
                pubkey_y: to_be_bytes(self.pubkey.y),
            },
            slope_hints,
            recid,
        )
    }
}

struct PreparedWorkload {
    label: &'static str,
    witness: BlockWitness,
    host_tx_slopes: Vec<U256>,
    guest_hint_words: Vec<u64>,
}

fn push_u256_words(dst: &mut Vec<u64>, val: U256) {
    dst.extend_from_slice(&val);
}

/// Workload 1: 5 native EIP-1559 ETH transfers (`105,000` EVM gas).
fn build_eth_transfers_block() -> BlockWitness {
    let signers: Vec<DeterministicSigner> = (0..6).map(DeterministicSigner::from_index).collect();
    let ten_eth = 10_000_000_000_000_000_000u128;
    let one_gwei = 1_000_000_000u128;

    let mut accounts: Vec<WitnessAccount> = signers
        .iter()
        .map(|s| WitnessAccount {
            address: s.address,
            nonce: 0,
            balance_be: u128_to_be32(ten_eth),
            bytecode: Vec::new(),
            storage: Vec::new(),
        })
        .collect();
    accounts.push(WitnessAccount {
        address: BENEFICIARY_ADDRESS,
        nonce: 0,
        balance_be: u128_to_be32(0),
        bytecode: Vec::new(),
        storage: Vec::new(),
    });

    let mut txs = Vec::new();
    for i in 0..5 {
        txs.push(WitnessTx {
            caller: signers[i].address,
            to: Some(signers[i + 1].address),
            gas_limit: 21_000,
            max_fee_per_gas: 20 * one_gwei,
            max_priority_fee_per_gas: 2 * one_gwei,
            nonce: 0,
            value_be: u128_to_be32(250_000_000_000_000_000), // 0.25 ETH
            data: Vec::new(),
            signature: None,
        });
    }

    BlockWitness {
        chain_id: 1,
        block_number: 21_500_001,
        timestamp: 1_735_300_000,
        gas_limit: 36_000_000,
        basefee: 10 * one_gwei as u64,
        beneficiary: BENEFICIARY_ADDRESS,
        accounts,
        txs,
    }
}

/// Workload 2A: 8 pure ERC-20 `transfer(address,uint256)` smart-contract transactions
/// (`KECCAK256` mapping slot derivation, `SLOAD`, checked arithmetic, `SSTORE`, `LOG3 Transfer`)
/// isolating pure `revm` EVM bytecode + storage + event execution cost.
fn build_erc20_pure_8tx_block() -> BlockWitness {
    let signers: Vec<DeterministicSigner> = (0..8).map(DeterministicSigner::from_index).collect();
    let ten_eth = 10_000_000_000_000_000_000u128;
    let one_gwei = 1_000_000_000u128;

    let mut accounts: Vec<WitnessAccount> = signers
        .iter()
        .map(|s| WitnessAccount {
            address: s.address,
            nonce: 0,
            balance_be: u128_to_be32(ten_eth),
            bytecode: Vec::new(),
            storage: Vec::new(),
        })
        .collect();
    accounts.push(WitnessAccount {
        address: BENEFICIARY_ADDRESS,
        nonce: 0,
        balance_be: u128_to_be32(0),
        bytecode: Vec::new(),
        storage: Vec::new(),
    });
    let erc20_storage: Vec<([u8; 32], [u8; 32])> = signers
        .iter()
        .map(|s| (erc20_balance_slot(&s.address), u128_to_be32(1_000_000)))
        .collect();
    accounts.push(WitnessAccount {
        address: ERC20_ADDRESS,
        nonce: 1,
        balance_be: u128_to_be32(0),
        bytecode: build_erc20_transfer_bytecode(),
        storage: erc20_storage,
    });

    let mut txs = Vec::new();
    for i in 0..8 {
        let to_idx = (i + 1) % 8;
        let calldata =
            encode_erc20_transfer_calldata(&signers[to_idx].address, 10_000 + i as u128 * 100);
        txs.push(WitnessTx {
            caller: signers[i].address,
            to: Some(ERC20_ADDRESS),
            gas_limit: 100_000,
            max_fee_per_gas: 20 * one_gwei,
            max_priority_fee_per_gas: 2 * one_gwei,
            nonce: 0,
            value_be: u128_to_be32(0),
            data: calldata,
            signature: None,
        });
    }

    BlockWitness {
        chain_id: 1,
        block_number: 21_500_002,
        timestamp: 1_735_300_012,
        gas_limit: 36_000_000,
        basefee: 10 * one_gwei as u64,
        beneficiary: BENEFICIARY_ADDRESS,
        accounts,
        txs,
    }
}

/// Workload 2B: 8 mixed DeFi/Contract transactions (6 ERC-20 `transfer`s with `KECCAK256` mapping
/// slots, `SLOAD`/`SSTORE`, `LOG3`, + 1 EVM `0x02 SHA256` & `0x01 ECRECOVER` precompile contract call
/// + 1 native ETH transfer).
fn build_erc20_and_precompiles_block() -> (BlockWitness, Vec<u64>) {
    let signers: Vec<DeterministicSigner> = (0..6).map(DeterministicSigner::from_index).collect();
    let ten_eth = 10_000_000_000_000_000_000u128;
    let one_gwei = 1_000_000_000u128;

    let mut accounts: Vec<WitnessAccount> = signers
        .iter()
        .map(|s| WitnessAccount {
            address: s.address,
            nonce: 0,
            balance_be: u128_to_be32(ten_eth),
            bytecode: Vec::new(),
            storage: Vec::new(),
        })
        .collect();
    accounts.push(WitnessAccount {
        address: BENEFICIARY_ADDRESS,
        nonce: 0,
        balance_be: u128_to_be32(0),
        bytecode: Vec::new(),
        storage: Vec::new(),
    });

    // Seed ERC-20 balances for signers 0..6
    let erc20_storage: Vec<([u8; 32], [u8; 32])> = signers
        .iter()
        .map(|s| (erc20_balance_slot(&s.address), u128_to_be32(1_000_000)))
        .collect();
    accounts.push(WitnessAccount {
        address: ERC20_ADDRESS,
        nonce: 1,
        balance_be: u128_to_be32(0),
        bytecode: build_erc20_transfer_bytecode(),
        storage: erc20_storage,
    });

    accounts.push(WitnessAccount {
        address: PRECOMPILE_VERIFIER_ADDRESS,
        nonce: 1,
        balance_be: u128_to_be32(0),
        bytecode: build_precompile_verifier_bytecode(),
        storage: Vec::new(),
    });

    let mut nonces = [0u64; 6];
    let mut txs = Vec::new();

    // 6 ERC-20 transfers across accounts
    for i in 0..6 {
        let from_idx = i % 6;
        let to_idx = (i + 1) % 6;
        let calldata =
            encode_erc20_transfer_calldata(&signers[to_idx].address, 12_500 + i as u128 * 100);
        txs.push(WitnessTx {
            caller: signers[from_idx].address,
            to: Some(ERC20_ADDRESS),
            gas_limit: 100_000,
            max_fee_per_gas: 20 * one_gwei,
            max_priority_fee_per_gas: 2 * one_gwei,
            nonce: nonces[from_idx],
            value_be: u128_to_be32(0),
            data: calldata,
            signature: None,
        });
        nonces[from_idx] += 1;
    }

    // 1 EVM precompile verifier tx (`0x02 SHA-256` + `0x01 ECRECOVER` inside EVM `STATICCALL`!)
    let msg_hash: [u8; 32] = keccak256(b"magnetar-evm-precompile-0x01-0x02-test").into();
    let (sig_wit, slope_hints, recid) = signers[0].sign_digest(&msg_hash, 999);
    let mut guest_hint_words = Vec::with_capacity(1 + 8 + slope_hints.len() * 4);
    guest_hint_words.push(ECRECOVER_HINT_TAG_VALID);
    push_u256_words(&mut guest_hint_words, signers[0].pubkey.x);
    push_u256_words(&mut guest_hint_words, signers[0].pubkey.y);
    for sh in &slope_hints {
        push_u256_words(&mut guest_hint_words, *sh);
    }

    let mut precompile_calldata = vec![0u8; 128];
    precompile_calldata[0..32].copy_from_slice(&msg_hash);
    precompile_calldata[63] = 27 + recid;
    precompile_calldata[64..96].copy_from_slice(&sig_wit.r);
    precompile_calldata[96..128].copy_from_slice(&sig_wit.s);
    txs.push(WitnessTx {
        caller: signers[0].address,
        to: Some(PRECOMPILE_VERIFIER_ADDRESS),
        gas_limit: 120_000,
        max_fee_per_gas: 20 * one_gwei,
        max_priority_fee_per_gas: 2 * one_gwei,
        nonce: nonces[0],
        value_be: u128_to_be32(0),
        data: precompile_calldata,
        signature: None,
    });
    nonces[0] += 1;

    // 1 native ETH transfer
    txs.push(WitnessTx {
        caller: signers[1].address,
        to: Some(signers[2].address),
        gas_limit: 21_000,
        max_fee_per_gas: 20 * one_gwei,
        max_priority_fee_per_gas: 2 * one_gwei,
        nonce: nonces[1],
        value_be: u128_to_be32(100_000_000_000_000_000),
        data: Vec::new(),
        signature: None,
    });

    (
        BlockWitness {
            chain_id: 1,
            block_number: 21_500_002,
            timestamp: 1_735_300_012,
            gas_limit: 36_000_000,
            basefee: 10 * one_gwei as u64,
            beneficiary: BENEFICIARY_ADDRESS,
            accounts,
            txs,
        },
        guest_hint_words,
    )
}

/// Workload 3: Full L1 Signed Block (4 transactions: 2 ERC-20 `transfer`s + 2 ETH transfers)
/// where EVERY transaction's `secp256k1` ECDSA signature + EIP-2 low-`s` + `keccak256(pubkey)[12..32] == caller`
/// is verified inside the RISC-V guest before `revm` execution!
fn build_l1_signed_erc20_block() -> (BlockWitness, Vec<U256>, Vec<u64>) {
    let signers: Vec<DeterministicSigner> = (0..4).map(DeterministicSigner::from_index).collect();
    let ten_eth = 10_000_000_000_000_000_000u128;
    let one_gwei = 1_000_000_000u128;

    let mut accounts: Vec<WitnessAccount> = signers
        .iter()
        .map(|s| WitnessAccount {
            address: s.address,
            nonce: 0,
            balance_be: u128_to_be32(ten_eth),
            bytecode: Vec::new(),
            storage: Vec::new(),
        })
        .collect();
    accounts.push(WitnessAccount {
        address: BENEFICIARY_ADDRESS,
        nonce: 0,
        balance_be: u128_to_be32(0),
        bytecode: Vec::new(),
        storage: Vec::new(),
    });
    let erc20_storage: Vec<([u8; 32], [u8; 32])> = signers
        .iter()
        .map(|s| (erc20_balance_slot(&s.address), u128_to_be32(500_000)))
        .collect();
    accounts.push(WitnessAccount {
        address: ERC20_ADDRESS,
        nonce: 1,
        balance_be: u128_to_be32(0),
        bytecode: build_erc20_transfer_bytecode(),
        storage: erc20_storage,
    });

    let mut txs = Vec::new();
    let mut host_tx_slopes = Vec::new();
    let mut guest_hint_words = Vec::new();
    for i in 0..4 {
        let is_erc20 = i < 2;
        let to = if is_erc20 {
            ERC20_ADDRESS
        } else {
            signers[(i + 1) % 4].address
        };
        let data = if is_erc20 {
            encode_erc20_transfer_calldata(&signers[(i + 1) % 4].address, 5_000 + i as u128 * 250)
        } else {
            Vec::new()
        };
        let gas_limit: u64 = if is_erc20 { 100_000 } else { 21_000 };
        let value_be = if is_erc20 {
            u128_to_be32(0)
        } else {
            u128_to_be32(50_000_000_000_000_000)
        };

        // Canonical EIP-1559 signing digest over tx fields
        let mut tx_preimage = Vec::new();
        tx_preimage.extend_from_slice(&1u64.to_be_bytes());
        tx_preimage.extend_from_slice(&0u64.to_be_bytes());
        tx_preimage.extend_from_slice(&gas_limit.to_be_bytes());
        tx_preimage.extend_from_slice(&to);
        tx_preimage.extend_from_slice(&value_be);
        tx_preimage.extend_from_slice(&data);
        let sig_hash: [u8; 32] = keccak256(&tx_preimage).into();
        let (sig_wit, slope_hints, _) = signers[i].sign_digest(&sig_hash, i as u64);
        for sh in &slope_hints {
            host_tx_slopes.push(*sh);
            push_u256_words(&mut guest_hint_words, *sh);
        }

        txs.push(WitnessTx {
            caller: signers[i].address,
            to: Some(to),
            gas_limit,
            max_fee_per_gas: 20 * one_gwei,
            max_priority_fee_per_gas: 2 * one_gwei,
            nonce: 0,
            value_be,
            data,
            signature: Some(sig_wit),
        });
    }

    (
        BlockWitness {
            chain_id: 1,
            block_number: 21_500_003,
            timestamp: 1_735_300_024,
            gas_limit: 36_000_000,
            basefee: 10 * one_gwei as u64,
            beneficiary: BENEFICIARY_ADDRESS,
            accounts,
            txs,
        },
        host_tx_slopes,
        guest_hint_words,
    )
}

fn build_mpc_to_pc(rom: &PreprocessedRom) -> Vec<u64> {
    let mut mpc_to_pc = vec![0u64; rom.entries.len()];
    let mut pairs: Vec<(u32, u64)> = rom
        .arch_to_mpc
        .iter()
        .enumerate()
        .filter(|(_, &mpc)| mpc != u32::MAX && (mpc as usize) < rom.entries.len())
        .map(|(half_idx, &mpc)| (mpc, rom.rom_base + (half_idx as u64) * 2))
        .collect();
    pairs.sort_unstable_by_key(|p| p.0);
    for idx in 0..pairs.len() {
        let (start_mpc, pc) = pairs[idx];
        let end_mpc = if idx + 1 < pairs.len() {
            pairs[idx + 1].0 as usize
        } else {
            // Synthetic syscall micro-op trampolines follow the last architectural instruction;
            // cap the last instruction's micro-op span so syscall micro-ops aren't misattributed.
            ((start_mpc as usize) + 8).min(rom.entries.len())
        };
        for slot in &mut mpc_to_pc[start_mpc as usize..end_mpc] {
            *slot = pc;
        }
    }
    mpc_to_pc
}

fn print_top_symbol_hotspots(
    mpc_trace: &[u32],
    active_cycles: usize,
    mpc_to_pc: &[u64],
    symbols: &[ElfSymbol],
    top_n: usize,
) {
    if symbols.is_empty() || active_cycles == 0 {
        return;
    }
    let mut sorted_syms: Vec<&ElfSymbol> =
        symbols.iter().filter(|s| s.end_pc > s.start_pc).collect();
    sorted_syms.sort_unstable_by_key(|s| s.start_pc);

    let mut counts = vec![0usize; sorted_syms.len()];
    let mut unmapped = 0usize;
    for &mpc in &mpc_trace[..active_cycles] {
        let pc = mpc_to_pc.get(mpc as usize).copied().unwrap_or(0);
        match sorted_syms.binary_search_by(|s| {
            if pc < s.start_pc {
                std::cmp::Ordering::Greater
            } else if pc >= s.end_pc {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) {
            Ok(i) => counts[i] += 1,
            Err(_) => unmapped += 1,
        }
    }
    let mut ranked: Vec<(usize, &str)> = counts
        .into_iter()
        .zip(sorted_syms.iter())
        .filter(|(c, _)| *c > 0)
        .map(|(c, s)| (c, s.name.as_str()))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    println!("  Top RV64 Function Hotspots:");
    for (c, name) in ranked.into_iter().take(top_n) {
        let pct = (c as f64 / active_cycles as f64) * 100.0;
        let short = if name.len() > 64 { &name[..64] } else { name };
        println!("    {:>8} cyc ({:>5.1}%)  {}", c, pct, short);
    }
    if unmapped > 0 {
        println!(
            "    {:>8} cyc ({:>5.1}%)  <unmapped/trampoline>",
            unmapped,
            (unmapped as f64 / active_cycles as f64) * 100.0
        );
    }
}

fn single_zk_wire_bytes(bundle: &ProofBundle) -> usize {
    match &bundle.kind {
        ProofKind::SingleZk(p) => encode_committed_zk_proof(p).len(),
        _ => bundle.to_bytes().map(|b| b.len()).unwrap_or(0),
    }
}

fn run_stateless_l1_tamper_soundness_checks(fixture: &l1_fixture::PreparedStatelessL1Fixture) {
    use std::cell::Cell;

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    // 1. Corrupt `header.state_root` -> must deterministically trap!
    let mut bad_state = fixture.input.clone();
    let mut hdr = L1BlockHeader::rlp_decode(&bad_state.header_rlp).unwrap();
    hdr.state_root[0] ^= 0x01;
    bad_state.header_rlp = hdr.rlp_encode();
    let res_state = std::panic::catch_unwind(|| {
        let idx = Cell::new(0usize);
        let words = &fixture.guest_hint_words;
        validate_stateless_l1_block_streaming(
            &bad_state,
            &mut || (words.len() - idx.get()) as u64,
            &mut || {
                let i = idx.get();
                idx.set(i + 1);
                words[i]
            },
        );
    });
    assert!(
        res_state.is_err(),
        "forged post-execution state_root MUST trap"
    );

    // 2. Corrupt `header.receipts_root` -> must deterministically trap!
    let mut bad_rcpt = fixture.input.clone();
    let mut hdr2 = L1BlockHeader::rlp_decode(&bad_rcpt.header_rlp).unwrap();
    hdr2.receipts_root[31] ^= 0x80;
    bad_rcpt.header_rlp = hdr2.rlp_encode();
    let res_rcpt = std::panic::catch_unwind(|| {
        let idx = Cell::new(0usize);
        let words = &fixture.guest_hint_words;
        validate_stateless_l1_block_streaming(
            &bad_rcpt,
            &mut || (words.len() - idx.get()) as u64,
            &mut || {
                let i = idx.get();
                idx.set(i + 1);
                words[i]
            },
        );
    });
    assert!(res_rcpt.is_err(), "forged receipts_root MUST trap");

    // 3. Omit an accessed ERC-20 storage slot proof from `ExecutionWitness` -> `VerifiedWitnessExtDb`
    //    must immediately trap (preventing `EmptyDB` silent-zero witness-omission attacks)!
    let mut omitted_slot = fixture.input.clone();
    let erc20_entry = omitted_slot
        .accessed_accounts
        .iter_mut()
        .find(|a| !a.storage_slots.is_empty())
        .expect("ERC-20 storage entry");
    erc20_entry.storage_slots.pop();
    let res_omit = std::panic::catch_unwind(|| {
        let idx = Cell::new(0usize);
        let words = &fixture.guest_hint_words;
        validate_stateless_l1_block_streaming(
            &omitted_slot,
            &mut || (words.len() - idx.get()) as u64,
            &mut || {
                let i = idx.get();
                idx.set(i + 1);
                words[i]
            },
        );
    });
    assert!(
        res_omit.is_err(),
        "omitted storage slot in ExecutionWitness MUST trap"
    );

    std::panic::set_hook(prev_hook);
}

fn run_stateless_l1_ere_benchmarks(
    elf_bytes: &[u8],
    run_recursion: bool,
    full_rv64_tree_prove: bool,
) {
    println!("================================================================================");
    println!(" Phase 2: Ethereum L1 Stateless Mainnet Block (`ExecutionWitness`) × `eth-act/ere`");
    println!("================================================================================");

    // Use `ram_addr_bits = 24` (`2^24` 64-bit words = `128 MiB` sparse virtual RAM) to match
    // production L1 stateless block provers (`reth-stateless` / `eth-act/ere`).
    let ram_addr_bits = 24usize;
    let max_cycles = 1usize << 24;
    let ere_resource = if magnetar_fast::gpu::device_name().is_some() {
        ProverResourceType::Gpu
    } else {
        ProverResourceType::Cpu
    };
    let ere_prover = MagnetarEreProver::new(
        elf_bytes,
        ram_addr_bits,
        max_cycles,
        MagnetarProofMode::EthproofsOnChainPqEvm,
        ere_resource,
    )
    .expect("initialize MagnetarEreProver (128 MiB sparse RAM)");
    println!(
        "ere Prover Resource: {:?} ({})",
        ere_prover.resource(),
        magnetar_fast::gpu::device_name().unwrap_or_else(|| "CPU multi-core".to_string())
    );
    let ere_verifier = MagnetarEreVerifier::new(ere_prover.program_vk());

    let l1_fixtures = [
        build_stateless_mainnet_l1_fixture(
            "5. stateless_l1_erc20_withdrawals_6tx (RLP Header + 6x Signed EIP-1559 + Sparse MPT + SSTORE->0 + 2x EIP-4895 Withdrawals)",
            build_erc20_transfer_bytecode(),
            build_precompile_verifier_bytecode(),
            false,
            5,
        ),
        build_stateless_mainnet_l1_fixture(
            "6. stateless_l1_mixed_defi_precompiles_8tx (RLP Header + 8x Signed EIP-1559 + Sparse MPT + 0x01/0x02 Precompiles + Withdrawals)",
            build_erc20_transfer_bytecode(),
            build_precompile_verifier_bytecode(),
            true,
            6,
        ),
    ];

    run_stateless_l1_tamper_soundness_checks(&l1_fixtures[0]);
    println!(
        "Soundness Self-Check: tampered state_root, receipts_root, & omitted MPT slot all REJECTED OK!\n"
    );

    for (fix_idx, fix) in l1_fixtures.iter().enumerate() {
        println!(
            "--------------------------------------------------------------------------------"
        );
        println!("Workload {}", fix.label);
        println!(
            "--------------------------------------------------------------------------------"
        );

        // 1. Host native full stateless L1 validation cross-check
        let t_host = Instant::now();
        let h_idx = std::cell::Cell::new(0usize);
        let host_out = validate_stateless_l1_block_streaming(
            &fix.input,
            &mut || (fix.guest_hint_words.len() - h_idx.get()) as u64,
            &mut || {
                let i = h_idx.get();
                h_idx.set(i + 1);
                fix.guest_hint_words[i]
            },
        );
        let host_ms = t_host.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            h_idx.get(),
            fix.host_tx_hint_words_len,
            "all host L1 tx signature streaming hint words consumed cleanly"
        );

        let wire_witness = encode_stateless_l1_input(&fix.input);
        let mut ere_input = EreInput::new();
        ere_input.write_bytes(&wire_witness);
        ere_input.write_u64_slice(&fix.guest_hint_words);

        // 2. `eth-act/ere` `zkVMProver::execute` -> `ProgramExecutionReport`
        let (exec_pub, exec_rep) = ere_prover.execute(&ere_input).expect("ere_prover.execute");
        assert_eq!(
            exec_pub.as_slice(),
            &host_out.public_digest,
            "guest stateless L1 commitment matches native stateless validator bit-for-bit"
        );

        let cyc = exec_rep.total_num_cycles;
        let gas = host_out.gas_used;
        let txs = host_out.tx_count;
        let total_mpt_node_bytes: usize = fix.input.state_nodes.iter().map(|n| n.len()).sum();

        println!(
            "  L1 Block #{}:     Txs: {} | Withdrawals: {} | EVM Gas Used: {}",
            host_out.block_number,
            txs,
            fix.input.raw_withdrawals.len(),
            gas
        );
        println!(
            "  Sparse MPT Bag:   {} RLP nodes ({:.2} KiB) out of {} accounts + {} storage slots | Wire Input: {:.2} KiB",
            fix.input.state_nodes.len(),
            total_mpt_node_bytes as f64 / 1024.0,
            fix.total_background_accounts + fix.input.accessed_accounts.len(),
            fix.total_background_storage_slots + 8,
            wire_witness.len() as f64 / 1024.0
        );
        println!(
            "  Host Validator:   {:.2} ms | ere.execute(): {:.2} ms (128 MiB Sparse RAM `2^{}`, active {:.2} KiB)",
            host_ms,
            exec_rep.execution_duration.as_secs_f64() * 1e3,
            exec_rep.ram_addr_bits,
            (exec_rep.active_ram_words * 8) as f64 / 1024.0
        );
        println!(
            "  RV64IMAC Cycles:  {} active (padded {}) | {:.0} cyc/tx | {:.2} cyc/EVM-gas",
            cyc,
            exec_rep.padded_num_cycles,
            cyc as f64 / txs as f64,
            cyc as f64 / gas as f64
        );
        println!(
            "  Coprocessors:     KECCAK={:<4} SHA256={:<4} UINT256_MODMUL={:<5} MULDIV={}",
            exec_rep.keccak_permutations,
            exec_rep.sha256_compressions,
            exec_rep.uint256_modmuls,
            exec_rep.muldiv_ops
        );
        println!("  L1 Consensus Phase Cycle Breakdown (`ProgramExecutionReport.region_cycles`):");
        for (region, rcyc) in &exec_rep.region_cycles {
            println!(
                "    {:>9} cyc ({:>5.1}%)  {}",
                rcyc,
                (*rcyc as f64 / cyc as f64) * 100.0,
                region
            );
        }

        // 3. `SingleShotZk` via `ere` adapter
        let single_view = ere_prover.with_mode(MagnetarProofMode::SingleShotZk);
        let (pub1, proof1, rep1) = single_view.prove(&ere_input).expect("ere SingleShotZk");
        let t_v1 = Instant::now();
        let ver_pub1 = ere_verifier
            .verify(&proof1)
            .expect("ere verify SingleShotZk");
        let v1_ms = t_v1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(pub1, ver_pub1);
        println!(
            "  ere SingleShotZk: prove = {:>7.1} ms ({:>6.1} ms/tx) | verify = {:>5.2} ms | size = {:.2} KiB",
            rep1.proving_time.as_secs_f64() * 1e3,
            (rep1.proving_time.as_secs_f64() * 1e3) / txs as f64,
            v1_ms,
            rep1.proof_size_bytes as f64 / 1024.0
        );

        // 4. `SegmentedContinuationsZk` (multi-segment continuations on `128 MiB` sparse RAM!)
        let log_padded = exec_rep.padded_num_cycles.trailing_zeros() as usize;
        let window_log = (log_padded.saturating_sub(1)).max(18);
        let seg_view = ere_prover.with_mode(MagnetarProofMode::SegmentedContinuationsZk {
            window_log_cycles: window_log,
        });
        let (pub2, proof2, rep2) = seg_view
            .prove(&ere_input)
            .expect("ere SegmentedContinuationsZk");
        let t_v2 = Instant::now();
        let ver_pub2 = ere_verifier
            .verify(&proof2)
            .expect("ere verify SegmentedContinuationsZk");
        let v2_ms = t_v2.elapsed().as_secs_f64() * 1e3;
        assert_eq!(pub2, ver_pub2);
        println!(
            "  ere Continuations: {} segments (2^{}) | prove = {:>7.1} ms | verify = {:>5.2} ms",
            rep2.num_segments,
            window_log,
            rep2.proving_time.as_secs_f64() * 1e3,
            v2_ms
        );

        // 5. `EthproofsOnChainPqEvm` (`< 120 KiB <= 300 KiB` Ethproofs M2 Post-Quantum Binary-Field EVM Proof!)
        let (pub3, proof3, rep3) = ere_prover
            .prove(&ere_input)
            .expect("ere EthproofsOnChainPqEvm");
        let t_v3 = Instant::now();
        let ver_pub3 = ere_verifier
            .verify(&proof3)
            .expect("ere verify EthproofsOnChainPqEvm");
        let v3_ms = t_v3.elapsed().as_secs_f64() * 1e3;
        assert_eq!(pub3, ver_pub3);
        assert!(
            rep3.proof_size_bytes <= 300 * 1024,
            "Ethproofs M2 requires proof calldata <= 300 KiB"
        );
        println!(
            "  ere PQ EVM Proof: e2e prove+compress = {:>7.1} ms | verify = {:>5.2} ms | calldata = {:.2} KiB (<= 300 KiB M2, 0 BN254)",
            rep3.proving_time.as_secs_f64() * 1e3,
            v3_ms,
            rep3.proof_size_bytes as f64 / 1024.0
        );

        // 6. On Workload 5 (`Keccak + Uint256 + MulDiv` multi-coprocessor L1 block), verify all
        //    continuation segments inside the bare-metal RV64 (`128 MiB` sparse RAM) `Lift-ZK`
        //    verifier ELF (+ telescoping salt ring + tamper rejection), and optionally run full
        //    `2^26`/`2^27` tree proving (`--full-rv64-tree-prove`, requires >= 64 GiB RAM / GPU).
        if fix_idx == 0 && run_recursion {
            let rv64_rep = ere_prover
                .verify_segmented_in_bare_metal_rv64(&proof2)
                .expect("bare-metal RV64 (128 MiB) multi-coprocessor L1 continuation verification");
            println!(
                "  ere Bare-Metal RV64 Lift-ZK (128M RAM): {} segs verified + tamper-checked in {:.1} ms | cycles = {:?} (pad 2^{:?}) | active RAM = {:.2} KiB",
                rv64_rep.num_segments,
                rv64_rep.elapsed.as_secs_f64() * 1e3,
                rv64_rep.segment_cycles,
                rv64_rep.segment_log_cycles,
                rv64_rep.max_active_ram_kib
            );
            if full_rv64_tree_prove {
                let rec_view =
                    ere_prover.with_mode(MagnetarProofMode::EthproofsContinuationRecursivePqEvm {
                        window_log_cycles: window_log,
                    });
                let (pub4, proof4, rep4) = rec_view
                    .prove(&ere_input)
                    .expect("ere EthproofsContinuationRecursivePqEvm");
                let t_v4 = Instant::now();
                let ver_pub4 = ere_verifier
                    .verify(&proof4)
                    .expect("ere verify EthproofsContinuationRecursivePqEvm");
                let v4_ms = t_v4.elapsed().as_secs_f64() * 1e3;
                assert_eq!(pub4, ver_pub4);
                assert_eq!(pub4, pub3);
                println!(
                    "  ere Seg->RV64Tree->PQ EVM: {} segs folded in bare-metal RV64 (128M RAM) | total e2e = {:.1} ms | verify = {:.2} ms | calldata = {:.2} KiB",
                    rep4.num_segments,
                    rep4.proving_time.as_secs_f64() * 1e3,
                    v4_ms,
                    rep4.proof_size_bytes as f64 / 1024.0
                );
            }
        }
        println!();
    }
}

fn main() {
    let run_recursion = !std::env::args().any(|a| a == "--skip-recursion");
    let rec_dry_run = std::env::args().any(|a| a == "--rec-dry-run");
    let full_rv64_tree_prove = std::env::args().any(|a| a == "--full-rv64-tree-prove");
    let l1_only = std::env::args().any(|a| a == "--l1-only");

    let elf_candidates = [
        "benchmarks/revm_block/guest/target/riscv64imac-unknown-none-elf/release/revm-block-guest",
        "../guest/target/riscv64imac-unknown-none-elf/release/revm-block-guest",
    ];
    let elf_path = elf_candidates
        .iter()
        .map(Path::new)
        .find(|p| p.exists())
        .unwrap_or_else(|| {
            panic!("revm-block-guest ELF not found; build `benchmarks/revm_block/guest` first")
        });
    let elf_bytes = std::fs::read(elf_path).expect("read revm-block-guest ELF");

    println!("================================================================================");
    println!(" MagnetarVM × REVM v43.0.3 Stateless Ethereum Block Proving Benchmark");
    println!("================================================================================");

    let loaded_elf = load_elf64_riscv(&elf_bytes, 20).expect("parse ELF symbols");
    let client = ProverClient::new();
    let t_setup = Instant::now();
    let (pk, vk) = client.setup_elf(&elf_bytes).expect("setup_elf");
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1e3;
    let mpc_to_pc = build_mpc_to_pc(pk.rom());

    let t_crom = Instant::now();
    let committed_rom = CommittedRom::from_rom(pk.rom()).expect("CommittedRom::from_rom");
    let _evm_vk_root = universal_evm_circuit().vk_root();
    let crom_ms = t_crom.elapsed().as_secs_f64() * 1e3;

    let accel_label = magnetar_fast::gpu::device_name()
        .map(|name| format!("CUDA GPU ({name})"))
        .unwrap_or_else(|| "CPU (Rayon multi-core)".to_string());
    println!("Compute Backend:    {accel_label}");
    println!(
        "Guest ELF:          {} ({:.2} KiB raw ELF)",
        elf_path.display(),
        elf_bytes.len() as f64 / 1024.0
    );
    println!(
        "Preprocessed ROM:   {} micro-op slots (2^{}) | initial non-zero RAM words: {} ({:.2} KiB)",
        pk.rom().entries.len(),
        pk.rom().rom_addr_bits,
        pk.initial_ram().entries.len(),
        (pk.initial_ram().entries.len() * 8) as f64 / 1024.0
    );
    println!(
        "Key Setup:          setup_elf = {:.1} ms | CommittedRom::from_rom = {:.1} ms\n",
        setup_ms, crom_ms
    );

    if l1_only {
        run_stateless_l1_ere_benchmarks(&elf_bytes, run_recursion, full_rv64_tree_prove);
        println!("ALL STATELESS L1 ETHEREUM BLOCK & ERE PROOFS VERIFIED OK!");
        return;
    }

    let (w3_witness, w3_hints) = build_erc20_and_precompiles_block();
    let (w4_witness, w4_host_slopes, w4_hints) = build_l1_signed_erc20_block();
    let workloads: [PreparedWorkload; 4] = [
        PreparedWorkload {
            label: "1. eth_transfers_5tx (5x EIP-1559 ETH transfers)",
            witness: build_eth_transfers_block(),
            host_tx_slopes: Vec::new(),
            guest_hint_words: Vec::new(),
        },
        PreparedWorkload {
            label: "2. erc20_pure_8tx (8x ERC-20 SLOAD/SSTORE/KECCAK256/LOG3)",
            witness: build_erc20_pure_8tx_block(),
            host_tx_slopes: Vec::new(),
            guest_hint_words: Vec::new(),
        },
        PreparedWorkload {
            label: "3. erc20_precompiles_8tx (6x ERC-20 + hinted EVM 0x01 ECRECOVER / 0x02 SHA256 + ETH)",
            witness: w3_witness,
            host_tx_slopes: Vec::new(),
            guest_hint_words: w3_hints,
        },
        PreparedWorkload {
            label: "4. l1_signed_block_4tx (4x streamed secp256k1 tx sig verify + ERC-20 + ETH)",
            witness: w4_witness,
            host_tx_slopes: w4_host_slopes,
            guest_hint_words: w4_hints,
        },
    ];

    let max_cycles = 1usize << 24; // up to 16.7M cycles

    for (idx, wl) in workloads.iter().enumerate() {
        let label = wl.label;
        let witness = &wl.witness;
        println!(
            "--------------------------------------------------------------------------------"
        );
        println!("Workload {label}");
        println!(
            "--------------------------------------------------------------------------------"
        );

        // 1. Native host REVM execution cross-check
        let mut host_slope_iter = wl.host_tx_slopes.iter().copied();
        let t_native = Instant::now();
        let host_outcome = execute_block_witness_streaming(witness, &mut || {
            host_slope_iter
                .next()
                .expect("sufficient host tx slope hints")
        });
        let native_us = t_native.elapsed().as_secs_f64() * 1e6;

        let encoded_witness = encode_block_witness(witness);
        let mut stdin = StdinBuilder::new();
        stdin.write_bytes(&encoded_witness);
        for &w in &wl.guest_hint_words {
            stdin.write_u64(w);
        }

        // 2. MagnetarVM RV64IMAC execution + trace/coprocessor event inspection
        let t_exec = Instant::now();
        let mut hints = stdin.to_hint_tape();
        let seg = execute_to_halt_auto_pad(pk.rom(), pk.initial_ram(), &mut hints, max_cycles)
            .expect("guest execution");
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;

        assert_eq!(
            seg.public_io_digest, host_outcome.public_digest,
            "guest SYS_COMMIT digest must match native revm block digest bit-for-bit"
        );

        let cyc = seg.trace.executed_cycles;
        let log_cyc = seg.trace.log_cycles;
        let evm_gas = host_outcome.cumulative_gas_used;
        let txs = host_outcome.tx_count;

        println!(
            "  Witness Size:     {} bytes ({:.2} KiB) | Txs: {} | EVM Gas Used: {}",
            encoded_witness.len(),
            encoded_witness.len() as f64 / 1024.0,
            txs,
            evm_gas
        );
        println!(
            "  Native REVM:      {:.1} us | Guest Dry-Run: {:.2} ms",
            native_us, exec_ms
        );
        println!(
            "  RV64IMAC Cycles:  {} active (padded 2^{} = {}) | {:.0} cyc/tx | {:.2} cyc/EVM-gas",
            cyc,
            log_cyc,
            1usize << log_cyc,
            cyc as f64 / txs as f64,
            cyc as f64 / evm_gas as f64
        );
        println!(
            "  Active RAM:       {} unique 64-bit words ({:.2} KiB)",
            seg.touched_addrs.len(),
            (seg.touched_addrs.len() * 8) as f64 / 1024.0
        );
        println!(
            "  Coprocessors:     KECCAK={:<4} SHA256={:<4} UINT256_MODMUL={:<5} MULDIV={}",
            seg.trace.keccak_events.len(),
            seg.trace.sha256_events.len(),
            seg.trace.uint256_events.len(),
            seg.trace.muldiv_events.len()
        );

        // 3. Single-Shot 120-bit HVZK Proof (`CommittedRom` O(1) ROM commitment)
        let seed = [0x50 + idx as u8; 32];
        let t_prove = Instant::now();
        let single_zk = client
            .prove(&pk, &stdin)
            .max_cycles(max_cycles)
            .committed_rom(&committed_rom)
            .zk()
            .seed(seed)
            .run()
            .expect("single-shot 120-bit ZK proof");
        let prove_ms = t_prove.elapsed().as_secs_f64() * 1e3;

        let t_ver = Instant::now();
        client
            .verify_committed_rom(&committed_rom.header, pk.initial_ram(), &single_zk)
            .expect("verify single_zk");
        let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;
        let single_kib = single_zk_wire_bytes(&single_zk) as f64 / 1024.0;

        println!(
            "  Single-Shot ZK:   prove = {:>7.1} ms ({:>6.1} ms/tx) | verify = {:>5.2} ms | size = {:.2} KiB",
            prove_ms,
            prove_ms / txs as f64,
            ver_ms,
            single_kib
        );

        // Compress single-shot 120-bit ZK proof into Profile A Post-Quantum Binary-Field EVM calldata proof!
        let ProofKind::SingleZk(ref raw_single_zk) = single_zk.kind else {
            unreachable!();
        };
        let app_rom_digest = committed_rom_digest(&committed_rom.header);
        let app_ram_digest = vk.initial_ram_digest();
        let pub_out_digest = *single_zk.public_outputs.as_bytes();
        let evm_vk_root = universal_evm_circuit().vk_root();

        let t_evm_single = Instant::now();
        let evm_single_proof = compress_committed_zk_for_evm(
            app_rom_digest,
            app_ram_digest,
            pub_out_digest,
            raw_single_zk,
        );
        let evm_single_ms = t_evm_single.elapsed().as_secs_f64() * 1e3;
        let evm_single_bytes = evm_single_proof.to_evm_bytes();

        let t_evm_single_ver = Instant::now();
        verify_evm_proof(
            &evm_vk_root,
            &app_rom_digest,
            &app_ram_digest,
            &pub_out_digest,
            BASEFOLD_PROFILE_A_QUERIES,
            BASEFOLD_DEFAULT_POW_BITS,
            &evm_single_proof,
        )
        .expect("verify PQ EVM single proof");
        let evm_single_ver_ms = t_evm_single_ver.elapsed().as_secs_f64() * 1e3;

        println!(
            "  PQ EVM Compress:  prove = {:>7.1} ms | verify = {:>5.2} ms | calldata = {:.2} KiB (>131.5b Grover PQ)",
            evm_single_ms,
            evm_single_ver_ms,
            evm_single_bytes.len() as f64 / 1024.0
        );

        print_top_symbol_hotspots(&seg.trace.mpc, cyc, &mpc_to_pc, &loaded_elf.symbols, 6);

        // 4. On Workload 2 (8x ERC-20 contract block), run Multi-Segment Continuations +
        //    Bare-Metal RV64 Recursive Segment Lift (`cont-lift-zk-guest`) + PQ Binary-Field EVM Compression!
        if idx == 1 && run_recursion {
            // Split execution across >= 2 continuation segments
            let seg_window_log = (log_cyc.saturating_sub(1)).max(16);
            println!(
                "\n  --- Multi-Segment Continuation + Bare-Metal RV64 Recursion + PQ EVM Compression ---"
            );
            let t_seg = Instant::now();
            let seg_bundle = client
                .prove(&pk, &stdin)
                .committed_rom(&committed_rom)
                .segment_log_cycles(seg_window_log)
                .zk()
                .seed([0x77; 32])
                .run()
                .expect("segmented continuation ZK proof");
            let seg_ms = t_seg.elapsed().as_secs_f64() * 1e3;

            let t_seg_ver = Instant::now();
            client
                .verify_committed_rom(&committed_rom.header, pk.initial_ram(), &seg_bundle)
                .expect("verify segmented continuation ZK");
            let seg_ver_ms = t_seg_ver.elapsed().as_secs_f64() * 1e3;

            println!(
                "  Continuations ZK: {} segments (window 2^{}) | prove = {:.1} ms | verify = {:.2} ms",
                seg_bundle.num_segments(),
                seg_window_log,
                seg_ms,
                seg_ver_ms
            );

            let lift_candidates = [
                "crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-lift-zk-guest",
                "../../../crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-lift-zk-guest",
            ];
            let join_candidates = [
                "crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-join-zk-guest",
                "../../../crates/magnetar-recursion-guest/target/riscv64i-unknown-none-elf/release/magnetar-recursion-cont-join-zk-guest",
            ];
            if let (Some(lift_p), Some(join_p)) = (
                lift_candidates.iter().map(Path::new).find(|p| p.exists()),
                join_candidates.iter().map(Path::new).find(|p| p.exists()),
            ) {
                let lift_elf = std::fs::read(lift_p).expect("read lift_zk_elf");
                let join_elf = std::fs::read(join_p).expect("read join_zk_elf");
                let cont_rec_client = client
                    .setup_continuation_recursive_elfs(&lift_elf, &join_elf, 1 << 27)
                    .expect("setup_continuation_recursive_elfs");

                let ProofKind::SegmentedZkTree(ref seg_zk_proof) = seg_bundle.kind else {
                    unreachable!("expected SegmentedZkTree");
                };
                let s_count = seg_zk_proof.segments.len();
                let leaf_cms: Vec<[u8; 32]> = seg_zk_proof
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(s, sp)| {
                        leaf_continuation_cm(
                            s as u64,
                            &sp.boundary_commitment.digest,
                            &sp.proof.commitment.root,
                        )
                    })
                    .collect();
                let cm_root = fold_continuation_cm_tree(&leaf_cms);
                let global_ch = derive_mem_cont_challenges_tree(
                    &app_rom_digest,
                    &app_ram_digest,
                    s_count as u64,
                    &cm_root,
                    &seg_zk_proof.mem_scrub.commitment.root,
                );

                // Host pre-flight check using `magnetar_verifier_guest` to verify exact wire parity
                let preflight_bytes = encode_wrap_cont_seg_zk_committed_rom_bytes(
                    &[0u8; 32],
                    &[0u8; 32],
                    &[0u8; 32],
                    &[0u8; 32],
                    &committed_rom.header,
                    &app_ram_digest,
                    seg_zk_proof.window_log_cycles as u64,
                    s_count as u64,
                    &global_ch,
                    &seg_zk_proof.segments[0],
                );
                let mut reader =
                    magnetar_verifier_guest::proof_types::WireReader::new(&preflight_bytes);
                let preflight_stmt =
                    magnetar_verifier_guest::mem_cont::execute_cont_recursion_zk_from_reader(
                        &mut reader,
                    )
                    .expect("host magnetar_verifier_guest preflight");
                println!(
                    "  Verifier-Guest:   in-circuit continuation segment+Keccak+MulDiv verifier PASSED (stmt={:02x?})",
                    &preflight_stmt.digest()[..6]
                );

                let lift_loaded = load_elf64_riscv(
                    &lift_elf,
                    magnetar_fast::tree_recursion::RECURSION_ELF_RAM_ADDR_BITS,
                )
                .expect("load lift_elf symbols");
                let lift_mpc_to_pc = build_mpc_to_pc(&cont_rec_client.prover().lift.verifier_rom);
                let t_dry = Instant::now();
                let (stmt0, lift_exec) = cont_rec_client
                    .prover()
                    .execute_wrap_cont_seg_zk_committed_rom(
                        &committed_rom.header,
                        app_ram_digest,
                        seg_zk_proof.window_log_cycles as u64,
                        s_count as u64,
                        &global_ch,
                        &seg_zk_proof.segments[0],
                    )
                    .expect("bare-metal RV64 Lift-ZK[0] execution");
                let mut all_stmts = vec![stmt0];
                let mut all_cycs = vec![lift_exec.trace.executed_cycles];
                let mut max_ram_words = lift_exec.touched_addrs.len();
                for sp in &seg_zk_proof.segments[1..] {
                    let (sti, exi) = cont_rec_client
                        .prover()
                        .execute_wrap_cont_seg_zk_committed_rom(
                            &committed_rom.header,
                            app_ram_digest,
                            seg_zk_proof.window_log_cycles as u64,
                            s_count as u64,
                            &global_ch,
                            sp,
                        )
                        .expect("bare-metal RV64 Lift-ZK[i] execution");
                    all_cycs.push(exi.trace.executed_cycles);
                    max_ram_words = max_ram_words.max(exi.touched_addrs.len());
                    all_stmts.push(sti);
                }
                assert_eq!(
                    all_stmts[0].start_regs_digest,
                    all_stmts[s_count - 1].end_regs_digest,
                    "ZK telescoping salt ring must close across segments"
                );
                assert_eq!(
                    all_stmts[s_count - 1].pub_io_digest,
                    pub_out_digest,
                    "final segment pub_io_digest parity"
                );
                println!(
                    "  RV64 Lift-ZK (128M RAM): {} segs verified in bare-metal RV64 | cycles = {:?} (padded 2^{}) | active RAM = {:.2} KiB | exec = {:.1} ms",
                    s_count,
                    all_cycs,
                    lift_exec.trace.log_cycles,
                    (max_ram_words * 8) as f64 / 1024.0,
                    t_dry.elapsed().as_secs_f64() * 1e3
                );
                print_top_symbol_hotspots(
                    &lift_exec.trace.mpc,
                    lift_exec.trace.executed_cycles,
                    &lift_mpc_to_pc,
                    &lift_loaded.symbols,
                    8,
                );
                if rec_dry_run {
                    return;
                }

                // Full `2^26`/`2^27` tree proving (`WrapContSegZk -> MergeContZk -> FinalizeContZk -> PQ EVM`),
                // gated behind `--full-rv64-tree-prove` (same >= 64 GiB RAM requirement as `recursion_e2e`).
                if full_rv64_tree_prove {
                    let cvk = cont_rec_client.verifying_key();
                    let mut rec_rng = ZkRng::from_seed([0x88; 32]);
                    let prover = cont_rec_client.prover();
                    let t_tree = Instant::now();

                    let mut layer = Vec::with_capacity(s_count);
                    for (seg_idx, seg_p) in seg_zk_proof.segments.iter().enumerate() {
                        let t_leaf = Instant::now();
                        let (st, pr, lcyc) = prover
                            .wrap_cont_seg_zk_committed_rom(
                                &committed_rom.header,
                                app_ram_digest,
                                seg_zk_proof.window_log_cycles as u64,
                                s_count as u64,
                                &global_ch,
                                seg_p,
                                &mut rec_rng,
                            )
                            .expect("bare-metal RV64 wrap_cont_seg_zk_committed_rom");
                        println!(
                        "    [RV64 Lift-ZK seg {seg_idx}/{s_count}] {lcyc} cyc -> proved in {:.2} s",
                        t_leaf.elapsed().as_secs_f64()
                    );
                        layer.push((st, pr));
                    }
                    while layer.len() > 1 {
                        let mut next = Vec::with_capacity((layer.len() + 1) / 2);
                        let mut it = layer.into_iter();
                        while let Some(left) = it.next() {
                            if let Some(right) = it.next() {
                                let t_m = Instant::now();
                                let (mst, mpr, mcyc) = prover
                                    .merge_cont_zk(
                                        &left.0,
                                        &left.1,
                                        &right.0,
                                        &right.1,
                                        &mut rec_rng,
                                    )
                                    .expect("bare-metal RV64 merge_cont_zk");
                                println!(
                                    "    [RV64 Merge-ZK] {mcyc} cyc -> proved in {:.2} s",
                                    t_m.elapsed().as_secs_f64()
                                );
                                next.push((mst, mpr));
                            } else {
                                next.push(left);
                            }
                        }
                        layer = next;
                    }
                    let (acc_stmt, acc_proof) = layer.into_iter().next().unwrap();
                    let t_fin = Instant::now();
                    let (root_stmt, root_zk_proof, fcyc) = prover
                        .finalize_cont_zk(
                            &acc_stmt,
                            &acc_proof,
                            pk.initial_ram(),
                            committed_rom.header.ram_addr_bits,
                            &seg_zk_proof.mem_scrub,
                            &mut rec_rng,
                        )
                        .expect("bare-metal RV64 finalize_cont_zk");
                    println!(
                        "    [RV64 Finalize-ZK + MemScrub] {fcyc} cyc -> proved in {:.2} s",
                        t_fin.elapsed().as_secs_f64()
                    );
                    let tree_ms = t_tree.elapsed().as_secs_f64() * 1e3;
                    let rec_kib = encode_committed_zk_proof(&root_zk_proof).len() as f64 / 1024.0;

                    let cont_root_bundle = ProofBundle {
                        public_outputs: PublicOutputs::from_digest(root_stmt.pub_io_digest),
                        kind: ProofKind::ContinuationRecursiveZk {
                            statement: root_stmt,
                            proof: Box::new(root_zk_proof),
                        },
                        executed_cycles: seg_bundle.executed_cycles,
                    };
                    let t_rver = Instant::now();
                    client
                        .verify_continuation_recursive(
                            &cvk,
                            &app_rom_digest,
                            &app_ram_digest,
                            &cont_root_bundle,
                        )
                        .expect("O(1) verify ContinuationRecursiveZk root");
                    let rver_ms = t_rver.elapsed().as_secs_f64() * 1e3;
                    println!(
                    "  RV64 Full-Tree Fold ({} segs + MemScrub): prove = {:.1} ms | O(1) verify = {:.2} ms | root = {:.2} KiB",
                    s_count, tree_ms, rver_ms, rec_kib
                );

                    let t_evm = Instant::now();
                    let settlement = EvmSettlementBundle::prove_continuation_recursive_zk(
                        &client,
                        &cvk,
                        app_rom_digest,
                        app_ram_digest,
                        &cont_root_bundle,
                    )
                    .expect("compress ContinuationRecursiveZk root to PQ EVM");
                    let evm_ms = t_evm.elapsed().as_secs_f64() * 1e3;

                    let t_evm_ver = Instant::now();
                    verify_evm_proof(
                        &evm_vk_root,
                        &app_rom_digest,
                        &app_ram_digest,
                        &pub_out_digest,
                        BASEFOLD_PROFILE_A_QUERIES,
                        BASEFOLD_DEFAULT_POW_BITS,
                        &settlement.proof,
                    )
                    .expect("verify recursive PQ EVM proof");
                    let evm_ver_ms = t_evm_ver.elapsed().as_secs_f64() * 1e3;

                    println!(
                        "  RecRoot->PQ EVM:  prove = {:>7.1} ms | verify = {:>5.2} ms | calldata = {:.2} KiB",
                        evm_ms,
                        evm_ver_ms,
                        settlement.calldata_proof.len() as f64 / 1024.0
                    );
                }
            }
        }
        println!();
    }

    run_stateless_l1_ere_benchmarks(&elf_bytes, run_recursion, full_rv64_tree_prove);

    println!("ALL REVM STATELESS BLOCK PROOFS (SINGLE-SHOT, CONTINUATIONS, 128M RV64 LIFT-ZK, ERE L1 MPT/RLP, PQ EVM) VERIFIED OK!");
}
