//! Full `#![no_std]` Ethereum L1 Stateless Mainnet Block Validator (`reth-stateless` / `eth-act/ere`
//! execution witness specification).
//!
//! Cryptographically verifies an entire Ethereum L1 Prague/Cancun block inside MagnetarVM:
//! 1. **Parent & Current Block Header RLP Verification**:
//!    - Decodes canonical RLP `parent_header_rlp` & `header_rlp`,
//!    - Verifies `keccak256(parent_header_rlp) == header.parent_hash`, `header.number == parent.number + 1`,
//!      `header.timestamp > parent.timestamp`, and derives `block_hash = keccak256(header_rlp)`.
//! 2. **Raw EIP-2718 (`0x02` EIP-1559) Signed Transaction RLP + `transactions_root` + `ecrecover`**:
//!    - Verifies `ordered_trie_root(raw_txs) == header.transactions_root`,
//!    - Decodes each raw EIP-1559 signed transaction envelope, enforces `chain_id`, EIP-2 low-`s`,
//!      recomputes canonical signing digest `keccak256(0x02 || rlp(unsigned_fields))`, and recovers
//!      `caller` via stream-hinted `secp256k1` `ecrecover` (`SYS_UINT256_MODMUL` + `SYS_KECCAK_PERMUTE`).
//! 3. **Pre-State Sparse Merkle Patricia Trie (`ExecutionWitness`) Verification**:
//!    - Authenticates all `state_nodes` by `keccak256(node_rlp)`,
//!    - Verifies every accessed account (`TrieAccount` RLP) & bytecode (`keccak256(code) == code_hash`)
//!      and every accessed storage slot (`keccak256(slot)` -> `rlp(val)`) against `parent.state_root`
//!      (including authenticated MPT non-inclusion proofs for new accounts and zero slots).
//! 4. **Full `revm v43.0.3` (`SpecId::PRAGUE`) Block Execution + EIP-4895 Withdrawals**:
//!    - Executes all transactions in `revm` (including EIP-2930 access lists),
//!    - Applies EIP-4895 validator withdrawals (`amount_gwei * 10^9` wei) and verifies
//!      `ordered_trie_root(withdrawals) == header.withdrawals_root`,
//!    - Constructs canonical EIP-2718 Receipts + 2048-bit `logs_bloom`, verifying
//!      `gas_used == header.gas_used`, `logs_bloom == header.logs_bloom`, and
//!      `ordered_trie_root(receipts) == header.receipts_root`.
//! 5. **Post-State Sparse MPT Update & `header.state_root` Verification**:
//!    - Updates all modified storage tries (including `SSTORE -> 0` slot deletion & branch collapse)
//!      and the global state trie (including EIP-161 empty-account clearing), asserting
//!      `computed_post_state_root == header.state_root`!

#![allow(dead_code)]

use alloc::vec::Vec;
use magnetar_guest::ec::{from_be_bytes, u256_ge, U256};
use revm::{
    bytecode::Bytecode,
    context::{
        transaction::{AccessList, AccessListItem},
        BlockEnv, CfgEnv, Context, TxEnv,
    },
    context_interface::{result::ExecutionResult, DBErrorMarker},
    database::{AccountState, CacheDB, DatabaseRef},
    primitives::{
        hardfork::SpecId, keccak256, Address, Bytes, TxKind, B256, KECCAK_EMPTY, U256 as AlloyU256,
    },
    state::AccountInfo,
    ExecuteCommitEvm, MainBuilder, MainContext,
};

use crate::{
    block_exec::magnetar_secp256k1_ecrecover_stream_hinted,
    sparse_mpt::{
        bloom_insert, ordered_trie_root, rlp_decode_bytes, rlp_decode_exact_list,
        rlp_decode_fixed, rlp_decode_item, rlp_decode_u128, rlp_decode_u256_be, rlp_decode_u64,
        rlp_encode_bytes_into, rlp_encode_list_payload, rlp_encode_list_payload_into,
        rlp_encode_u128_into, rlp_encode_u64_into, rlp_encode_uint_be_into, trim_be_zeros,
        SparseMpt, TrieAccount, WitnessNodeStore, EMPTY_ROOT_HASH,
    },
};

pub const STATELESS_L1_COMMIT_DOMAIN: &[u8] = b"magnetar-eth-l1-stateless-v1";
pub const STATELESS_L1_WIRE_MAGIC: [u8; 8] = *b"MGL1WIT1";

/// Soundness-enforcing backing store for `CacheDB<VerifiedWitnessExtDb>`:
/// - Returns `Ok(None)` ONLY for addresses cryptographically proven non-existent in `parent.state_root`.
/// - Traps (`panic!`) on ANY unproven account, unproven storage slot of an existing account, or
///   unproven `BLOCKHASH` query (preventing `EmptyDB` silent-zero witness-omission attacks!).
#[derive(Clone, Debug)]
pub struct VerifiedWitnessExtDb {
    proven_non_existent_addrs: Vec<Address>,
    parent_number: u64,
    parent_hash: B256,
}

#[derive(Clone, Copy, Debug)]
pub struct WitnessTrapError(&'static str);

impl core::fmt::Display for WitnessTrapError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}

impl core::error::Error for WitnessTrapError {}
impl DBErrorMarker for WitnessTrapError {}

impl DatabaseRef for VerifiedWitnessExtDb {
    type Error = WitnessTrapError;

    fn basic_ref(&self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        if self.proven_non_existent_addrs.binary_search(&address).is_ok() {
            Ok(None)
        } else {
            panic!("unsound ExecutionWitness: revm accessed unproven account {address:?}");
        }
    }

    fn code_by_hash_ref(&self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        panic!("unsound ExecutionWitness: revm queried unproven code_hash {code_hash:?}");
    }

    fn storage_ref(&self, address: Address, index: AlloyU256) -> Result<AlloyU256, Self::Error> {
        panic!(
            "unsound ExecutionWitness: revm accessed unproven storage slot ({address:?}, {index:?})"
        );
    }

    fn block_hash_ref(&self, number: u64) -> Result<B256, Self::Error> {
        if number == self.parent_number {
            Ok(self.parent_hash)
        } else {
            panic!("unsound ExecutionWitness: revm queried unproven BLOCKHASH({number})");
        }
    }
}

pub type VerifiedWitnessDb = CacheDB<VerifiedWitnessExtDb>;

/// `keccak256([0xc0])` — canonical post-Merge Ethereum `ommers_hash`.
pub const EMPTY_OMMER_ROOT_HASH: [u8; 32] = [
    0x1d, 0xcc, 0x4d, 0xe8, 0xde, 0xc7, 0x5d, 0x7a, 0xab, 0x85, 0xb5, 0x67, 0xb6, 0xcc, 0xd4, 0x1a,
    0xd3, 0x12, 0x45, 0x1b, 0x94, 0x8a, 0x74, 0x13, 0xf0, 0xa1, 0x42, 0xfd, 0x40, 0xd4, 0x93, 0x47,
];

const SECP256K1_HALF_N: U256 = [
    0xDFE9_2F46_681B_20A0,
    0x5D57_6E73_57A4_501D,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

// ============================================================================
// Canonical Ethereum L1 Block Header (Cancun / Prague RLP)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L1BlockHeader {
    pub parent_hash: [u8; 32],
    pub ommers_hash: [u8; 32],
    pub beneficiary: [u8; 20],
    pub state_root: [u8; 32],
    pub transactions_root: [u8; 32],
    pub receipts_root: [u8; 32],
    pub logs_bloom: [u8; 256],
    pub difficulty: u64,
    pub number: u64,
    pub gas_limit: u64,
    pub gas_used: u64,
    pub timestamp: u64,
    pub extra_data: Vec<u8>,
    pub mix_hash: [u8; 32],
    pub nonce: [u8; 8],
    pub base_fee_per_gas: u64,
    pub withdrawals_root: [u8; 32],
    pub blob_gas_used: u64,
    pub excess_blob_gas: u64,
    pub parent_beacon_block_root: [u8; 32],
    pub requests_hash: Option<[u8; 32]>,
}

impl L1BlockHeader {
    pub fn rlp_encode(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(640);
        rlp_encode_bytes_into(&self.parent_hash, &mut p);
        rlp_encode_bytes_into(&self.ommers_hash, &mut p);
        rlp_encode_bytes_into(&self.beneficiary, &mut p);
        rlp_encode_bytes_into(&self.state_root, &mut p);
        rlp_encode_bytes_into(&self.transactions_root, &mut p);
        rlp_encode_bytes_into(&self.receipts_root, &mut p);
        rlp_encode_bytes_into(&self.logs_bloom, &mut p);
        rlp_encode_u64_into(self.difficulty, &mut p);
        rlp_encode_u64_into(self.number, &mut p);
        rlp_encode_u64_into(self.gas_limit, &mut p);
        rlp_encode_u64_into(self.gas_used, &mut p);
        rlp_encode_u64_into(self.timestamp, &mut p);
        rlp_encode_bytes_into(&self.extra_data, &mut p);
        rlp_encode_bytes_into(&self.mix_hash, &mut p);
        rlp_encode_bytes_into(&self.nonce, &mut p);
        rlp_encode_u64_into(self.base_fee_per_gas, &mut p);
        rlp_encode_bytes_into(&self.withdrawals_root, &mut p);
        rlp_encode_u64_into(self.blob_gas_used, &mut p);
        rlp_encode_u64_into(self.excess_blob_gas, &mut p);
        rlp_encode_bytes_into(&self.parent_beacon_block_root, &mut p);
        if let Some(req_hash) = &self.requests_hash {
            rlp_encode_bytes_into(req_hash, &mut p);
        }
        rlp_encode_list_payload(&p)
    }

    pub fn rlp_decode(rlp_bytes: &[u8]) -> Result<Self, &'static str> {
        let mut p = rlp_decode_exact_list(rlp_bytes)?;
        let parent_hash = rlp_decode_fixed::<32>(&mut p)?;
        let ommers_hash = rlp_decode_fixed::<32>(&mut p)?;
        let beneficiary = rlp_decode_fixed::<20>(&mut p)?;
        let state_root = rlp_decode_fixed::<32>(&mut p)?;
        let transactions_root = rlp_decode_fixed::<32>(&mut p)?;
        let receipts_root = rlp_decode_fixed::<32>(&mut p)?;
        let logs_bloom = rlp_decode_fixed::<256>(&mut p)?;
        let difficulty = rlp_decode_u64(&mut p)?;
        let number = rlp_decode_u64(&mut p)?;
        let gas_limit = rlp_decode_u64(&mut p)?;
        let gas_used = rlp_decode_u64(&mut p)?;
        let timestamp = rlp_decode_u64(&mut p)?;
        let extra_data = rlp_decode_bytes(&mut p)?.to_vec();
        if extra_data.len() > 32 {
            return Err("header extra_data exceeds 32 bytes");
        }
        let mix_hash = rlp_decode_fixed::<32>(&mut p)?;
        let nonce = rlp_decode_fixed::<8>(&mut p)?;
        let base_fee_per_gas = rlp_decode_u64(&mut p)?;
        let withdrawals_root = rlp_decode_fixed::<32>(&mut p)?;
        let blob_gas_used = rlp_decode_u64(&mut p)?;
        let excess_blob_gas = rlp_decode_u64(&mut p)?;
        let parent_beacon_block_root = rlp_decode_fixed::<32>(&mut p)?;
        let requests_hash = if !p.is_empty() {
            Some(rlp_decode_fixed::<32>(&mut p)?)
        } else {
            None
        };
        if !p.is_empty() {
            return Err("trailing fields in L1BlockHeader RLP");
        }
        Ok(Self {
            parent_hash,
            ommers_hash,
            beneficiary,
            state_root,
            transactions_root,
            receipts_root,
            logs_bloom,
            difficulty,
            number,
            gas_limit,
            gas_used,
            timestamp,
            extra_data,
            mix_hash,
            nonce,
            base_fee_per_gas,
            withdrawals_root,
            blob_gas_used,
            excess_blob_gas,
            parent_beacon_block_root,
            requests_hash,
        })
    }
}

// ============================================================================
// EIP-4895 Beacon Chain Withdrawal RLP
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L1Withdrawal {
    pub index: u64,
    pub validator_index: u64,
    pub address: [u8; 20],
    /// Withdrawal amount in **Gwei** (`10^9` wei), per EIP-4895.
    pub amount_gwei: u64,
}

impl L1Withdrawal {
    pub fn rlp_encode(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(48);
        rlp_encode_u64_into(self.index, &mut p);
        rlp_encode_u64_into(self.validator_index, &mut p);
        rlp_encode_bytes_into(&self.address, &mut p);
        rlp_encode_u64_into(self.amount_gwei, &mut p);
        rlp_encode_list_payload(&p)
    }

    pub fn rlp_decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut p = rlp_decode_exact_list(bytes)?;
        let index = rlp_decode_u64(&mut p)?;
        let validator_index = rlp_decode_u64(&mut p)?;
        let address = rlp_decode_fixed::<20>(&mut p)?;
        let amount_gwei = rlp_decode_u64(&mut p)?;
        if !p.is_empty() {
            return Err("L1Withdrawal trailing RLP fields");
        }
        Ok(Self {
            index,
            validator_index,
            address,
            amount_gwei,
        })
    }
}

// ============================================================================
// EIP-2718 (`0x02` EIP-1559) Canonical Signed Transaction RLP Codec
// ============================================================================

#[derive(Clone, Debug)]
pub struct Eip1559UnsignedTx {
    pub chain_id: u64,
    pub nonce: u64,
    pub max_priority_fee_per_gas: u128,
    pub max_fee_per_gas: u128,
    pub gas_limit: u64,
    pub to: Option<[u8; 20]>,
    pub value_be: [u8; 32],
    pub data: Vec<u8>,
    pub access_list: Vec<([u8; 20], Vec<[u8; 32]>)>,
}

impl Eip1559UnsignedTx {
    pub fn encode_fields_into(&self, out: &mut Vec<u8>) {
        rlp_encode_u64_into(self.chain_id, out);
        rlp_encode_u64_into(self.nonce, out);
        rlp_encode_u128_into(self.max_priority_fee_per_gas, out);
        rlp_encode_u128_into(self.max_fee_per_gas, out);
        rlp_encode_u64_into(self.gas_limit, out);
        match &self.to {
            Some(addr) => rlp_encode_bytes_into(addr, out),
            None => out.push(0x80),
        }
        rlp_encode_uint_be_into(&self.value_be, out);
        rlp_encode_bytes_into(&self.data, out);

        // EIP-2930 access_list: `[[addr20, [slot32, ...]], ...]`
        let mut al_payload = Vec::new();
        for (addr, slots) in &self.access_list {
            let mut item_payload = Vec::with_capacity(21 + slots.len() * 33);
            rlp_encode_bytes_into(addr, &mut item_payload);
            let mut slots_payload = Vec::with_capacity(slots.len() * 33);
            for s in slots {
                rlp_encode_bytes_into(s, &mut slots_payload);
            }
            rlp_encode_list_payload_into(&slots_payload, &mut item_payload);
            rlp_encode_list_payload_into(&item_payload, &mut al_payload);
        }
        rlp_encode_list_payload_into(&al_payload, out);
    }

    /// Canonical EIP-1559 signing hash: `keccak256(0x02 || rlp([chain_id, ..., access_list]))`.
    pub fn signing_hash(&self) -> [u8; 32] {
        let mut fields = Vec::with_capacity(128 + self.data.len());
        self.encode_fields_into(&mut fields);
        let mut envelope = Vec::with_capacity(1 + fields.len() + 9);
        envelope.push(0x02);
        rlp_encode_list_payload_into(&fields, &mut envelope);
        keccak256(&envelope).into()
    }

    /// Canonical EIP-2718 signed transaction envelope:
    /// `0x02 || rlp([chain_id, ..., access_list, y_parity, r, s])`.
    pub fn encode_signed_envelope(&self, y_parity: u8, r: &[u8; 32], s: &[u8; 32]) -> Vec<u8> {
        let mut fields = Vec::with_capacity(200 + self.data.len());
        self.encode_fields_into(&mut fields);
        rlp_encode_u64_into(y_parity as u64, &mut fields);
        rlp_encode_uint_be_into(r, &mut fields);
        rlp_encode_uint_be_into(s, &mut fields);
        let mut envelope = Vec::with_capacity(1 + fields.len() + 9);
        envelope.push(0x02);
        rlp_encode_list_payload_into(&fields, &mut envelope);
        envelope
    }
}

struct DecodedSignedTx {
    unsigned: Eip1559UnsignedTx,
    caller: [u8; 20],
}

/// Decode a raw EIP-2718 (`0x02` EIP-1559) transaction envelope, recompute its canonical
/// `signing_hash` from the raw RLP slice, enforce EIP-2 low-`s`, and recover `caller` via
/// stream-hinted `secp256k1` `ecrecover`.
fn decode_and_recover_eip1559_tx(
    raw_tx: &[u8],
    expected_chain_id: u64,
    rem_words: &mut impl FnMut() -> u64,
    read_word: &mut impl FnMut() -> u64,
) -> Result<DecodedSignedTx, &'static str> {
    if raw_tx.first().copied() != Some(0x02) {
        return Err("unsupported EIP-2718 tx type (expected 0x02 EIP-1559)");
    }
    let mut p = rlp_decode_exact_list(&raw_tx[1..])?;
    let fields_start = p;

    let chain_id = rlp_decode_u64(&mut p)?;
    if chain_id != expected_chain_id {
        return Err("tx chain_id mismatch");
    }
    let nonce = rlp_decode_u64(&mut p)?;
    let max_priority_fee_per_gas = rlp_decode_u128(&mut p)?;
    let max_fee_per_gas = rlp_decode_u128(&mut p)?;
    if max_priority_fee_per_gas > max_fee_per_gas {
        return Err("max_priority_fee_per_gas > max_fee_per_gas");
    }
    let gas_limit = rlp_decode_u64(&mut p)?;
    let to_bytes = rlp_decode_bytes(&mut p)?;
    let to = if to_bytes.is_empty() {
        None
    } else if to_bytes.len() == 20 {
        let mut a = [0u8; 20];
        a.copy_from_slice(to_bytes);
        Some(a)
    } else {
        return Err("invalid tx `to` length");
    };
    let value_be = rlp_decode_u256_be(&mut p)?;
    let data = rlp_decode_bytes(&mut p)?.to_vec();

    let al_item = rlp_decode_item(&mut p)?;
    if !al_item.is_list {
        return Err("tx access_list must be RLP list");
    }
    let mut al_cursor = al_item.payload;
    let mut access_list = Vec::new();
    while !al_cursor.is_empty() {
        let entry = rlp_decode_item(&mut al_cursor)?;
        if !entry.is_list {
            return Err("access_list entry must be list");
        }
        let mut ec = entry.payload;
        let addr = rlp_decode_fixed::<20>(&mut ec)?;
        let slots_item = rlp_decode_item(&mut ec)?;
        if !slots_item.is_list || !ec.is_empty() {
            return Err("invalid access_list entry structure");
        }
        let mut sc = slots_item.payload;
        let mut slots = Vec::new();
        while !sc.is_empty() {
            slots.push(rlp_decode_fixed::<32>(&mut sc)?);
        }
        access_list.push((addr, slots));
    }

    // Slice of the exact 9 unsigned RLP fields directly from `raw_tx` (zero re-encoding work!)
    let unsigned_len = fields_start.len() - p.len();
    let unsigned_fields_raw = &fields_start[..unsigned_len];

    let y_parity_u64 = rlp_decode_u64(&mut p)?;
    if y_parity_u64 > 1 {
        return Err("invalid EIP-1559 y_parity (must be 0 or 1)");
    }
    let r = rlp_decode_u256_be(&mut p)?;
    let s = rlp_decode_u256_be(&mut p)?;
    if !p.is_empty() {
        return Err("trailing fields in EIP-1559 signed tx");
    }

    // EIP-2 low-s malleability check
    let s_u256 = from_be_bytes(&s);
    if !u256_ge(SECP256K1_HALF_N, s_u256) {
        return Err("EIP-2 high-s transaction signature rejected");
    }

    // Compute `sig_hash = keccak256(0x02 || rlp_list(unsigned_fields_raw))`
    let mut sig_preimage = Vec::with_capacity(1 + unsigned_fields_raw.len() + 9);
    sig_preimage.push(0x02);
    rlp_encode_list_payload_into(unsigned_fields_raw, &mut sig_preimage);
    let sig_hash: [u8; 32] = keccak256(&sig_preimage).into();

    let mut sig64 = [0u8; 64];
    sig64[0..32].copy_from_slice(&r);
    sig64[32..64].copy_from_slice(&s);
    let recovered = magnetar_secp256k1_ecrecover_stream_hinted(
        &sig64,
        y_parity_u64 as u8,
        &sig_hash,
        rem_words,
        read_word,
    )
    .ok_or("tx secp256k1 sender recovery failed")?;

    let mut caller = [0u8; 20];
    caller.copy_from_slice(&recovered[12..32]);

    Ok(DecodedSignedTx {
        unsigned: Eip1559UnsignedTx {
            chain_id,
            nonce,
            max_priority_fee_per_gas,
            max_fee_per_gas,
            gas_limit,
            to,
            value_be,
            data,
            access_list,
        },
        caller,
    })
}

// ============================================================================
// Canonical EIP-2718 (`0x02`) Transaction Receipt RLP Encoder
// ============================================================================

pub fn encode_eip1559_receipt_envelope(
    success: bool,
    cumulative_gas_used: u64,
    logs_bloom: &[u8; 256],
    logs_rlp_list_payload: &[u8],
) -> Vec<u8> {
    let mut fields = Vec::with_capacity(280 + logs_rlp_list_payload.len());
    rlp_encode_u64_into(if success { 1 } else { 0 }, &mut fields);
    rlp_encode_u64_into(cumulative_gas_used, &mut fields);
    rlp_encode_bytes_into(logs_bloom, &mut fields);
    rlp_encode_list_payload_into(logs_rlp_list_payload, &mut fields);

    let mut env = Vec::with_capacity(1 + fields.len() + 9);
    env.push(0x02);
    rlp_encode_list_payload_into(&fields, &mut env);
    env
}

// ============================================================================
// `reth-stateless`-Compatible L1 Stateless Block Input & Wire Codec
// ============================================================================

#[derive(Clone, Debug)]
pub struct AccessedAccountKeys {
    pub address: [u8; 20],
    pub storage_slots: Vec<[u8; 32]>,
}

/// Complete stateless Ethereum L1 block input (`Block + ExecutionWitness`), mirroring
/// `reth-stateless` (`stateless_validation(block, execution_witness, chain_spec)`).
#[derive(Clone, Debug)]
pub struct StatelessL1BlockInput {
    pub chain_id: u64,
    /// RLP-encoded parent block header (authenticates `header.parent_hash` and `parent.state_root`).
    pub parent_header_rlp: Vec<u8>,
    /// RLP-encoded current block header (authenticates `block_hash` and all expected MPT roots).
    pub header_rlp: Vec<u8>,
    /// Raw EIP-2718 signed transaction envelopes (`0x02 || rlp(...)`).
    pub raw_txs: Vec<Vec<u8>>,
    /// RLP-encoded EIP-4895 withdrawals (`rlp([index, validator_index, address, amount_gwei])`).
    pub raw_withdrawals: Vec<Vec<u8>>,
    /// Unindexed bag of RLP-encoded Merkle Patricia Trie nodes (global State Trie + Storage Tries).
    pub state_nodes: Vec<Vec<u8>>,
    /// Raw contract bytecodes accessed during execution (verified via `keccak256(code) == code_hash`).
    pub codes: Vec<Vec<u8>>,
    /// Accessed account addresses and storage slot keys to verify & hydrate from `parent.state_root`.
    pub accessed_accounts: Vec<AccessedAccountKeys>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatelessValidationOutcome {
    pub chain_id: u64,
    pub block_number: u64,
    pub parent_hash: [u8; 32],
    pub block_hash: [u8; 32],
    pub parent_state_root: [u8; 32],
    pub post_state_root: [u8; 32],
    pub transactions_root: [u8; 32],
    pub receipts_root: [u8; 32],
    pub withdrawals_root: [u8; 32],
    pub gas_used: u64,
    pub tx_count: u64,
    pub public_digest: [u8; 32],
}

pub fn encode_stateless_l1_input(inp: &StatelessL1BlockInput) -> Vec<u8> {
    let mut out = Vec::with_capacity(16384);
    out.extend_from_slice(&STATELESS_L1_WIRE_MAGIC);
    out.extend_from_slice(&inp.chain_id.to_le_bytes());

    let write_blob = |dst: &mut Vec<u8>, b: &[u8]| {
        dst.extend_from_slice(&(b.len() as u32).to_le_bytes());
        dst.extend_from_slice(b);
    };
    let write_blob_list = |dst: &mut Vec<u8>, list: &[Vec<u8>]| {
        dst.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for item in list {
            write_blob(dst, item);
        }
    };

    write_blob(&mut out, &inp.parent_header_rlp);
    write_blob(&mut out, &inp.header_rlp);
    write_blob_list(&mut out, &inp.raw_txs);
    write_blob_list(&mut out, &inp.raw_withdrawals);
    write_blob_list(&mut out, &inp.state_nodes);
    write_blob_list(&mut out, &inp.codes);

    out.extend_from_slice(&(inp.accessed_accounts.len() as u32).to_le_bytes());
    for acc in &inp.accessed_accounts {
        out.extend_from_slice(&acc.address);
        out.extend_from_slice(&(acc.storage_slots.len() as u32).to_le_bytes());
        for slot in &acc.storage_slots {
            out.extend_from_slice(slot);
        }
    }
    out
}

pub fn decode_stateless_l1_input(bytes: &[u8]) -> StatelessL1BlockInput {
    assert!(
        bytes.len() >= 8 && bytes[..8] == STATELESS_L1_WIRE_MAGIC,
        "missing STATELESS_L1_WIRE_MAGIC header"
    );
    let mut pos = 8usize;
    let read_u32 = |buf: &[u8], p: &mut usize| -> u32 {
        let mut a = [0u8; 4];
        a.copy_from_slice(&buf[*p..*p + 4]);
        *p += 4;
        u32::from_le_bytes(a)
    };
    let read_u64 = |buf: &[u8], p: &mut usize| -> u64 {
        let mut a = [0u8; 8];
        a.copy_from_slice(&buf[*p..*p + 8]);
        *p += 8;
        u64::from_le_bytes(a)
    };
    let read_blob = |buf: &[u8], p: &mut usize| -> Vec<u8> {
        let len = read_u32(buf, p) as usize;
        let v = buf[*p..*p + len].to_vec();
        *p += len;
        v
    };
    let read_blob_list = |buf: &[u8], p: &mut usize| -> Vec<Vec<u8>> {
        let count = read_u32(buf, p) as usize;
        let mut list = Vec::with_capacity(count);
        for _ in 0..count {
            list.push(read_blob(buf, p));
        }
        list
    };

    let chain_id = read_u64(bytes, &mut pos);
    let parent_header_rlp = read_blob(bytes, &mut pos);
    let header_rlp = read_blob(bytes, &mut pos);
    let raw_txs = read_blob_list(bytes, &mut pos);
    let raw_withdrawals = read_blob_list(bytes, &mut pos);
    let state_nodes = read_blob_list(bytes, &mut pos);
    let codes = read_blob_list(bytes, &mut pos);

    let acc_count = read_u32(bytes, &mut pos) as usize;
    let mut accessed_accounts = Vec::with_capacity(acc_count);
    for _ in 0..acc_count {
        let mut address = [0u8; 20];
        address.copy_from_slice(&bytes[pos..pos + 20]);
        pos += 20;
        let slot_count = read_u32(bytes, &mut pos) as usize;
        let mut storage_slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let mut s = [0u8; 32];
            s.copy_from_slice(&bytes[pos..pos + 32]);
            pos += 32;
            storage_slots.push(s);
        }
        accessed_accounts.push(AccessedAccountKeys {
            address,
            storage_slots,
        });
    }
    assert_eq!(pos, bytes.len(), "StatelessL1BlockInput trailing bytes");

    StatelessL1BlockInput {
        chain_id,
        parent_header_rlp,
        header_rlp,
        raw_txs,
        raw_withdrawals,
        state_nodes,
        codes,
        accessed_accounts,
    }
}

// ============================================================================
// Distinct `#[inline(never)]` Consensus Validation Phases (for Exact Cycle Profiling!)
// ============================================================================

#[inline(never)]
fn phase1_verify_headers_and_txs(
    input: &StatelessL1BlockInput,
    rem_words: &mut impl FnMut() -> u64,
    read_word: &mut impl FnMut() -> u64,
) -> (L1BlockHeader, [u8; 32], [u8; 32], [u8; 32], Vec<DecodedSignedTx>) {
    let parent_hash_computed: [u8; 32] = keccak256(&input.parent_header_rlp).into();
    let parent_header =
        L1BlockHeader::rlp_decode(&input.parent_header_rlp).expect("invalid parent_header RLP");
    let header = L1BlockHeader::rlp_decode(&input.header_rlp).expect("invalid block header RLP");
    let block_hash: [u8; 32] = keccak256(&input.header_rlp).into();

    assert_eq!(
        parent_hash_computed, header.parent_hash,
        "parent_header RLP hash != header.parent_hash"
    );
    assert_eq!(
        header.number,
        parent_header.number + 1,
        "non-sequential block number"
    );
    assert!(
        header.timestamp > parent_header.timestamp,
        "block timestamp must strictly increase"
    );
    assert_eq!(
        header.ommers_hash, EMPTY_OMMER_ROOT_HASH,
        "post-Merge ommers_hash must be empty"
    );

    let computed_tx_root = ordered_trie_root(&input.raw_txs);
    assert_eq!(
        computed_tx_root, header.transactions_root,
        "computed transactions_root != header.transactions_root"
    );

    let mut decoded_txs = Vec::with_capacity(input.raw_txs.len());
    for raw_tx in &input.raw_txs {
        let tx = decode_and_recover_eip1559_tx(raw_tx, input.chain_id, rem_words, read_word)
            .expect("invalid EIP-1559 signed transaction");
        decoded_txs.push(tx);
    }

    (
        header,
        parent_hash_computed,
        block_hash,
        parent_header.state_root,
        decoded_txs,
    )
}

#[inline(never)]
fn phase2_verify_pre_state_mpt<'a>(
    input: &'a StatelessL1BlockInput,
    parent_number: u64,
    parent_hash: [u8; 32],
    parent_state_root: [u8; 32],
) -> (
    WitnessNodeStore<'a>,
    SparseMpt,
    Vec<([u8; 20], SparseMpt, Option<TrieAccount>)>,
    VerifiedWitnessDb,
) {
    let store = WitnessNodeStore::from_rlp_nodes(&input.state_nodes);

    // Build authenticated bytecode table `code_hash -> &code`
    let mut code_table: Vec<([u8; 32], &[u8])> = input
        .codes
        .iter()
        .map(|c| {
            let h: [u8; 32] = keccak256(c.as_slice()).into();
            (h, c.as_slice())
        })
        .collect();
    code_table.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut state_trie = SparseMpt::from_root_hash(parent_state_root);
    let mut account_tries = Vec::with_capacity(input.accessed_accounts.len());
    let mut existing_accounts = Vec::with_capacity(input.accessed_accounts.len());
    let mut proven_non_existent_addrs = Vec::new();

    let empty_code_hash: [u8; 32] = KECCAK_EMPTY.into();

    for i in 0..input.accessed_accounts.len() {
        for j in (i + 1)..input.accessed_accounts.len() {
            assert_ne!(
                input.accessed_accounts[i].address,
                input.accessed_accounts[j].address,
                "duplicate address in accessed_accounts"
            );
        }
    }

    for acc_keys in &input.accessed_accounts {
        let addr_hash: [u8; 32] = keccak256(acc_keys.address).into();
        let maybe_acc_rlp = state_trie
            .get_verified(&addr_hash, &store)
            .expect("pre-state account MPT proof failed");

        let addr = Address::from_slice(&acc_keys.address);
        match maybe_acc_rlp {
            Some(acc_rlp) => {
                let trie_acc =
                    TrieAccount::rlp_decode(&acc_rlp).expect("invalid TrieAccount RLP in state MPT");
                let code = if trie_acc.code_hash == empty_code_hash {
                    None
                } else {
                    let idx = code_table
                        .binary_search_by(|(h, _)| h.cmp(&trie_acc.code_hash))
                        .expect("ExecutionWitness missing contract bytecode for code_hash");
                    Some(Bytecode::new_raw(Bytes::copy_from_slice(code_table[idx].1)))
                };
                let info = AccountInfo {
                    balance: AlloyU256::from_be_bytes(trie_acc.balance_be),
                    nonce: trie_acc.nonce,
                    code_hash: B256::from(trie_acc.code_hash),
                    account_id: None,
                    code,
                };

                let mut st_trie = SparseMpt::from_root_hash(trie_acc.storage_root);
                let mut verified_slots = Vec::with_capacity(acc_keys.storage_slots.len());
                for slot_be in &acc_keys.storage_slots {
                    let slot_hash: [u8; 32] = keccak256(slot_be).into();
                    let maybe_val_rlp = st_trie
                        .get_verified(&slot_hash, &store)
                        .expect("pre-state storage slot MPT proof failed");
                    let val_u256 = match maybe_val_rlp {
                        Some(val_rlp) => {
                            let mut cur = val_rlp.as_slice();
                            let v_be =
                                rlp_decode_u256_be(&mut cur).expect("invalid storage value RLP");
                            assert!(cur.is_empty(), "storage value trailing RLP bytes");
                            let v = AlloyU256::from_be_bytes(v_be);
                            assert!(!v.is_zero(), "canonical storage MPT cannot store zero");
                            v
                        }
                        None => AlloyU256::ZERO,
                    };
                    verified_slots.push((AlloyU256::from_be_bytes(*slot_be), val_u256));
                }
                existing_accounts.push((addr, info, verified_slots));
                account_tries.push((acc_keys.address, st_trie, Some(trie_acc)));
            }
            None => {
                // Authenticated non-existence in `parent_state_root`!
                proven_non_existent_addrs.push(addr);
                account_tries.push((acc_keys.address, SparseMpt::empty(), None));
            }
        }
    }

    proven_non_existent_addrs.sort_unstable();
    proven_non_existent_addrs.dedup();
    let mut db = CacheDB::new(VerifiedWitnessExtDb {
        proven_non_existent_addrs,
        parent_number,
        parent_hash: B256::from(parent_hash),
    });
    for (addr, info, slots) in existing_accounts {
        db.insert_account_info(addr, info);
        for (slot, val) in slots {
            db.insert_account_storage(addr, slot, val)
                .expect("infallible storage insert");
        }
    }

    (store, state_trie, account_tries, db)
}

#[inline(never)]
fn phase3_execute_revm_and_receipts(
    chain_id: u64,
    header: &L1BlockHeader,
    decoded_txs: &[DecodedSignedTx],
    raw_withdrawals: &[Vec<u8>],
    db: VerifiedWitnessDb,
) -> (VerifiedWitnessDb, u64, [u8; 32], [u8; 32]) {
    let mut cfg = CfgEnv::new_with_spec(SpecId::PRAGUE);
    cfg.chain_id = chain_id;

    let mut block_env = BlockEnv::default();
    block_env.number = AlloyU256::from(header.number);
    block_env.beneficiary = Address::from_slice(&header.beneficiary);
    block_env.timestamp = AlloyU256::from(header.timestamp);
    block_env.gas_limit = header.gas_limit;
    block_env.basefee = header.base_fee_per_gas;
    block_env.prevrandao = Some(B256::from(header.mix_hash));

    let mut evm = Context::mainnet()
        .with_db(db)
        .with_cfg(cfg)
        .with_block(block_env)
        .build_mainnet();

    let mut cumulative_gas_used: u64 = 0;
    let mut block_bloom = [0u8; 256];
    let mut raw_receipts = Vec::with_capacity(decoded_txs.len());

    for dtx in decoded_txs {
        let u = &dtx.unsigned;
        let mut tx_env = TxEnv::default();
        tx_env.tx_type = 2;
        tx_env.caller = Address::from_slice(&dtx.caller);
        tx_env.kind = match u.to {
            Some(to) => TxKind::Call(Address::from_slice(&to)),
            None => TxKind::Create,
        };
        tx_env.gas_limit = u.gas_limit;
        tx_env.gas_price = u.max_fee_per_gas;
        tx_env.gas_priority_fee = Some(u.max_priority_fee_per_gas);
        tx_env.nonce = u.nonce;
        tx_env.value = AlloyU256::from_be_bytes(u.value_be);
        tx_env.data = Bytes::copy_from_slice(&u.data);
        tx_env.chain_id = Some(u.chain_id);
        if !u.access_list.is_empty() {
            let items: Vec<AccessListItem> = u
                .access_list
                .iter()
                .map(|(addr, slots)| AccessListItem {
                    address: Address::from_slice(addr),
                    storage_keys: slots.iter().map(|s| B256::from(*s)).collect(),
                })
                .collect();
            tx_env.access_list = AccessList::from(items);
        }

        let result = evm
            .transact_commit(tx_env)
            .expect("consensus-valid L1 transaction failed revm validation");

        let tx_gas = result.tx_gas_used();
        cumulative_gas_used = cumulative_gas_used
            .checked_add(tx_gas)
            .expect("cumulative gas overflow");

        let mut receipt_bloom = [0u8; 256];
        let mut logs_rlp_payload = Vec::new();
        let success = match result {
            ExecutionResult::Success { ref logs, .. } => {
                for log in logs {
                    bloom_insert(&mut receipt_bloom, log.address.as_slice());
                    let mut log_item = Vec::with_capacity(64 + log.data.data.len());
                    rlp_encode_bytes_into(log.address.as_slice(), &mut log_item);
                    let mut topics_payload = Vec::with_capacity(log.data.topics().len() * 33);
                    for topic in log.data.topics() {
                        bloom_insert(&mut receipt_bloom, topic.as_slice());
                        rlp_encode_bytes_into(topic.as_slice(), &mut topics_payload);
                    }
                    rlp_encode_list_payload_into(&topics_payload, &mut log_item);
                    rlp_encode_bytes_into(&log.data.data, &mut log_item);
                    rlp_encode_list_payload_into(&log_item, &mut logs_rlp_payload);
                }
                true
            }
            ExecutionResult::Revert { .. } | ExecutionResult::Halt { .. } => false,
        };

        for i in 0..256 {
            block_bloom[i] |= receipt_bloom[i];
        }
        raw_receipts.push(encode_eip1559_receipt_envelope(
            success,
            cumulative_gas_used,
            &receipt_bloom,
            &logs_rlp_payload,
        ));
    }

    assert_eq!(
        cumulative_gas_used, header.gas_used,
        "computed block gas_used != header.gas_used"
    );
    assert_eq!(
        block_bloom, header.logs_bloom,
        "computed 2048-bit logs_bloom != header.logs_bloom"
    );

    let computed_receipts_root = ordered_trie_root(&raw_receipts);
    assert_eq!(
        computed_receipts_root, header.receipts_root,
        "computed receipts_root != header.receipts_root"
    );

    // Verify EIP-4895 `withdrawals_root` and credit validator withdrawal balances (Gwei -> Wei)
    let computed_withdrawals_root = ordered_trie_root(raw_withdrawals);
    assert_eq!(
        computed_withdrawals_root, header.withdrawals_root,
        "computed withdrawals_root != header.withdrawals_root"
    );

    let mut post_db = evm.ctx.journaled_state.database;
    for raw_w in raw_withdrawals {
        let w = L1Withdrawal::rlp_decode(raw_w).expect("invalid EIP-4895 withdrawal RLP");
        let wei_inc = AlloyU256::from(w.amount_gwei) * AlloyU256::from(1_000_000_000u64);
        if !wei_inc.is_zero() {
            let addr = Address::from_slice(&w.address);
            if let Some(acc) = post_db.cache.accounts.get_mut(&addr) {
                acc.info.balance = acc
                    .info
                    .balance
                    .checked_add(wei_inc)
                    .expect("withdrawal balance overflow");
                if acc.account_state == AccountState::NotExisting {
                    acc.account_state = AccountState::Touched;
                }
            } else {
                // Ensure the withdrawal target was proven non-existent in `parent.state_root`!
                assert!(
                    post_db
                        .db
                        .proven_non_existent_addrs
                        .binary_search(&addr)
                        .is_ok(),
                    "unsound ExecutionWitness: withdrawal recipient {addr:?} missing pre-state MPT proof"
                );
                post_db.insert_account_info(
                    addr,
                    AccountInfo {
                        balance: wei_inc,
                        nonce: 0,
                        code_hash: KECCAK_EMPTY,
                        account_id: None,
                        code: None,
                    },
                );
            }
        }
    }

    (
        post_db,
        cumulative_gas_used,
        computed_receipts_root,
        computed_withdrawals_root,
    )
}

#[inline(never)]
fn phase4_compute_and_verify_post_state_mpt(
    header: &L1BlockHeader,
    store: &WitnessNodeStore<'_>,
    mut state_trie: SparseMpt,
    account_tries: Vec<([u8; 20], SparseMpt, Option<TrieAccount>)>,
    post_db: &VerifiedWitnessDb,
) -> [u8; 32] {
    let empty_code_hash: [u8; 32] = KECCAK_EMPTY.into();
    assert!(
        post_db.cache.accounts.len() <= account_tries.len(),
        "unsound ExecutionWitness: post_db contains unverified accounts"
    );

    for (addr_bytes, mut st_trie, pre_trie_acc) in account_tries {
        let addr = Address::from_slice(&addr_bytes);
        let addr_hash: [u8; 32] = keccak256(addr_bytes).into();

        let Some(db_acc) = post_db.cache.accounts.get(&addr) else {
            continue;
        };

        if db_acc.account_state == AccountState::NotExisting
            || (db_acc.account_state == AccountState::StorageCleared
                && db_acc.info.nonce == 0
                && db_acc.info.balance.is_zero()
                && (db_acc.info.code_hash.is_zero() || db_acc.info.code_hash == KECCAK_EMPTY))
        {
            if pre_trie_acc.is_some() {
                state_trie
                    .remove(&addr_hash, Some(store))
                    .expect("state_trie account removal failed");
            }
            continue;
        }

        let code_hash: [u8; 32] = if db_acc.info.code_hash.is_zero() {
            empty_code_hash
        } else {
            db_acc.info.code_hash.into()
        };
        let is_eip161_empty = db_acc.info.nonce == 0
            && db_acc.info.balance.is_zero()
            && code_hash == empty_code_hash;
        if is_eip161_empty {
            if pre_trie_acc.is_some() {
                state_trie
                    .remove(&addr_hash, Some(store))
                    .expect("EIP-161 empty account removal failed");
            }
            continue;
        }

        if db_acc.account_state == AccountState::StorageCleared {
            st_trie = SparseMpt::empty();
        }
        // Sort storage updates deterministically by slot key
        let mut slots: Vec<(AlloyU256, AlloyU256)> =
            db_acc.storage.iter().map(|(&k, &v)| (k, v)).collect();
        slots.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        for (slot_u256, val_u256) in slots {
            let slot_hash: [u8; 32] = keccak256(slot_u256.to_be_bytes::<32>()).into();
            if val_u256.is_zero() {
                st_trie
                    .remove(&slot_hash, Some(store))
                    .expect("storage MPT slot deletion failed");
            } else {
                let val_be = val_u256.to_be_bytes::<32>();
                let mut rlp_val = Vec::with_capacity(33);
                rlp_encode_bytes_into(trim_be_zeros(&val_be), &mut rlp_val);
                st_trie
                    .insert(&slot_hash, rlp_val, Some(store))
                    .expect("storage MPT slot insertion failed");
            }
        }

        let new_storage_root = st_trie.root_hash();
        let new_trie_acc = TrieAccount {
            nonce: db_acc.info.nonce,
            balance_be: db_acc.info.balance.to_be_bytes::<32>(),
            storage_root: new_storage_root,
            code_hash,
        };
        if pre_trie_acc != Some(new_trie_acc) {
            state_trie
                .insert(&addr_hash, new_trie_acc.rlp_encode(), Some(store))
                .expect("state MPT account update failed");
        }
    }

    let computed_post_state_root = state_trie.root_hash();
    assert_eq!(
        computed_post_state_root, header.state_root,
        "computed post-execution MPT state_root != header.state_root"
    );
    computed_post_state_root
}

/// Full end-to-end Ethereum L1 stateless block validation (`Block + ExecutionWitness`).
pub fn validate_stateless_l1_block_streaming(
    input: &StatelessL1BlockInput,
    rem_words: &mut impl FnMut() -> u64,
    read_word: &mut impl FnMut() -> u64,
) -> StatelessValidationOutcome {
    let (header, parent_hash, block_hash, parent_state_root, decoded_txs) =
        phase1_verify_headers_and_txs(input, rem_words, read_word);

    let (store, state_trie, account_tries, db) = phase2_verify_pre_state_mpt(
        input,
        header.number - 1,
        parent_hash,
        parent_state_root,
    );

    let (post_db, gas_used, receipts_root, withdrawals_root) = phase3_execute_revm_and_receipts(
        input.chain_id,
        &header,
        &decoded_txs,
        &input.raw_withdrawals,
        db,
    );

    let post_state_root = phase4_compute_and_verify_post_state_mpt(
        &header,
        &store,
        state_trie,
        account_tries,
        &post_db,
    );

    let tx_count = decoded_txs.len() as u64;
    let mut commit_buf = Vec::with_capacity(STATELESS_L1_COMMIT_DOMAIN.len() + 16 + 128);
    commit_buf.extend_from_slice(STATELESS_L1_COMMIT_DOMAIN);
    commit_buf.extend_from_slice(&input.chain_id.to_le_bytes());
    commit_buf.extend_from_slice(&header.number.to_be_bytes());
    commit_buf.extend_from_slice(&parent_hash);
    commit_buf.extend_from_slice(&block_hash);
    commit_buf.extend_from_slice(&parent_state_root);
    commit_buf.extend_from_slice(&post_state_root);
    let public_digest: [u8; 32] = keccak256(&commit_buf).into();

    let _ = EMPTY_ROOT_HASH;
    StatelessValidationOutcome {
        chain_id: input.chain_id,
        block_number: header.number,
        parent_hash,
        block_hash,
        parent_state_root,
        post_state_root,
        transactions_root: header.transactions_root,
        receipts_root,
        withdrawals_root,
        gas_used,
        tx_count,
        public_digest,
    }
}
