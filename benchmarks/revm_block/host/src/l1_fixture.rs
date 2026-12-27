//! Builder for realistic Ethereum L1 Prague/Cancun Stateless Mainnet Block & `ExecutionWitness`
//! fixtures (`reth-stateless` / `debug_executionWitness` layout).
//!
//! Populates a genuine multi-level Ethereum State Merkle Patricia Trie (`256` background mainnet
//! accounts + active senders, contracts, and beneficiary) and multi-level Contract Storage MPTs
//! (`64` background ERC-20 token holders + active slots, including an `SSTORE -> 0` full-balance
//! transfer exercising Yellow Paper storage-trie deletion & branch collapse, newly funded EOA
//! non-inclusion proofs, EIP-2930 access lists, EVM `0x01`/`0x02` precompiles, and EIP-4895
//! Beacon Chain validator withdrawals), then extracts ONLY the minimal sparse `ExecutionWitness`
//! RLP node bag (`state_nodes`) + contract `codes` required for stateless validation!

use alloy_primitives::{keccak256, Address, Bytes, TxKind, B256, U256 as AlloyU256};
use magnetar_guest::ec::{
    add_mod, from_be_bytes, inv_mod_prime, mul_mod, neg_mod, reduce_mod, secp256k1, to_be_bytes,
    u256_ge, ShortWeierstrassAffine, U256,
};
use revm::{
    bytecode::Bytecode,
    context::{
        transaction::{AccessList, AccessListItem},
        BlockEnv, CfgEnv, Context, TxEnv,
    },
    context_interface::result::ExecutionResult,
    database::InMemoryDB,
    primitives::{hardfork::SpecId, KECCAK_EMPTY},
    state::AccountInfo,
    ExecuteCommitEvm, MainBuilder, MainContext,
};
use std::collections::BTreeMap;

use crate::{
    block_exec::{magnetar_secp256k1_ecrecover, ECRECOVER_HINT_TAG_VALID},
    sparse_mpt::{
        bloom_insert, ordered_trie_root, rlp_encode_bytes_into, rlp_encode_list_payload_into,
        trim_be_zeros, SparseMpt, TrieAccount, EMPTY_ROOT_HASH,
    },
    stateless_l1::{
        encode_eip1559_receipt_envelope, AccessedAccountKeys, Eip1559UnsignedTx, L1BlockHeader,
        L1Withdrawal, StatelessL1BlockInput, EMPTY_OMMER_ROOT_HASH,
    },
};

const SECP256K1_HALF_N: U256 = [
    0xDFE9_2F46_681B_20A0,
    0x5D57_6E73_57A4_501D,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

pub struct PreparedStatelessL1Fixture {
    pub label: &'static str,
    pub input: StatelessL1BlockInput,
    pub guest_hint_words: Vec<u64>,
    pub host_tx_hint_words_len: usize,
    pub total_background_accounts: usize,
    pub total_background_storage_slots: usize,
}

struct L1Signer {
    priv_key: U256,
    pubkey: ShortWeierstrassAffine,
    address: [u8; 20],
}

impl L1Signer {
    fn from_seed(idx: u64) -> Self {
        let h: [u8; 32] = keccak256(
            [b"magnetar-stateless-l1-signer-v1".as_slice(), &idx.to_le_bytes()].concat(),
        )
        .into();
        let priv_key = reduce_mod(from_be_bytes(&h), secp256k1::N);
        let pubkey = secp256k1::scalar_mul(&secp256k1::generator(), priv_key);
        let mut uncomp = [0u8; 64];
        uncomp[0..32].copy_from_slice(&to_be_bytes(pubkey.x));
        uncomp[32..64].copy_from_slice(&to_be_bytes(pubkey.y));
        let kh = keccak256(uncomp);
        let mut address = [0u8; 20];
        address.copy_from_slice(&kh[12..32]);
        Self {
            priv_key,
            pubkey,
            address,
        }
    }

    /// Sign `msg_hash` and emit the streaming `ECRECOVER_HINT_TAG_VALID` + `pubkey` + `slope_hints`
    /// words consumed by `magnetar_secp256k1_ecrecover_stream_hinted`.
    fn sign_and_push_hints(
        &self,
        msg_hash: &[u8; 32],
        nonce_tag: u64,
        hint_words: &mut Vec<u64>,
    ) -> (u8, [u8; 32], [u8; 32]) {
        let kh: [u8; 32] = keccak256(
            [
                b"magnetar-stateless-l1-k-v1".as_slice(),
                msg_hash.as_slice(),
                &nonce_tag.to_le_bytes(),
            ]
            .concat(),
        )
        .into();
        let k = reduce_mod(from_be_bytes(&kh), secp256k1::N);
        let r_pt = secp256k1::scalar_mul(&secp256k1::generator(), k);
        let mut y_parity = (r_pt.y[0] & 1) as u8;
        let r = reduce_mod(r_pt.x, secp256k1::N);
        let k_inv = inv_mod_prime(k, secp256k1::N).expect("invertible k");
        let z = reduce_mod(from_be_bytes(msg_hash), secp256k1::N);
        let rd = mul_mod(r, self.priv_key, secp256k1::N);
        let mut s = mul_mod(k_inv, add_mod(z, rd, secp256k1::N), secp256k1::N);
        if !u256_ge(SECP256K1_HALF_N, s) {
            s = neg_mod(s, secp256k1::N);
            y_parity ^= 1;
        }
        let r_be = to_be_bytes(r);
        let s_be = to_be_bytes(s);
        let slopes = secp256k1::generate_ecdsa_slope_hints(msg_hash, &r_be, &s_be, &self.pubkey);

        let mut sig64 = [0u8; 64];
        sig64[0..32].copy_from_slice(&r_be);
        sig64[32..64].copy_from_slice(&s_be);
        let rec = magnetar_secp256k1_ecrecover(&sig64, y_parity, msg_hash).expect("ecrecover");
        assert_eq!(&rec[12..32], &self.address);

        hint_words.push(ECRECOVER_HINT_TAG_VALID);
        hint_words.extend_from_slice(&self.pubkey.x);
        hint_words.extend_from_slice(&self.pubkey.y);
        for sh in &slopes {
            hint_words.extend_from_slice(sh);
        }
        (y_parity, r_be, s_be)
    }
}

fn u128_be32(v: u128) -> [u8; 32] {
    AlloyU256::from(v).to_be_bytes::<32>()
}

fn rlp_storage_val(v: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(33);
    rlp_encode_bytes_into(trim_be_zeros(v), &mut out);
    out
}

fn erc20_slot(addr: &[u8; 20]) -> [u8; 32] {
    let mut buf = [0u8; 64];
    buf[12..32].copy_from_slice(addr);
    keccak256(buf).into()
}

fn encode_erc20_transfer(to: &[u8; 20], amount: u128) -> Vec<u8> {
    let mut data = vec![0u8; 68];
    data[0..4].copy_from_slice(&[0xa9, 0x05, 0x9c, 0xbb]);
    data[16..36].copy_from_slice(to);
    data[52..68].copy_from_slice(&amount.to_be_bytes());
    data
}

/// Build a full Ethereum L1 Prague Stateless Mainnet Block fixture (`256` background accounts in
/// State MPT, `64` background ERC-20 holders in Storage MPT, `tx_count` signed EIP-1559 txs
/// covering ERC-20 transfers, `SSTORE -> 0` slot deletion, EVM `0x01`/`0x02` precompiles, newly
/// funded EOA creation, and `2` EIP-4895 Beacon validator withdrawals).
pub fn build_stateless_mainnet_l1_fixture(
    label: &'static str,
    erc20_bytecode: Vec<u8>,
    precompile_bytecode: Vec<u8>,
    include_precompile_tx: bool,
    num_erc20_txs: usize,
) -> PreparedStatelessL1Fixture {
    let chain_id = 1u64;
    let one_gwei = 1_000_000_000u128;
    let base_fee = (12 * one_gwei) as u64;
    let ten_eth = 10_000_000_000_000_000_000u128;

    let beneficiary: [u8; 20] = [0xFB; 20];
    let erc20_addr: [u8; 20] = [0xE2; 20];
    let precompile_addr: [u8; 20] = [0xEC; 20];
    let fresh_recipient_addr: [u8; 20] = [0xA7; 20];
    let fresh_validator_addr: [u8; 20] = [0xBA; 20];

    let num_signers = num_erc20_txs.max(4) + 2;
    let signers: Vec<L1Signer> = (0..num_signers as u64)
        .map(L1Signer::from_seed)
        .collect();

    // 1. Build full pre-state Account & Storage tries (with 256 background mainnet accounts and
    //    64 background ERC-20 storage slots so MPT depth mirrors real multi-level L1 tries!)
    let mut full_state_trie = SparseMpt::empty();
    let mut full_storage_tries: BTreeMap<[u8; 20], SparseMpt> = BTreeMap::new();
    let mut pre_accounts: BTreeMap<[u8; 20], (TrieAccount, Vec<u8>, BTreeMap<[u8; 32], [u8; 32]>)> =
        BTreeMap::new();

    let empty_code: [u8; 32] = KECCAK_EMPTY.into();
    let background_accounts = 256usize;
    for bg in 0..background_accounts {
        let addr_seed: [u8; 32] =
            keccak256([b"bg-mainnet-acct".as_slice(), &(bg as u64).to_le_bytes()].concat()).into();
        let mut bg_addr = [0u8; 20];
        bg_addr.copy_from_slice(&addr_seed[12..32]);
        let tacc = TrieAccount {
            nonce: (bg as u64) + 3,
            balance_be: u128_be32((bg as u128 + 1) * 100_000_000_000_000_000),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: empty_code,
        };
        let ah: [u8; 32] = keccak256(bg_addr).into();
        full_state_trie
            .insert(&ah, tacc.rlp_encode(), None)
            .unwrap();
    }

    // Populate ERC-20 contract storage trie (`64` background token holders + all active signers!)
    let mut erc20_st_trie = SparseMpt::empty();
    let mut erc20_slots_map: BTreeMap<[u8; 32], [u8; 32]> = BTreeMap::new();
    let background_slots = 64usize;
    for bg in 0..background_slots {
        let holder_seed: [u8; 32] =
            keccak256([b"bg-erc20-holder".as_slice(), &(bg as u64).to_le_bytes()].concat()).into();
        let mut holder = [0u8; 20];
        holder.copy_from_slice(&holder_seed[12..32]);
        let slot = erc20_slot(&holder);
        let val = u128_be32(750_000 + bg as u128 * 10);
        let sh: [u8; 32] = keccak256(slot).into();
        erc20_st_trie
            .insert(&sh, rlp_storage_val(&val), None)
            .unwrap();
        erc20_slots_map.insert(slot, val);
    }

    // Signer 0 gets exact balance `25_000` so Tx 0 transfers ALL `25_000` (`SSTORE(slot, 0)` ->
    // real storage MPT slot deletion & branch collapse!). Other signers get `1_000_000`.
    for (idx, s) in signers.iter().enumerate() {
        let slot = erc20_slot(&s.address);
        let bal = if idx == 0 { 25_000u128 } else { 1_000_000u128 };
        let val = u128_be32(bal);
        let sh: [u8; 32] = keccak256(slot).into();
        erc20_st_trie
            .insert(&sh, rlp_storage_val(&val), None)
            .unwrap();
        erc20_slots_map.insert(slot, val);
    }

    let erc20_code_hash: [u8; 32] = keccak256(&erc20_bytecode).into();
    let erc20_tacc = TrieAccount {
        nonce: 1,
        balance_be: u128_be32(0),
        storage_root: erc20_st_trie.root_hash(),
        code_hash: erc20_code_hash,
    };
    full_state_trie
        .insert(keccak256(erc20_addr).as_slice(), erc20_tacc.rlp_encode(), None)
        .unwrap();
    full_storage_tries.insert(erc20_addr, erc20_st_trie);
    pre_accounts.insert(erc20_addr, (erc20_tacc, erc20_bytecode.clone(), erc20_slots_map));

    // Precompile verifier contract (`0x02 SHA-256` + `0x01 ECRECOVER`)
    let precompile_code_hash: [u8; 32] = keccak256(&precompile_bytecode).into();
    let precompile_tacc = TrieAccount {
        nonce: 1,
        balance_be: u128_be32(0),
        storage_root: EMPTY_ROOT_HASH,
        code_hash: precompile_code_hash,
    };
    full_state_trie
        .insert(
            keccak256(precompile_addr).as_slice(),
            precompile_tacc.rlp_encode(),
            None,
        )
        .unwrap();
    full_storage_tries.insert(precompile_addr, SparseMpt::empty());
    pre_accounts.insert(
        precompile_addr,
        (precompile_tacc, precompile_bytecode.clone(), BTreeMap::new()),
    );

    // Beneficiary account
    let ben_tacc = TrieAccount {
        nonce: 7,
        balance_be: u128_be32(1_000_000_000_000_000_000),
        storage_root: EMPTY_ROOT_HASH,
        code_hash: empty_code,
    };
    full_state_trie
        .insert(keccak256(beneficiary).as_slice(), ben_tacc.rlp_encode(), None)
        .unwrap();
    full_storage_tries.insert(beneficiary, SparseMpt::empty());
    pre_accounts.insert(beneficiary, (ben_tacc, Vec::new(), BTreeMap::new()));

    // Active EOA signers
    for (idx, s) in signers.iter().enumerate() {
        let tacc = TrieAccount {
            nonce: (idx as u64) * 2,
            balance_be: u128_be32(ten_eth),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: empty_code,
        };
        full_state_trie
            .insert(keccak256(s.address).as_slice(), tacc.rlp_encode(), None)
            .unwrap();
        full_storage_tries.insert(s.address, SparseMpt::empty());
        pre_accounts.insert(s.address, (tacc, Vec::new(), BTreeMap::new()));
    }

    let parent_state_root = full_state_trie.root_hash();

    // 2. Construct RLP-encoded Parent Block Header (#21,600,099)
    let parent_header = L1BlockHeader {
        parent_hash: [0x11; 32],
        ommers_hash: EMPTY_OMMER_ROOT_HASH,
        beneficiary,
        state_root: parent_state_root,
        transactions_root: EMPTY_ROOT_HASH,
        receipts_root: EMPTY_ROOT_HASH,
        logs_bloom: [0u8; 256],
        difficulty: 0,
        number: 21_600_099,
        gas_limit: 36_000_000,
        gas_used: 18_420_000,
        timestamp: 1_738_000_000,
        extra_data: b"MagnetarVM-Parent".to_vec(),
        mix_hash: [0x33; 32],
        nonce: [0u8; 8],
        base_fee_per_gas: base_fee,
        withdrawals_root: EMPTY_ROOT_HASH,
        blob_gas_used: 0,
        excess_blob_gas: 0,
        parent_beacon_block_root: [0x44; 32],
        requests_hash: Some([0x55; 32]),
    };
    let parent_header_rlp = parent_header.rlp_encode();
    let parent_hash: [u8; 32] = keccak256(&parent_header_rlp).into();

    // 3. Construct Signed EIP-1559 Raw Transactions + Streaming Hints!
    //    NOTE ON STREAMING HINT ORDERING IN `stateless_l1::validate_stateless_l1_block_streaming`:
    //    - `phase1_verify_headers_and_txs` recovers ALL transaction senders first (`tx_0 .. tx_{k-1}`),
    //    - `phase3_execute_revm_and_receipts` runs `revm` afterwards (consuming any EVM `0x01 ECRECOVER`
    //      precompile hints during contract execution!).
    let mut tx_sig_hint_words = Vec::new();
    let mut evm_precompile_hint_words = Vec::new();
    let mut nonces: Vec<u64> = (0..signers.len()).map(|i| (i as u64) * 2).collect();
    let mut raw_txs = Vec::new();
    let mut unsigned_and_callers = Vec::new();

    let mut accessed_erc20_slots: BTreeMap<[u8; 32], ()> = BTreeMap::new();
    let mut accessed_precompile_slots: BTreeMap<[u8; 32], ()> = BTreeMap::new();
    let mut accessed_addrs: BTreeMap<[u8; 20], ()> = BTreeMap::new();
    accessed_addrs.insert(beneficiary, ());
    accessed_addrs.insert(erc20_addr, ());

    // (a) `num_erc20_txs` signed ERC-20 transfers (Tx 0 drains signer 0's slot `25_000 -> 0`!)
    for i in 0..num_erc20_txs {
        let from_idx = i % (signers.len() - 2);
        let to_idx = (from_idx + 1) % (signers.len() - 1);
        let amt = if i == 0 {
            25_000u128
        } else {
            10_000 + (i as u128) * 250
        };
        let from_slot = erc20_slot(&signers[from_idx].address);
        let to_slot = erc20_slot(&signers[to_idx].address);
        accessed_erc20_slots.insert(from_slot, ());
        accessed_erc20_slots.insert(to_slot, ());
        accessed_addrs.insert(signers[from_idx].address, ());

        // Include EIP-2930 warm access list on Tx 0!
        let access_list = if i == 0 {
            vec![(erc20_addr, vec![from_slot, to_slot])]
        } else {
            Vec::new()
        };

        let utx = Eip1559UnsignedTx {
            chain_id,
            nonce: nonces[from_idx],
            max_priority_fee_per_gas: 2 * one_gwei,
            max_fee_per_gas: 25 * one_gwei,
            gas_limit: 100_000,
            to: Some(erc20_addr),
            value_be: [0u8; 32],
            data: encode_erc20_transfer(&signers[to_idx].address, amt),
            access_list,
        };
        nonces[from_idx] += 1;
        let sig_hash = utx.signing_hash();
        let (yp, r, s) =
            signers[from_idx].sign_and_push_hints(&sig_hash, 100 + i as u64, &mut tx_sig_hint_words);
        raw_txs.push(utx.encode_signed_envelope(yp, &r, &s));
        unsigned_and_callers.push((utx, signers[from_idx].address));
    }

    // (b) Optional EVM `0x02 SHA-256` + `0x01 ECRECOVER` contract call transaction
    if include_precompile_tx {
        let caller_idx = signers.len() - 2;
        accessed_addrs.insert(signers[caller_idx].address, ());
        accessed_addrs.insert(precompile_addr, ());
        // EIP-2929 `STATICCALL` touches the target precompile accounts `0x01` and `0x02` in the
        // State MPT (they can hold ETH balance on L1!), so `ExecutionWitness` proves them too:
        let mut addr_0x01 = [0u8; 20];
        addr_0x01[19] = 0x01;
        let mut addr_0x02 = [0u8; 20];
        addr_0x02[19] = 0x02;
        accessed_addrs.insert(addr_0x01, ());
        accessed_addrs.insert(addr_0x02, ());
        accessed_precompile_slots.insert(u128_be32(0), ());
        accessed_precompile_slots.insert(u128_be32(1), ());

        let inner_msg: [u8; 32] = keccak256(b"magnetar-stateless-l1-inner-ecrecover-msg").into();
        let (in_yp, in_r, in_s) =
            signers[0].sign_and_push_hints(&inner_msg, 777, &mut evm_precompile_hint_words);
        let mut calldata = vec![0u8; 128];
        calldata[0..32].copy_from_slice(&inner_msg);
        calldata[63] = 27 + in_yp;
        calldata[64..96].copy_from_slice(&in_r);
        calldata[96..128].copy_from_slice(&in_s);

        let utx = Eip1559UnsignedTx {
            chain_id,
            nonce: nonces[caller_idx],
            max_priority_fee_per_gas: 2 * one_gwei,
            max_fee_per_gas: 25 * one_gwei,
            gas_limit: 120_000,
            to: Some(precompile_addr),
            value_be: [0u8; 32],
            data: calldata,
            access_list: Vec::new(),
        };
        nonces[caller_idx] += 1;
        let sig_hash = utx.signing_hash();
        let (yp, r, s) =
            signers[caller_idx].sign_and_push_hints(&sig_hash, 888, &mut tx_sig_hint_words);
        raw_txs.push(utx.encode_signed_envelope(yp, &r, &s));
        unsigned_and_callers.push((utx, signers[caller_idx].address));
    }

    // (c) Native ETH transfer to a brand-new non-existent mainnet EOA (`fresh_recipient_addr`)!
    {
        let caller_idx = signers.len() - 1;
        accessed_addrs.insert(signers[caller_idx].address, ());
        accessed_addrs.insert(fresh_recipient_addr, ());

        let utx = Eip1559UnsignedTx {
            chain_id,
            nonce: nonces[caller_idx],
            max_priority_fee_per_gas: 2 * one_gwei,
            max_fee_per_gas: 25 * one_gwei,
            gas_limit: 21_000,
            to: Some(fresh_recipient_addr),
            value_be: u128_be32(420_000_000_000_000_000), // 0.42 ETH
            data: Vec::new(),
            access_list: Vec::new(),
        };
        nonces[caller_idx] += 1;
        let sig_hash = utx.signing_hash();
        let (yp, r, s) =
            signers[caller_idx].sign_and_push_hints(&sig_hash, 999, &mut tx_sig_hint_words);
        raw_txs.push(utx.encode_signed_envelope(yp, &r, &s));
        unsigned_and_callers.push((utx, signers[caller_idx].address));
    }

    // (d) EIP-4895 Beacon Chain Withdrawals (1 to existing signer, 1 to brand-new validator address!)
    accessed_addrs.insert(signers[1].address, ());
    accessed_addrs.insert(fresh_validator_addr, ());
    let withdrawals = [
        L1Withdrawal {
            index: 81_200_001,
            validator_index: 412_305,
            address: signers[1].address,
            amount_gwei: 32_014_500, // 0.0320145 ETH consensus reward skim
        },
        L1Withdrawal {
            index: 81_200_002,
            validator_index: 519_880,
            address: fresh_validator_addr,
            amount_gwei: 18_750_000, // 0.01875 ETH to fresh withdrawal EOA
        },
    ];
    let raw_withdrawals: Vec<Vec<u8>> = withdrawals.iter().map(|w| w.rlp_encode()).collect();

    // 4. Collect Minimal Sparse `ExecutionWitness.state_nodes` BEFORE Post-State Mutation!
    let mut state_nodes = Vec::new();
    let mut accessed_accounts = Vec::new();
    for &addr in accessed_addrs.keys() {
        let ah: [u8; 32] = keccak256(addr).into();
        full_state_trie.collect_proof_nodes_for_key(&ah, &mut state_nodes);

        let slots: Vec<[u8; 32]> = if addr == erc20_addr {
            accessed_erc20_slots.keys().copied().collect()
        } else if addr == precompile_addr {
            accessed_precompile_slots.keys().copied().collect()
        } else {
            Vec::new()
        };
        if let Some(st_trie) = full_storage_tries.get(&addr) {
            for s in &slots {
                let sh: [u8; 32] = keccak256(s).into();
                st_trie.collect_proof_nodes_for_key(&sh, &mut state_nodes);
            }
        }
        accessed_accounts.push(AccessedAccountKeys {
            address: addr,
            storage_slots: slots,
        });
    }
    // Deduplicate witness RLP nodes (just like `reth-stateless` `ExecutionWitness.state`)
    state_nodes.sort();
    state_nodes.dedup();

    let mut codes = vec![erc20_bytecode];
    if include_precompile_tx {
        codes.push(precompile_bytecode);
    }

    // 5. Execute Block on Host `revm` to Compute Exact Ground-Truth Header Roots (`receipts_root`,
    //    `logs_bloom`, `gas_used`, and post-execution `state_root`)!
    let mut host_db = InMemoryDB::default();
    for (addr_bytes, (tacc, code_bytes, slots_map)) in &pre_accounts {
        let addr = Address::from_slice(addr_bytes);
        let code = if code_bytes.is_empty() {
            None
        } else {
            Some(Bytecode::new_raw(Bytes::copy_from_slice(code_bytes)))
        };
        host_db.insert_account_info(
            addr,
            AccountInfo {
                balance: AlloyU256::from_be_bytes(tacc.balance_be),
                nonce: tacc.nonce,
                code_hash: B256::from(tacc.code_hash),
                account_id: None,
                code,
            },
        );
        for (k, v) in slots_map {
            host_db
                .insert_account_storage(
                    addr,
                    AlloyU256::from_be_bytes(*k),
                    AlloyU256::from_be_bytes(*v),
                )
                .unwrap();
        }
    }

    let block_number = parent_header.number + 1;
    let timestamp = parent_header.timestamp + 12;
    let mix_hash = [0x66; 32];

    let mut cfg = CfgEnv::new_with_spec(SpecId::PRAGUE);
    cfg.chain_id = chain_id;
    let mut benv = BlockEnv::default();
    benv.number = AlloyU256::from(block_number);
    benv.beneficiary = Address::from_slice(&beneficiary);
    benv.timestamp = AlloyU256::from(timestamp);
    benv.gas_limit = 36_000_000;
    benv.basefee = base_fee;
    benv.prevrandao = Some(B256::from(mix_hash));

    let mut evm = Context::mainnet()
        .with_db(host_db)
        .with_cfg(cfg)
        .with_block(benv)
        .build_mainnet();

    let mut cumulative_gas = 0u64;
    let mut block_bloom = [0u8; 256];
    let mut raw_receipts = Vec::with_capacity(unsigned_and_callers.len());

    for (u, caller) in &unsigned_and_callers {
        let mut tenv = TxEnv::default();
        tenv.tx_type = 2;
        tenv.caller = Address::from_slice(caller);
        tenv.kind = match u.to {
            Some(to) => TxKind::Call(Address::from_slice(&to)),
            None => TxKind::Create,
        };
        tenv.gas_limit = u.gas_limit;
        tenv.gas_price = u.max_fee_per_gas;
        tenv.gas_priority_fee = Some(u.max_priority_fee_per_gas);
        tenv.nonce = u.nonce;
        tenv.value = AlloyU256::from_be_bytes(u.value_be);
        tenv.data = Bytes::copy_from_slice(&u.data);
        tenv.chain_id = Some(u.chain_id);
        if !u.access_list.is_empty() {
            tenv.access_list = AccessList::from(
                u.access_list
                    .iter()
                    .map(|(a, sl)| AccessListItem {
                        address: Address::from_slice(a),
                        storage_keys: sl.iter().map(|s| B256::from(*s)).collect(),
                    })
                    .collect::<Vec<_>>(),
            );
        }

        let res = evm.transact_commit(tenv).expect("host fixture tx ok");
        cumulative_gas += res.tx_gas_used();
        let mut rbloom = [0u8; 256];
        let mut logs_payload = Vec::new();
        let ok = match res {
            ExecutionResult::Success { ref logs, .. } => {
                for log in logs {
                    bloom_insert(&mut rbloom, log.address.as_slice());
                    let mut litem = Vec::new();
                    rlp_encode_bytes_into(log.address.as_slice(), &mut litem);
                    let mut tpay = Vec::new();
                    for t in log.data.topics() {
                        bloom_insert(&mut rbloom, t.as_slice());
                        rlp_encode_bytes_into(t.as_slice(), &mut tpay);
                    }
                    rlp_encode_list_payload_into(&tpay, &mut litem);
                    rlp_encode_bytes_into(&log.data.data, &mut litem);
                    rlp_encode_list_payload_into(&litem, &mut logs_payload);
                }
                true
            }
            _ => panic!("fixture tx unexpectedly reverted"),
        };
        for i in 0..256 {
            block_bloom[i] |= rbloom[i];
        }
        raw_receipts.push(encode_eip1559_receipt_envelope(
            ok,
            cumulative_gas,
            &rbloom,
            &logs_payload,
        ));
    }

    let mut post_db = evm.ctx.journaled_state.database;
    for w in &withdrawals {
        let wei = AlloyU256::from(w.amount_gwei) * AlloyU256::from(1_000_000_000u64);
        let addr = Address::from_slice(&w.address);
        if let Some(acc) = post_db.cache.accounts.get_mut(&addr) {
            acc.info.balance += wei;
        } else {
            post_db.insert_account_info(
                addr,
                AccountInfo {
                    balance: wei,
                    nonce: 0,
                    code_hash: KECCAK_EMPTY,
                    account_id: None,
                    code: None,
                },
            );
        }
    }

    // Update FULL host MPT (`full_state_trie` & `full_storage_tries`) to get ground-truth `state_root`!
    for &addr_bytes in accessed_addrs.keys() {
        let addr = Address::from_slice(&addr_bytes);
        let Some(db_acc) = post_db.cache.accounts.get(&addr) else {
            continue;
        };
        let st_trie = full_storage_tries
            .entry(addr_bytes)
            .or_insert_with(SparseMpt::empty);
        for (&slot_u, &val_u) in &db_acc.storage {
            let sh: [u8; 32] = keccak256(slot_u.to_be_bytes::<32>()).into();
            if val_u.is_zero() {
                st_trie.remove(&sh, None).unwrap();
            } else {
                let vbe = val_u.to_be_bytes::<32>();
                st_trie.insert(&sh, rlp_storage_val(&vbe), None).unwrap();
            }
        }
        let code_hash: [u8; 32] = if db_acc.info.code_hash.is_zero() {
            empty_code
        } else {
            db_acc.info.code_hash.into()
        };
        // EIP-161 state-clearing rule: never insert empty accounts (`nonce=0, balance=0, code=EMPTY`)
        // into the canonical Ethereum State Merkle Patricia Trie!
        if db_acc.info.nonce == 0 && db_acc.info.balance.is_zero() && code_hash == empty_code {
            full_state_trie
                .remove(keccak256(addr_bytes).as_slice(), None)
                .unwrap();
            continue;
        }
        let tacc = TrieAccount {
            nonce: db_acc.info.nonce,
            balance_be: db_acc.info.balance.to_be_bytes::<32>(),
            storage_root: st_trie.root_hash(),
            code_hash,
        };
        full_state_trie
            .insert(keccak256(addr_bytes).as_slice(), tacc.rlp_encode(), None)
            .unwrap();
    }

    let post_state_root = full_state_trie.root_hash();
    let transactions_root = ordered_trie_root(&raw_txs);
    let receipts_root = ordered_trie_root(&raw_receipts);
    let withdrawals_root = ordered_trie_root(&raw_withdrawals);

    let header = L1BlockHeader {
        parent_hash,
        ommers_hash: EMPTY_OMMER_ROOT_HASH,
        beneficiary,
        state_root: post_state_root,
        transactions_root,
        receipts_root,
        logs_bloom: block_bloom,
        difficulty: 0,
        number: block_number,
        gas_limit: 36_000_000,
        gas_used: cumulative_gas,
        timestamp,
        extra_data: b"MagnetarVM-Prague-L1".to_vec(),
        mix_hash,
        nonce: [0u8; 8],
        base_fee_per_gas: base_fee,
        withdrawals_root,
        blob_gas_used: 0,
        excess_blob_gas: 0,
        parent_beacon_block_root: [0x77; 32],
        requests_hash: Some([0x88; 32]),
    };
    let header_rlp = header.rlp_encode();

    let host_tx_hint_words_len = tx_sig_hint_words.len();
    let mut guest_hint_words = tx_sig_hint_words;
    guest_hint_words.extend_from_slice(&evm_precompile_hint_words);

    PreparedStatelessL1Fixture {
        label,
        input: StatelessL1BlockInput {
            chain_id,
            parent_header_rlp,
            header_rlp,
            raw_txs,
            raw_withdrawals,
            state_nodes,
            codes,
            accessed_accounts,
        },
        guest_hint_words,
        host_tx_hint_words_len,
        total_background_accounts: background_accounts,
        total_background_storage_slots: background_slots,
    }
}
