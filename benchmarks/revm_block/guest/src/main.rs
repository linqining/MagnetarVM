#![no_std]
#![no_main]

extern crate alloc;

mod block_exec;
mod sparse_mpt;
mod stateless_l1;

use magnetar_guest::{
    ec::{from_be_bytes, p256, ShortWeierstrassAffine},
    entrypoint, io, precompile,
};
use revm::precompile::{Crypto, PrecompileHalt};

entrypoint!(main);

/// Fast 64-bit word-unrolled Keccak-256 sponge (`rate = 136`, Ethereum `delim = 0x01`)
/// backed directly by MagnetarVM's `SYS_KECCAK_PERMUTE` (`0x0102`) coprocessor.
#[inline]
fn magnetar_keccak256(mut data: &[u8]) -> [u8; 32] {
    let mut state = [0u64; 25];
    while data.len() >= 136 {
        for lane in 0..17 {
            let off = lane * 8;
            let w = u64::from_le_bytes([
                data[off],
                data[off + 1],
                data[off + 2],
                data[off + 3],
                data[off + 4],
                data[off + 5],
                data[off + 6],
                data[off + 7],
            ]);
            state[lane] ^= w;
        }
        precompile::keccak_f1600(&mut state);
        data = &data[136..];
    }
    let mut tail = [0u8; 136];
    tail[..data.len()].copy_from_slice(data);
    tail[data.len()] ^= 0x01;
    tail[135] ^= 0x80;
    for lane in 0..17 {
        let off = lane * 8;
        let w = u64::from_le_bytes([
            tail[off],
            tail[off + 1],
            tail[off + 2],
            tail[off + 3],
            tail[off + 4],
            tail[off + 5],
            tail[off + 6],
            tail[off + 7],
        ]);
        state[lane] ^= w;
    }
    precompile::keccak_f1600(&mut state);

    let mut out = [0u8; 32];
    for lane in 0..4 {
        out[lane * 8..lane * 8 + 8].copy_from_slice(&state[lane].to_le_bytes());
    }
    out
}

/// Native `alloy-primitives` Keccak-256 hook (`features = ["native-keccak"]`),
/// routing every `keccak256` inside `revm` / `alloy-primitives` to MagnetarVM's
/// hardware `SYS_KECCAK_PERMUTE` (`0x0102`) GKR coprocessor.
#[no_mangle]
pub unsafe extern "C" fn native_keccak256(bytes: *const u8, len: usize, output: *mut u8) {
    let slice = if len == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(bytes, len)
    };
    let digest = magnetar_keccak256(slice);
    core::ptr::copy_nonoverlapping(digest.as_ptr(), output, 32);
}

/// Hardware-accelerated `revm::precompile::Crypto` provider for EVM precompiles:
/// - `0x01` (`ECRECOVER`): Stream-hinted 6D GLV-LLL `SYS_UINT256_MODMUL` (`~503` modmuls!) + fallback
/// - `0x02` (`SHA256`): `SYS_SHA256_COMPRESS` (`0x0101`)
/// - `0x100` (`P256VERIFY` / RIP-7212): `SYS_UINT256_MODMUL` (`0x0109`)
#[derive(Debug)]
struct MagnetarRevmCrypto;

impl Crypto for MagnetarRevmCrypto {
    #[inline]
    fn sha256(&self, input: &[u8]) -> [u8; 32] {
        precompile::sha256(input)
    }

    #[inline]
    fn secp256k1_ecrecover(
        &self,
        sig: &[u8; 64],
        recid: u8,
        msg: &[u8; 32],
    ) -> Result<[u8; 32], PrecompileHalt> {
        block_exec::magnetar_secp256k1_ecrecover_stream_hinted(
            sig,
            recid,
            msg,
            &mut io::remaining_words,
            &mut io::read_u64,
        )
        .ok_or(PrecompileHalt::Secp256k1RecoverFailed)
    }

    #[inline]
    fn secp256r1_verify_signature(&self, msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
        let mut r = [0u8; 32];
        let mut s = [0u8; 32];
        let mut qx = [0u8; 32];
        let mut qy = [0u8; 32];
        r.copy_from_slice(&sig[0..32]);
        s.copy_from_slice(&sig[32..64]);
        qx.copy_from_slice(&pk[0..32]);
        qy.copy_from_slice(&pk[32..64]);
        let pubkey = ShortWeierstrassAffine::new(from_be_bytes(&qx), from_be_bytes(&qy));
        p256::ecdsa_verify_prehashed(msg, &r, &s, &pubkey)
    }
}

fn main() {
    let _ = revm::install_crypto(MagnetarRevmCrypto);

    let witness_bytes = io::read_bytes();
    if witness_bytes.len() >= 8 && witness_bytes[..8] == stateless_l1::STATELESS_L1_WIRE_MAGIC {
        let l1_input = stateless_l1::decode_stateless_l1_input(&witness_bytes);
        let outcome = stateless_l1::validate_stateless_l1_block_streaming(
            &l1_input,
            &mut io::remaining_words,
            &mut io::read_u64,
        );
        io::commit_digest(&outcome.public_digest);
    } else {
        let witness = block_exec::decode_block_witness(&witness_bytes);
        let outcome = block_exec::execute_block_witness_streaming(&witness, &mut || {
            [io::read_u64(), io::read_u64(), io::read_u64(), io::read_u64()]
        });
        io::commit_digest(&outcome.public_digest);
    }
}
