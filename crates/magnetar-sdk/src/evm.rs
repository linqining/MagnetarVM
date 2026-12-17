//! EVM / Solidity settlement statement & ABI encoding bridge (`contracts/src/MagnetarVerifier.sol`).
//!
//! Maps a MagnetarVM `(rom_digest, initial_ram_digest, public_outputs_digest)` triple
//! to the canonical 253-bit BN254 scalar field public input used by `MagnetarVerifier.sol`.

use crate::{ProofBundle, VerifyingKey};
use sha2::{Digest, Sha256};

/// Domain separation tag matching `MagnetarVerifier.DOMAIN_TAG`.
pub const EVM_DOMAIN_TAG: &[u8] = b"magnetar-evm-v1";

/// Canonical MagnetarVM public statement ready for EVM outer-SNARK settlement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvmPublicStatement {
    pub rom_digest: [u8; 32],
    pub initial_ram_digest: [u8; 32],
    pub public_outputs_digest: [u8; 32],
}

impl EvmPublicStatement {
    /// Construct from a [`VerifyingKey`] and a verified [`ProofBundle`].
    pub fn from_vk_and_bundle(vk: &VerifyingKey, bundle: &ProofBundle) -> Self {
        Self {
            rom_digest: vk.rom_digest(),
            initial_ram_digest: vk.initial_ram_digest(),
            public_outputs_digest: *bundle.public_outputs.as_bytes(),
        }
    }

    /// Full 32-byte domain-separated statement hash:
    /// `SHA-256("magnetar-evm-v1" || rom_digest || initial_ram_digest || public_outputs_digest)`.
    pub fn statement_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(EVM_DOMAIN_TAG);
        h.update(self.rom_digest);
        h.update(self.initial_ram_digest);
        h.update(self.public_outputs_digest);
        h.finalize().into()
    }

    /// Canonical 253-bit BN254 scalar public input (big-endian 32 bytes, top 3 bits zeroed),
    /// matching `MagnetarVerifier.computePublicInput(...)` byte-for-byte.
    pub fn to_bn254_public_input(&self) -> [u8; 32] {
        let mut out = self.statement_hash();
        out[0] &= 0x1f; // clear top 3 bits -> strictly < 2^253 < BN254_R
        out
    }

    /// Encode the 3 × `bytes32` ABI arguments `(romDigest, initialRamDigest, publicOutputsDigest)`
    /// (96 bytes) for `IMagnetarVerifier.computePublicInput` / `verifyProof` prefix.
    pub fn encode_abi_statement(&self) -> [u8; 96] {
        let mut out = [0u8; 96];
        out[0..32].copy_from_slice(&self.rom_digest);
        out[32..64].copy_from_slice(&self.initial_ram_digest);
        out[64..96].copy_from_slice(&self.public_outputs_digest);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evm_bn254_public_input_clears_top_3_bits_and_matches_domain_sha256() {
        let stmt = EvmPublicStatement {
            rom_digest: [0x11; 32],
            initial_ram_digest: [0x22; 32],
            public_outputs_digest: [0x33; 32],
        };
        let pub_in = stmt.to_bn254_public_input();
        assert_eq!(pub_in[0] & 0xe0, 0, "top 3 bits must be zero (< 2^253)");

        let mut h = Sha256::new();
        h.update(b"magnetar-evm-v1");
        h.update([0x11; 32]);
        h.update([0x22; 32]);
        h.update([0x33; 32]);
        let mut expected: [u8; 32] = h.finalize().into();
        expected[0] &= 0x1f;
        assert_eq!(pub_in, expected);

        let abi = stmt.encode_abi_statement();
        assert_eq!(&abi[0..32], &[0x11; 32]);
        assert_eq!(&abi[32..64], &[0x22; 32]);
        assert_eq!(&abi[64..96], &[0x33; 32]);
    }
}
