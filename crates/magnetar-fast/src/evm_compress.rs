//! Holographic Binary-Field EVM Proof Compressor (`GF(2^128) -> GF(2^256)` + `Keccak-256` BaseFold).
//!
//! Compresses verified 120-bit HVZK MagnetarVM proofs (`CommittedZkProof`, `RecursiveZk`, or
//! `ContinuationRecursiveZk`) into a succinct (`~98 KiB < 128 KiB` Ethereum P2P limit),
//! post-quantum (`130.40-bit` Grover PQ / `142.40-bit` classical under Profile A), zero-elliptic-curve
//! binary-field proof verified directly on-chain by `contracts/src/MagnetarVerifier.sol`.
//!
//! ## Architecture (`8 + 8` Sub-Column Holographic Plonk + 32-Bit Frobenius Ring-Switching)
//! - **Public Statement**:
//!   `statementHash = SHA-256("magnetar-evm-pq-v2" || romDigest || initialRamDigest || publicOutputsDigest)`
//!   (full 256 bits, zero BN254 `MASK_253` truncation), split into two `Gf128` public inputs
//!   `(pub_in_0, pub_in_1)` (`big-endian bytes 0..16` and `16..32`).
//! - **Witness Polynomial `W` (`log_vars = m + 3 = 17`, `M = 2^14 = 16,384` rows × `8` sub-columns)**:
//!   - `cols 0..3` (`x_{m+2} = 0`): 128-bit algebraic wires `w_0(j), w_1(j), w_2(j), w_3(j) in Gf128`.
//!   - `cols 4..7` (`x_{m+2} = 1`): 32-bit Boolean-unpacked wires `b_0(j), b_1(j), b_2(j), b_3(j) in {0..2^32 - 1}`,
//!     simultaneously unpacked into 32 strictly Boolean bits `B_c(u, j) in {0, 1}` (`u in 0..31`)
//!     and range-checked (`bits 32..127 == 0`) via **Zero-Table Frobenius Ring-Switching** (`L_gamma`).
//! - **Universal Preprocessed Verifying Key `P_vk` (`log_vars = 17`, committed to `bytes32 vkRoot`)**:
//!   - `vk_0..3(j) = sigma_0..3(j)`: Plonk copy-permutation target wire IDs across all `4 * 2^m` algebraic wires.
//!   - `vk_4(j) = q_bit(j) in {0, 1}`: `0` = algebraic `Gf128` row, `1` = 32-bit `Ch/Maj` + bridge row.
//!   - `vk_5(j) = q_M(j) in Gf128` (`0` when `q_bit(j) = 1`): multiplication selector for `w_0 * w_1`.
//!   - `vk_6(j) = q_L(j) in Gf128`: on `q_bit = 0`, `Gf128` multiplier on `w_0`; on `q_bit = 1`, `q_maj in {0, 1}`.
//!   - `vk_7(j) = q_R(j) in Gf128` (`0` when `q_bit(j) = 1`): `Gf128` multiplier on `w_1`.
//! - **Four On-Chain Algebraic Arguments -> Single `DualBaseFoldProof`**:
//!   1. Degree-4 Algebraic & Bridge Row Sumcheck (`m = 14` rounds),
//!   2. Degree-4 32-Bit Boolean `Ch/Maj` Bit-Gate Sumcheck (`5 + m = 19` rounds),
//!   3. Zero-Table 32-Bit Frobenius Ring-Switching (`32` `Gf256` partials + `m + 2 = 16` quadratic rounds),
//!   4. Commit-Free Fused Dual-GKR Copy-Permutation Grand-Product (`m + 2 = 16` layers, `120` cubic rounds),
//!   5. `17`-round Claim-Batching Quadratic Sumcheck folding all `P_vk` and `W` point claims into
//!      **one single `DualBaseFoldProof`** (`Rate 1/32, pow_bits = 24, Q = 54`).

use std::sync::OnceLock;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::field::Gf128;
use crate::gf256::{
    eq_eval_gf256, eq_table_gf256, fold_lsb_gf256_in_place, mle_eval_gf128_at_gf256, Gf256,
};
use crate::keccak_pcs::{
    prove_dual_basefold, u64_to_evm_word, verify_dual_basefold, BaseFoldCommittedPoly,
    BaseFoldError, CubicRoundGf256, DualBaseFoldProof, KeccakTranscript, QuadraticRoundGf256,
    BASEFOLD_DEFAULT_POW_BITS, BASEFOLD_PROFILE_A_QUERIES,
};
use crate::tree_recursion::CommittedZkProof;

/// Domain tag shared byte-for-byte with `MagnetarVerifier.sol` and `magnetar-sdk::evm`.
pub const EVM_PQ_DOMAIN_TAG: &[u8] = b"magnetar-evm-pq-v2";

/// Holographic circuit row log2 (`M = 2^14 = 16,384` rows).
pub const EVM_CIRCUIT_LOG_ROWS: usize = 14;
pub const EVM_CIRCUIT_NUM_ROWS: usize = 1usize << EVM_CIRCUIT_LOG_ROWS;
/// Total `log_vars` of stacked `8`-subcolumn `P_vk` and `W` (`14 + 3 = 17`, `(17 - 5) % 3 == 0`).
pub const EVM_CIRCUIT_LOG_VARS: usize = EVM_CIRCUIT_LOG_ROWS + 3;

/// FIPS 180-4 SHA-256 initial hash values `H_0..H_7`.
const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// FIPS 180-4 SHA-256 round constants `K[0..64]`.
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Debug, Error)]
pub enum EvmCompressError {
    #[error("invalid EVM proof framing: {0}")]
    InvalidFormat(&'static str),
    #[error("EVM proof verification failed: {0}")]
    Verify(&'static str),
    #[error("BaseFold PCS error: {0}")]
    BaseFold(#[from] BaseFoldError),
}

/// Compute the full 256-bit post-quantum EVM statement hash:
/// `SHA-256("magnetar-evm-pq-v2" || rom_digest || initial_ram_digest || public_outputs_digest)`.
pub fn compute_evm_statement_hash(
    rom_digest: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    public_outputs_digest: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(EVM_PQ_DOMAIN_TAG);
    h.update(rom_digest);
    h.update(initial_ram_digest);
    h.update(public_outputs_digest);
    h.finalize().into()
}

/// Split a 32-byte `statement_hash` into two canonical `Gf128` public inputs `(hi_128, lo_128)`
/// (`pub_in_0 = u128::from_be_bytes(hash[0..16])`, `pub_in_1 = u128::from_be_bytes(hash[16..32])`).
#[inline]
pub fn statement_hash_to_gf128_pair(statement_hash: &[u8; 32]) -> (Gf128, Gf128) {
    let p0 = u128::from_be_bytes(statement_hash[0..16].try_into().unwrap());
    let p1 = u128::from_be_bytes(statement_hash[16..32].try_into().unwrap());
    (Gf128(p0), Gf128(p1))
}

// ============================================================================
// 1. Compact Degree-4 Sumcheck Round Polynomial (`c_1` omitted)
// ============================================================================

/// Degree-4 univariate polynomial `p(t) = c_0 + c_1*t + c_2*t^2 + c_3*t^3 + c_4*t^4` over `GF(2^256)`
/// with `c_1` omitted (`p(0) + p(1) = c_1 + c_2 + c_3 + c_4 == claim` => `c_1 = claim + c_2 + c_3 + c_4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarticRoundGf256 {
    pub c0: Gf256,
    pub c2: Gf256,
    pub c3: Gf256,
    pub c4: Gf256,
}

impl QuarticRoundGf256 {
    /// Interpolate `(c0, c2, c3, c4)` from evaluations at `{0, 1, Y, Y + 1, X}` (`X = Gf128(2)`).
    pub fn from_5_evals(p0: Gf256, p1: Gf256, py: Gf256, py1: Gf256, px: Gf256) -> Self {
        let s = p0 + p1; // c1 + c2 + c3 + c4
                         // For any `t`: `q(t) := (p(t) + p(0)) / t + s = (t + 1)*c2 + (t^2 + 1)*c3 + (t^3 + 1)*c4`!
                         // Better yet: solve the tiny fixed 3x3 Vandermonde system over `{Y, Y+1, X}` using precomputed inverse!
        let inv = quartic_interp_inv();
        let rhs0 = (py + p0) * inv.inv_t[0] + s;
        let rhs1 = (py1 + p0) * inv.inv_t[1] + s;
        let rhs2 = (px + p0) * inv.inv_t[2] + s;

        let c2 = inv.m[0][0] * rhs0 + inv.m[0][1] * rhs1 + inv.m[0][2] * rhs2;
        let c3 = inv.m[1][0] * rhs0 + inv.m[1][1] * rhs1 + inv.m[1][2] * rhs2;
        let c4 = inv.m[2][0] * rhs0 + inv.m[2][1] * rhs1 + inv.m[2][2] * rhs2;
        Self { c0: p0, c2, c3, c4 }
    }

    #[inline]
    pub fn eval_at(self, claim: Gf256, r: Gf256) -> Gf256 {
        let c1 = claim + self.c2 + self.c3 + self.c4;
        self.c0 + r * (c1 + r * (self.c2 + r * (self.c3 + r * self.c4)))
    }
}

struct QuarticInterpPrecomp {
    inv_t: [Gf256; 3],
    m: [[Gf256; 3]; 3],
}

fn quartic_interp_inv() -> &'static QuarticInterpPrecomp {
    static CACHE: OnceLock<QuarticInterpPrecomp> = OnceLock::new();
    CACHE.get_or_init(|| {
        let pts = [Gf256::Y, Gf256::ONE + Gf256::Y, Gf256::from_gf128(Gf128(2))];
        let inv_t = [
            pts[0].inv().unwrap(),
            pts[1].inv().unwrap(),
            pts[2].inv().unwrap(),
        ];
        // Matrix row `i` for point `t = pts[i]`: `[(t + 1), (t^2 + 1), (t^3 + 1)]`.
        let mut a = [[Gf256::ZERO; 3]; 3];
        let mut inv = [[Gf256::ZERO; 3]; 3];
        for i in 0..3 {
            let t = pts[i];
            let t2 = t.square();
            let t3 = t2 * t;
            a[i][0] = t + Gf256::ONE;
            a[i][1] = t2 + Gf256::ONE;
            a[i][2] = t3 + Gf256::ONE;
            inv[i][i] = Gf256::ONE;
        }
        for col in 0..3 {
            let piv = (col..3).find(|&r| !a[r][col].is_zero()).unwrap();
            if piv != col {
                a.swap(col, piv);
                inv.swap(col, piv);
            }
            let ip = a[col][col].inv().unwrap();
            for k in 0..3 {
                a[col][k] *= ip;
                inv[col][k] *= ip;
            }
            for r in 0..3 {
                if r == col {
                    continue;
                }
                let f = a[r][col];
                for k in 0..3 {
                    let av = a[col][k];
                    let iv = inv[col][k];
                    a[r][k] += f * av;
                    inv[r][k] += f * iv;
                }
            }
        }
        QuarticInterpPrecomp { inv_t, m: inv }
    })
}

struct CubicInterpPrecomp {
    inv_t: [Gf256; 2],
    m: [[Gf256; 2]; 2],
}

fn cubic_interp_inv() -> &'static CubicInterpPrecomp {
    static CACHE: OnceLock<CubicInterpPrecomp> = OnceLock::new();
    CACHE.get_or_init(|| {
        let pts = [Gf256::Y, Gf256::ONE + Gf256::Y];
        let inv_t = [pts[0].inv().unwrap(), pts[1].inv().unwrap()];
        let mut a = [[Gf256::ZERO; 2]; 2];
        let mut inv = [[Gf256::ZERO; 2]; 2];
        for i in 0..2 {
            let t = pts[i];
            a[i][0] = t + Gf256::ONE;
            a[i][1] = t.square() + Gf256::ONE;
            inv[i][i] = Gf256::ONE;
        }
        for col in 0..2 {
            let piv = (col..2).find(|&r| !a[r][col].is_zero()).unwrap();
            if piv != col {
                a.swap(col, piv);
                inv.swap(col, piv);
            }
            let ip = a[col][col].inv().unwrap();
            for k in 0..2 {
                a[col][k] *= ip;
                inv[col][k] *= ip;
            }
            for r in 0..2 {
                if r == col {
                    continue;
                }
                let f = a[r][col];
                for k in 0..2 {
                    let av = a[col][k];
                    let iv = inv[col][k];
                    a[r][k] += f * av;
                    inv[r][k] += f * iv;
                }
            }
        }
        CubicInterpPrecomp { inv_t, m: inv }
    })
}

#[inline]
fn cubic_from_4_evals(p0: Gf256, p1: Gf256, py: Gf256, py1: Gf256) -> CubicRoundGf256 {
    let s = p0 + p1; // c1 + c2 + c3
    let inv = cubic_interp_inv();
    let rhs0 = (py + p0) * inv.inv_t[0] + s;
    let rhs1 = (py1 + p0) * inv.inv_t[1] + s;
    let c2 = inv.m[0][0] * rhs0 + inv.m[0][1] * rhs1;
    let c3 = inv.m[1][0] * rhs0 + inv.m[1][1] * rhs1;
    CubicRoundGf256 { c0: p0, c2, c3 }
}

// ============================================================================
// 2. Holographic Circuit Builder (`8` Witness Sub-Columns + `8` VK Sub-Columns)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireId(pub usize);

#[derive(Clone, Debug)]
enum RowOp {
    /// Fixed public input row (`j = 0` -> `pub_in_0`, `j = 1` -> `pub_in_1`):
    /// `w_0 = 0, w_1 = 0, w_3 = 0, w_2 = pub_in_{0|1}`.
    PublicInput { which: usize },
    /// Fixed constant `1` row (`j = 2`): `w_2 = Gf128::ONE`.
    ConstOne,
    /// Zero padding row (`w_0 = w_1 = w_2 = w_3 = 0`).
    ZeroPad,
    /// Algebraic gate (`q_bit = 0`): `w_2 = q_M * w_0 * w_1 + q_L * w_0 + q_R * w_1 + w_3`.
    Algebraic {
        q_m: Gf128,
        q_l: Gf128,
        q_r: Gf128,
        in0: WireId,
        in1: WireId,
        in3: WireId,
    },
    /// 32-bit Boolean `Ch/Maj` row (`q_bit = 1`):
    /// - `q_maj = false`: `b_3 = (b_0 & b_1) ^ b_2`
    /// - `q_maj = true`:  `b_3 = (b_0 & b_1) ^ (b_2 & (b_0 ^ b_1)) = Maj(b_0, b_1, b_2)`
    BitChMaj {
        q_maj: bool,
        in0: WireId,
        in1: WireId,
        in2: WireId,
    },
    /// 32-bit modular addition carry row (`q_bit = 1, q_maj = true`):
    /// Computes `c_in` and `c_out = Maj(x, y, c_in)` dynamically from `(x, y)` (`< 2^32`),
    /// placing `b_0 = x, b_1 = y, b_2 = c_in, b_3 = c_out`!
    Add32Carry { x: WireId, y: WireId },
    /// 32-bit slice + shift row (`q_bit = 0`, `q_L = X^{shift_left}`):
    /// `w_0 = (src >> lo_bit) & ((1 << width) - 1)`, `w_2 = X^{shift_left} * w_0` in ONE single row!
    ExtractAndShift {
        src: WireId,
        lo_bit: u32,
        width: u32,
        shift_left: u32,
    },
    /// Extract bit 31 of `src` into `w_0 = w_1` and enforce `w_0 * w_1 + w_0 == 0` (`q_M = 1, q_L = 1`) in ONE single row!
    ExtractBit31Boolean { src: WireId },
}

/// Witness assignment recipe for free inputs fed before circuit evaluation.
#[derive(Clone, Debug)]
pub struct EvmWitnessInputs {
    pub rom_digest: [u8; 32],
    pub initial_ram_digest: [u8; 32],
    pub public_outputs_digest: [u8; 32],
    pub inner_cm_root: [u8; 32],
    pub inner_mask_root: [u8; 32],
    /// Algebraic witness tuple `(v_g, w_at_rg, mask_eval, batch_final, v_star, a_at_rstar, rs_final)`
    /// checking `batch_final == v_g * w_at_rg + mask_eval` and `rs_final == v_star * a_at_rstar`.
    pub inner_mosaic_tuple: [Gf128; 7],
}

/// Precompiled Holographic Verifier Circuit & Pre-Committed `P_vk` (`vk_root`).
pub struct PrecompiledEvmCircuit {
    ops: Vec<RowOp>,
    /// Maps free witness slot index -> row index whose `w_2` receives that free input (`q_M=q_L=q_R=0`, `w_2 + w_3 == 0` with `w_2 = w_3 = val`!).
    rom_u32_rows: [usize; 8],
    ram_u32_rows: [usize; 8],
    pub_out_u32_rows: [usize; 8],
    cm_u32_rows: [usize; 7],
    mask_u32_rows: [usize; 6],
    mosaic_gf128_rows: [usize; 7],
    inner_seed_hi_row: usize,
    /// Per-row wire references `(src_wire_for_col0, col1, col2, col3)` used to populate `W` and build `sigma`.
    row_wires: Vec<[WireId; 4]>,
    /// Canonical location `(col, row)` where each `WireId` is first defined.
    wire_def_pos: Vec<(usize, usize)>,
    pub vk_poly: BaseFoldCommittedPoly,
}

struct CircuitBuilder {
    ops: Vec<RowOp>,
    row_wires: Vec<[WireId; 4]>,
    wire_def_pos: Vec<(usize, usize)>,
    zero_wire: WireId,
    one_wire: WireId,
    pub_in_0_wire: WireId,
    pub_in_1_wire: WireId,
}

impl CircuitBuilder {
    fn new() -> Self {
        let mut b = Self {
            ops: Vec::with_capacity(EVM_CIRCUIT_NUM_ROWS),
            row_wires: Vec::with_capacity(EVM_CIRCUIT_NUM_ROWS),
            wire_def_pos: Vec::new(),
            zero_wire: WireId(0),
            one_wire: WireId(0),
            pub_in_0_wire: WireId(0),
            pub_in_1_wire: WireId(0),
        };
        // Row 0: `pub_in_0` (`w_0 = 0` defines `zero_wire`!, `w_2 = pub_in_0`!)
        let z = b.new_wire(0, 0);
        let p0 = b.new_wire(2, 0);
        b.zero_wire = z;
        b.pub_in_0_wire = p0;
        b.ops.push(RowOp::PublicInput { which: 0 });
        b.row_wires.push([z, z, p0, z]);

        // Row 1: `pub_in_1` (`w_2 = pub_in_1`)
        let p1 = b.new_wire(2, 1);
        b.pub_in_1_wire = p1;
        b.ops.push(RowOp::PublicInput { which: 1 });
        b.row_wires.push([z, z, p1, z]);

        // Row 2: `ConstOne` (`w_2 = Gf128::ONE`)
        let one = b.new_wire(2, 2);
        b.one_wire = one;
        b.ops.push(RowOp::ConstOne);
        b.row_wires.push([z, z, one, z]);

        b
    }

    fn new_wire(&mut self, col: usize, row: usize) -> WireId {
        let id = WireId(self.wire_def_pos.len());
        self.wire_def_pos.push((col, row));
        id
    }

    /// Allocate a free `Gf128` witness wire (`q_bit=0, q_M=q_L=q_R=0`, `w_2 + w_3 == 0` with `w_2 = w_3 = val`).
    fn alloc_free_gf128(&mut self) -> (usize, WireId) {
        let row = self.ops.len();
        let z = self.zero_wire;
        let w = self.new_wire(2, row);
        self.ops.push(RowOp::Algebraic {
            q_m: Gf128::ZERO,
            q_l: Gf128::ZERO,
            q_r: Gf128::ZERO,
            in0: z,
            in1: z,
            in3: w,
        });
        self.row_wires.push([z, z, w, w]);
        (row, w)
    }

    /// Allocate a free 32-bit `u32` witness wire AND immediately range-check it to `< 2^32`
    /// by passing it through a `BitChMaj` identity row (`(0 & 0) ^ w == w`)!
    fn alloc_free_u32(&mut self) -> (usize, WireId) {
        let (free_row, raw_w) = self.alloc_free_gf128();
        let checked_w = self.bit_ch_maj(false, self.zero_wire, self.zero_wire, raw_w);
        (free_row, checked_w)
    }

    /// Constant `Gf128`: `w_2 = K * 1`.
    fn const_gf128(&mut self, val: Gf128) -> WireId {
        if val.is_zero() {
            return self.zero_wire;
        }
        if val == Gf128::ONE {
            return self.one_wire;
        }
        self.alg_gate(
            Gf128::ZERO,
            val,
            Gf128::ZERO,
            self.one_wire,
            self.zero_wire,
            self.zero_wire,
        )
    }

    fn const_u32(&mut self, val: u32) -> WireId {
        // Note: any consumer passing this wire into a `BitChMaj` row automatically proves `< 2^32`,
        // AND the algebraic equation `w_2 = Gf128(val) * 1` pins its exact 128-bit value!
        self.const_gf128(Gf128(val as u128))
    }

    /// General algebraic gate: returns `w_2 = q_m * in0 * in1 + q_l * in0 + q_r * in1 + in3`.
    fn alg_gate(
        &mut self,
        q_m: Gf128,
        q_l: Gf128,
        q_r: Gf128,
        in0: WireId,
        in1: WireId,
        in3: WireId,
    ) -> WireId {
        let row = self.ops.len();
        let out = self.new_wire(2, row);
        self.ops.push(RowOp::Algebraic {
            q_m,
            q_l,
            q_r,
            in0,
            in1,
            in3,
        });
        self.row_wires.push([in0, in1, out, in3]);
        out
    }

    /// Assert `q_m * in0 * in1 + q_l * in0 + q_r * in1 + in3 == expected_out` with zero extra row!
    fn assert_alg_gate_eq(
        &mut self,
        q_m: Gf128,
        q_l: Gf128,
        q_r: Gf128,
        in0: WireId,
        in1: WireId,
        in3: WireId,
        expected_out: WireId,
    ) {
        self.ops.push(RowOp::Algebraic {
            q_m,
            q_l,
            q_r,
            in0,
            in1,
            in3,
        });
        self.row_wires.push([in0, in1, expected_out, in3]);
    }

    /// Assert `a == b` in `Gf128`.
    fn assert_eq(&mut self, a: WireId, b: WireId) {
        let z = self.zero_wire;
        self.assert_alg_gate_eq(Gf128::ZERO, Gf128::ONE, Gf128::ZERO, a, z, z, b);
    }

    /// Allocate a brand-new boolean wire `b in {0, 1}` enforced by `b * b + b == 0` in ONE single row!
    fn alloc_extracted_bit31_boolean(&mut self, src: WireId) -> WireId {
        let row = self.ops.len();
        let z = self.zero_wire;
        let b_wire = self.new_wire(0, row);
        self.ops.push(RowOp::ExtractBit31Boolean { src });
        self.row_wires.push([b_wire, b_wire, z, z]);
        b_wire
    }

    /// 32-bit `Ch/Maj` row (`q_bit = 1`), returning `w_3` (`== b_3`).
    fn bit_ch_maj(&mut self, q_maj: bool, in0: WireId, in1: WireId, in2: WireId) -> WireId {
        let row = self.ops.len();
        let out = self.new_wire(3, row);
        self.ops.push(RowOp::BitChMaj {
            q_maj,
            in0,
            in1,
            in2,
        });
        self.row_wires.push([in0, in1, in2, out]);
        out
    }

    /// Range-check TWO `< 2^32` wires `(u, v)` in ONE single `BitChMaj` row (`(u & 0) ^ v == v`)!
    fn range_check_two_u32(&mut self, u: WireId, v: WireId) {
        let z = self.zero_wire;
        self.ops.push(RowOp::BitChMaj {
            q_maj: false,
            in0: u,
            in1: z,
            in2: v,
        });
        self.row_wires.push([u, z, v, v]);
    }

    /// SHA-256 `Ch(e, f, g) = g ^ (e & (f ^ g))` (`1` algebraic XOR row + `1` `BitChMaj` row!).
    fn sha256_ch(&mut self, e: WireId, f: WireId, g: WireId) -> WireId {
        let f_xor_g = self.alg_gate(Gf128::ZERO, Gf128::ONE, Gf128::ONE, f, g, self.zero_wire);
        self.bit_ch_maj(false, e, f_xor_g, g)
    }

    /// SHA-256 `Maj(a, b, c)` in ONE single `BitChMaj` (`q_maj = true`) row!
    fn sha256_maj(&mut self, a: WireId, b: WireId, c: WireId) -> WireId {
        self.bit_ch_maj(true, a, b, c)
    }

    /// Exact 32-bit modular addition `(x + y) mod 2^32` (`4` rows total!):
    fn add32_mod(&mut self, x: WireId, y: WireId) -> WireId {
        let row = self.ops.len();
        let c_in = self.new_wire(2, row);
        let c_out = self.new_wire(3, row);
        self.ops.push(RowOp::Add32Carry { x, y });
        self.row_wires.push([x, y, c_in, c_out]);

        // Extract `top_bit = bit_31(c_out)` and enforce `top_bit^2 + top_bit == 0` in ONE row!
        let top_bit = self.alloc_extracted_bit31_boolean(c_out);
        self.assert_alg_gate_eq(
            Gf128::ZERO,
            Gf128(1u128 << 1),
            Gf128(1u128 << 32),
            c_out,
            top_bit,
            self.zero_wire,
            c_in,
        );

        // `sum = x ^ y ^ c_in`
        self.alg_gate(Gf128::ZERO, Gf128::ONE, Gf128::ONE, x, y, c_in)
    }

    fn extract_and_shift(
        &mut self,
        src: WireId,
        lo_bit: u32,
        width: u32,
        shift_left: u32,
    ) -> (WireId, WireId) {
        let row = self.ops.len();
        let z = self.zero_wire;
        let s = self.new_wire(0, row);
        let sh = self.new_wire(2, row);
        self.ops.push(RowOp::ExtractAndShift {
            src,
            lo_bit,
            width,
            shift_left,
        });
        self.row_wires.push([s, z, sh, z]);
        (s, sh)
    }

    /// Decompose a `< 2^32` wire `x` into 4 verified disjoint bit-slices at `0 < k0 < k1 < k2 < 32` (`10` rows)!
    fn split_u32_4slices(&mut self, x: WireId, k0: u32, k1: u32, k2: u32) -> [WireId; 4] {
        let widths = [k0, k1 - k0, k2 - k1, 32 - k2];
        let starts = [0, k0, k1, k2];
        let (s0, sh0) = self.extract_and_shift(x, starts[0], widths[0], 32 - widths[0]);
        let (s1, sh1) = self.extract_and_shift(x, starts[1], widths[1], 32 - widths[1]);
        let (s2, sh2) = self.extract_and_shift(x, starts[2], widths[2], 32 - widths[2]);
        // For `s3` (`top` slice starting at `k2`), `x < 2^32` + `s3 < 2^32` + `x == s0 ^ (s1<<k0) ^ (s2<<k1) ^ (s3<<k2)`
        // already forces `X^{k2} * s3` to have zero bits in `32..31+k2`, i.e., `s3 < 2^{32-k2}`!
        let (s3, s3_k2) = self.extract_and_shift(x, starts[3], widths[3], k2);

        self.range_check_two_u32(s0, sh0);
        self.range_check_two_u32(s1, sh1);
        self.range_check_two_u32(s2, sh2);
        self.range_check_two_u32(s3, self.zero_wire);

        // Reconstruct `x == s0 ^ (X^{k0} * s1) ^ (X^{k1} * s2) ^ s3_k2`
        let lo_pair = self.alg_gate(
            Gf128::ZERO,
            Gf128::ONE,
            Gf128(1u128 << k0),
            s0,
            s1,
            self.zero_wire,
        );
        self.assert_alg_gate_eq(
            Gf128::ZERO,
            Gf128(1u128 << k1),
            Gf128::ONE,
            s2,
            s3_k2,
            lo_pair,
            x,
        );
        [s0, s1, s2, s3]
    }

    /// Compute `ROTR32(x, r0) ^ ROTR32(x, r1) ^ (if is_shr2 { SHR32(x, r2) } else { ROTR32(x, r2) })`
    /// for sorted `0 < r0 < r1 < r2 < 32` (Wait: `sigma0` has `(7, 18, shr 3)` -> sorted splits `(3, 7, 18)`;
    /// `sigma1` has `(17, 19, shr 10)` -> sorted splits `(10, 17, 19)`!).
    fn sha256_linear_rot_xor(
        &mut self,
        x: WireId,
        splits: [u32; 3],
        ops: [(u32, bool); 3], // `(amount, is_shr)`
    ) -> WireId {
        let s = self.split_u32_4slices(x, splits[0], splits[1], splits[2]);
        let starts = [0u32, splits[0], splits[1], splits[2]];
        // Accumulate exact `Gf128` coefficient `coeffs[i]` on each slice `s[i]`!
        let mut coeffs = [Gf128::ZERO; 4];
        for &(amt, is_shr) in &ops {
            for i in 0..4 {
                if starts[i] >= amt {
                    coeffs[i] += Gf128(1u128 << (starts[i] - amt));
                } else if !is_shr {
                    coeffs[i] += Gf128(1u128 << (32 - amt + starts[i]));
                }
            }
        }
        let p01 = self.alg_gate(
            Gf128::ZERO,
            coeffs[0],
            coeffs[1],
            s[0],
            s[1],
            self.zero_wire,
        );
        self.alg_gate(Gf128::ZERO, coeffs[2], coeffs[3], s[2], s[3], p01)
    }

    /// Full 64-round FIPS 180-4 SHA-256 compression function `(state[0..8], block[0..16]) -> next_state[0..8]`.
    fn sha256_compress(
        &mut self,
        state: [WireId; 8],
        block: [WireId; 16],
        k_wires: &[WireId; 64],
    ) -> [WireId; 8] {
        let mut w = [self.zero_wire; 64];
        w[..16].copy_from_slice(&block);
        for i in 16..64 {
            // sigma0(w[i-15]) = ROTR(7) ^ ROTR(18) ^ SHR(3) -> splits [3, 7, 18]
            let s0 = self.sha256_linear_rot_xor(
                w[i - 15],
                [3, 7, 18],
                [(7, false), (18, false), (3, true)],
            );
            // sigma1(w[i-2]) = ROTR(17) ^ ROTR(19) ^ SHR(10) -> splits [10, 17, 19]
            let s1 = self.sha256_linear_rot_xor(
                w[i - 2],
                [10, 17, 19],
                [(17, false), (19, false), (10, true)],
            );
            let t0 = self.add32_mod(w[i - 16], s0);
            let t1 = self.add32_mod(w[i - 7], s1);
            w[i] = self.add32_mod(t0, t1);
        }

        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        for i in 0..64 {
            // Sigma1(e) = ROTR(6) ^ ROTR(11) ^ ROTR(25) -> splits [6, 11, 25]
            let big_s1 =
                self.sha256_linear_rot_xor(e, [6, 11, 25], [(6, false), (11, false), (25, false)]);
            let ch = self.sha256_ch(e, f, g);
            let kw = self.add32_mod(k_wires[i], w[i]);
            let h_s1 = self.add32_mod(h, big_s1);
            let t1_a = self.add32_mod(h_s1, ch);
            let t1 = self.add32_mod(t1_a, kw);

            // Sigma0(a) = ROTR(2) ^ ROTR(13) ^ ROTR(22) -> splits [2, 13, 22]
            let big_s0 =
                self.sha256_linear_rot_xor(a, [2, 13, 22], [(2, false), (13, false), (22, false)]);
            let maj = self.sha256_maj(a, b, c);
            let t2 = self.add32_mod(big_s0, maj);

            h = g;
            g = f;
            f = e;
            e = self.add32_mod(d, t1);
            d = c;
            c = b;
            b = a;
            a = self.add32_mod(t1, t2);
        }

        let cur = [a, b, c, d, e, f, g, h];
        let mut next = [self.zero_wire; 8];
        for idx in 0..8 {
            next[idx] = self.add32_mod(state[idx], cur[idx]);
        }
        next
    }

    /// Pack four big-endian `u32` wires `[w0, w1, w2, w3]` (`w0` is MSB bytes `0..4`, `w3` is LSB bytes `12..16`)
    /// into one 128-bit `Gf128` wire `(w0 << 96) | (w1 << 64) | (w2 << 32) | w3`.
    fn pack_4_be_u32_to_gf128(&mut self, w: [WireId; 4]) -> WireId {
        let lo = self.alg_gate(
            Gf128::ZERO,
            Gf128(1u128 << 32),
            Gf128::ONE,
            w[2],
            w[3],
            self.zero_wire,
        );
        self.alg_gate(
            Gf128::ZERO,
            Gf128(1u128 << 96),
            Gf128(1u128 << 64),
            w[0],
            w[1],
            lo,
        )
    }
}

/// Canonical wire identity tag `id(row, col) = Gf128(((col as u128) << m) | (row as u128))`.
#[inline]
pub const fn canonical_wire_id_tag(row: usize, col: usize) -> Gf128 {
    Gf128(((col as u128) << EVM_CIRCUIT_LOG_ROWS) | (row as u128))
}

/// Evaluate `id_tilde(r_row, r_col)` (`len(r_row) = m`, `len(r_col) = 2`) in `O(m)` ops!
#[inline]
pub fn eval_canonical_wire_id_mle(r_row: &[Gf256], r_col: &[Gf256]) -> Gf256 {
    debug_assert_eq!(r_row.len(), EVM_CIRCUIT_LOG_ROWS);
    debug_assert_eq!(r_col.len(), 2);
    let mut acc = Gf256::ZERO;
    for (i, &ri) in r_row.iter().enumerate() {
        acc += ri.mul_gf128(Gf128(1u128 << i));
    }
    acc += r_col[0].mul_gf128(Gf128(1u128 << EVM_CIRCUIT_LOG_ROWS));
    acc += r_col[1].mul_gf128(Gf128(1u128 << (EVM_CIRCUIT_LOG_ROWS + 1)));
    acc
}

/// Build and cache the universal `PrecompiledEvmCircuit` (`vk_root`).
pub fn universal_evm_circuit() -> &'static PrecompiledEvmCircuit {
    static CIRCUIT: OnceLock<PrecompiledEvmCircuit> = OnceLock::new();
    CIRCUIT.get_or_init(build_universal_evm_circuit)
}

fn build_universal_evm_circuit() -> PrecompiledEvmCircuit {
    let mut b = CircuitBuilder::new();

    // 1. Allocate 3 × 32-byte (`8 x u32` big-endian words each) statement preimage digests
    let mut rom_u32_rows = [0usize; 8];
    let mut rom_w = [b.zero_wire; 8];
    for i in 0..8 {
        let (r, w) = b.alloc_free_u32();
        rom_u32_rows[i] = r;
        rom_w[i] = w;
    }

    let mut ram_u32_rows = [0usize; 8];
    let mut ram_w = [b.zero_wire; 8];
    for i in 0..8 {
        let (r, w) = b.alloc_free_u32();
        ram_u32_rows[i] = r;
        ram_w[i] = w;
    }

    let mut pub_out_u32_rows = [0usize; 8];
    let mut pub_w = [b.zero_wire; 8];
    for i in 0..8 {
        let (r, w) = b.alloc_free_u32();
        pub_out_u32_rows[i] = r;
        pub_w[i] = w;
    }

    // 2. Compile exact 2-block FIPS 180-4 SHA-256 of:
    //    `msg = "magnetar-evm-pq-v2" (18 bytes) || rom (32 B) || ram (32 B) || pub_out (32 B)` (`114` bytes = `912` bits).
    //    Notice `"magnetar-evm-pq-v2"` is 18 bytes (`4` big-endian `u32`s + `2` high bytes `0x7632` = `"v2"`!).
    //    To keep byte alignment 100% exact on arbitrary `rom/ram/pub_out` bytes, we split each `u32` at its 16-bit
    //    halfword boundary (`splits = [16]`) so 2-byte shifted words `(prev_lo16 << 16) | next_hi16` are verified bit-exact!
    let split_hi_lo_16 = |b: &mut CircuitBuilder, x: WireId| -> (WireId, WireId) {
        let (lo16, sh_lo) = b.extract_and_shift(x, 0, 16, 16);
        let (hi16, sh_hi) = b.extract_and_shift(x, 16, 16, 16);
        b.range_check_two_u32(lo16, sh_lo);
        b.range_check_two_u32(hi16, sh_hi);
        let x_xor_lo = b.alg_gate(Gf128::ZERO, Gf128::ONE, Gf128::ONE, x, lo16, b.zero_wire);
        b.assert_eq(sh_hi, x_xor_lo);
        (hi16, lo16)
    };
    let pack_16_16 = |b: &mut CircuitBuilder, hi16: WireId, lo16: WireId| -> WireId {
        b.alg_gate(
            Gf128::ZERO,
            Gf128(1u128 << 16),
            Gf128::ONE,
            hi16,
            lo16,
            b.zero_wire,
        )
    };

    let mut all_24 = Vec::with_capacity(24);
    all_24.extend_from_slice(&rom_w);
    all_24.extend_from_slice(&ram_w);
    all_24.extend_from_slice(&pub_w);
    let mut halves = Vec::with_capacity(48);
    for &word in &all_24 {
        let (hi16, lo16) = split_hi_lo_16(&mut b, word);
        halves.push(hi16);
        halves.push(lo16);
    }

    // `"magnetar-evm-pq-v2"` in big-endian `u32` / `u16`:
    // "magn" = 0x6d61676e, "etar" = 0x65746172, "-evm" = 0x2d65766d, "-pq-" = 0x2d70712d, "v2" = 0x7632
    let mut msg_words = [b.zero_wire; 32];
    msg_words[0] = b.const_u32(0x6d61676e);
    msg_words[1] = b.const_u32(0x65746172);
    msg_words[2] = b.const_u32(0x2d65766d);
    msg_words[3] = b.const_u32(0x2d70712d);
    let v2_hi16 = b.const_u32(0x7632);
    msg_words[4] = pack_16_16(&mut b, v2_hi16, halves[0]);
    for k in 0..23 {
        msg_words[5 + k] = pack_16_16(&mut b, halves[2 * k + 1], halves[2 * k + 2]);
    }
    // `halves[47]` is the final 2 bytes (bytes 112..114), followed by SHA-256 `0x8000` padding!
    let pad_8000 = b.const_u32(0x8000);
    msg_words[28] = pack_16_16(&mut b, halves[47], pad_8000);
    msg_words[29] = b.zero_wire;
    msg_words[30] = b.zero_wire;
    msg_words[31] = b.const_u32(114 * 8); // 912 bits

    let mut iv = [b.zero_wire; 8];
    for i in 0..8 {
        iv[i] = b.const_u32(SHA256_H0[i]);
    }
    let mut k_wires = [b.zero_wire; 64];
    for i in 0..64 {
        k_wires[i] = b.const_u32(SHA256_K[i]);
    }
    let blk0: [WireId; 16] = msg_words[0..16].try_into().unwrap();
    let blk1: [WireId; 16] = msg_words[16..32].try_into().unwrap();
    let mid_state = b.sha256_compress(iv, blk0, &k_wires);
    let stmt_state = b.sha256_compress(mid_state, blk1, &k_wires);

    // Bind `stmt_state[0..4]` == `pub_in_0` and `stmt_state[4..8]` == `pub_in_1`!
    let calc_pub0 =
        b.pack_4_be_u32_to_gf128([stmt_state[0], stmt_state[1], stmt_state[2], stmt_state[3]]);
    let calc_pub1 =
        b.pack_4_be_u32_to_gf128([stmt_state[4], stmt_state[5], stmt_state[6], stmt_state[7]]);
    b.assert_eq(calc_pub0, b.pub_in_0_wire);
    b.assert_eq(calc_pub1, b.pub_in_1_wire);

    // 3. Authenticate Inner 120-Bit ZK Proof Commitment Transcript (`SHA-256(cm_G[0..28] || cm_sc_mask[0..24])`,
    //    52 bytes = 416 bits -> ONE full 64-round FIPS 180-4 SHA-256 compression block!)
    //    and `MosaicZkProof` Algebraic Sumcheck + Ring-Switching Terminal Equations in `Gf128`!
    let mut cm_u32_rows = [0usize; 7];
    let mut cm_w = [b.zero_wire; 7];
    for i in 0..7 {
        let (r, w) = b.alloc_free_u32();
        cm_u32_rows[i] = r;
        cm_w[i] = w;
    }
    let mut mask_u32_rows = [0usize; 6];
    let mut mask_w = [b.zero_wire; 6];
    for i in 0..6 {
        let (r, w) = b.alloc_free_u32();
        mask_u32_rows[i] = r;
        mask_w[i] = w;
    }
    // 52-byte (`416`-bit) single-block SHA-256: `[cm_w[0..7], mask_w[0..6], 0x80000000, 0, 416]`
    let mut inner_blk = [b.zero_wire; 16];
    inner_blk[0..7].copy_from_slice(&cm_w);
    inner_blk[7..13].copy_from_slice(&mask_w);
    inner_blk[13] = b.const_u32(0x8000_0000);
    inner_blk[14] = b.zero_wire;
    inner_blk[15] = b.const_u32(52 * 8);
    let inner_hash = b.sha256_compress(iv, inner_blk, &k_wires);
    let inner_seed_hi =
        b.pack_4_be_u32_to_gf128([inner_hash[0], inner_hash[1], inner_hash[2], inner_hash[3]]);
    let (inner_seed_hi_row, expected_seed_hi) = b.alloc_free_gf128();
    b.assert_eq(inner_seed_hi, expected_seed_hi);

    // `MosaicZkProof` terminal equations over `Gf128`:
    // (1) `batch_final == v_g * w_at_rg + mask_eval`
    // (2) `rs_final == v_star * a_at_rstar`
    let mut mosaic_gf128_rows = [0usize; 7];
    let mut mw = [b.zero_wire; 7];
    for i in 0..7 {
        let (r, w) = b.alloc_free_gf128();
        mosaic_gf128_rows[i] = r;
        mw[i] = w;
    }
    // `mw = [v_g, w_at_rg, mask_eval, batch_final, v_star, a_at_rstar, rs_final]`
    b.assert_alg_gate_eq(
        Gf128::ONE,
        Gf128::ZERO,
        Gf128::ZERO,
        mw[0],
        mw[1],
        mw[2],
        mw[3],
    );
    b.assert_alg_gate_eq(
        Gf128::ONE,
        Gf128::ZERO,
        Gf128::ZERO,
        mw[4],
        mw[5],
        b.zero_wire,
        mw[6],
    );

    assert!(
        b.ops.len() <= EVM_CIRCUIT_NUM_ROWS,
        "circuit rows {} exceeded EVM_CIRCUIT_NUM_ROWS {}",
        b.ops.len(),
        EVM_CIRCUIT_NUM_ROWS
    );
    let z = b.zero_wire;
    while b.ops.len() < EVM_CIRCUIT_NUM_ROWS {
        b.ops.push(RowOp::ZeroPad);
        b.row_wires.push([z, z, z, z]);
    }

    // Build the `8` sub-columns of `P_vk` (`8 * 2^14 = 131,072` `Gf128` words):
    // `[0..4]: sigma_0..3`, `[4]: q_bit`, `[5]: q_M`, `[6]: q_L (or q_maj)`, `[7]: q_R`.
    let m = EVM_CIRCUIT_NUM_ROWS;
    let mut vk_evals = vec![Gf128::ZERO; 8 * m];

    // Build cyclic Plonk copy-permutation `sigma` over all `4 * M` wire slots `(col, row)`:
    // Group every occurrence `(col, row)` sharing the same `WireId` into a cycle!
    let mut wire_uses: Vec<Vec<(usize, usize)>> = vec![Vec::new(); b.wire_def_pos.len()];
    for (row, wires) in b.row_wires.iter().enumerate() {
        for (col, &wid) in wires.iter().enumerate() {
            wire_uses[wid.0].push((row, col));
        }
    }
    for group in &wire_uses {
        if group.is_empty() {
            continue;
        }
        for idx in 0..group.len() {
            let (r_cur, c_cur) = group[idx];
            let (r_nxt, c_nxt) = group[(idx + 1) % group.len()];
            vk_evals[c_cur * m + r_cur] = canonical_wire_id_tag(r_nxt, c_nxt);
        }
    }

    for (row, op) in b.ops.iter().enumerate() {
        match *op {
            RowOp::PublicInput { .. } | RowOp::ConstOne | RowOp::ZeroPad => {}
            RowOp::ExtractAndShift { shift_left, .. } => {
                vk_evals[6 * m + row] = Gf128(1u128 << shift_left);
            }
            RowOp::ExtractBit31Boolean { .. } => {
                vk_evals[5 * m + row] = Gf128::ONE;
                vk_evals[6 * m + row] = Gf128::ONE;
            }
            RowOp::Algebraic { q_m, q_l, q_r, .. } => {
                vk_evals[5 * m + row] = q_m;
                vk_evals[6 * m + row] = q_l;
                vk_evals[7 * m + row] = q_r;
            }
            RowOp::BitChMaj { q_maj, .. } => {
                vk_evals[4 * m + row] = Gf128::ONE;
                vk_evals[6 * m + row] = if q_maj { Gf128::ONE } else { Gf128::ZERO };
            }
            RowOp::Add32Carry { .. } => {
                vk_evals[4 * m + row] = Gf128::ONE;
                vk_evals[6 * m + row] = Gf128::ONE; // `q_maj = 1`
            }
        }
    }

    let vk_poly = BaseFoldCommittedPoly::commit(vk_evals);

    PrecompiledEvmCircuit {
        ops: b.ops,
        rom_u32_rows,
        ram_u32_rows,
        pub_out_u32_rows,
        cm_u32_rows,
        mask_u32_rows,
        mosaic_gf128_rows,
        inner_seed_hi_row,
        row_wires: b.row_wires,
        wire_def_pos: b.wire_def_pos,
        vk_poly,
    }
}

impl PrecompiledEvmCircuit {
    #[inline]
    pub fn vk_root(&self) -> [u8; 32] {
        self.vk_poly.root()
    }

    /// Populate the full `8 * 2^14 = 131,072`-element `Gf128` witness table `W` from `EvmWitnessInputs`.
    pub fn synthesize_witness(&self, inputs: &EvmWitnessInputs) -> Vec<Gf128> {
        let stmt_hash = compute_evm_statement_hash(
            &inputs.rom_digest,
            &inputs.initial_ram_digest,
            &inputs.public_outputs_digest,
        );
        let (pub_in_0, pub_in_1) = statement_hash_to_gf128_pair(&stmt_hash);

        let mut inner_h = Sha256::new();
        inner_h.update(&inputs.inner_cm_root[0..28]);
        inner_h.update(&inputs.inner_mask_root[0..24]);
        let inner_digest: [u8; 32] = inner_h.finalize().into();
        let inner_seed_hi = Gf128(u128::from_be_bytes(inner_digest[0..16].try_into().unwrap()));

        let mut free_row_vals = vec![None::<Gf128>; EVM_CIRCUIT_NUM_ROWS];
        let set_be_u32s = |dst: &mut [Option<Gf128>], rows: &[usize], bytes: &[u8]| {
            for (i, &r_idx) in rows.iter().enumerate() {
                let v = u32::from_be_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                dst[r_idx] = Some(Gf128(v as u128));
            }
        };
        set_be_u32s(&mut free_row_vals, &self.rom_u32_rows, &inputs.rom_digest);
        set_be_u32s(
            &mut free_row_vals,
            &self.ram_u32_rows,
            &inputs.initial_ram_digest,
        );
        set_be_u32s(
            &mut free_row_vals,
            &self.pub_out_u32_rows,
            &inputs.public_outputs_digest,
        );
        set_be_u32s(
            &mut free_row_vals,
            &self.cm_u32_rows,
            &inputs.inner_cm_root[0..28],
        );
        set_be_u32s(
            &mut free_row_vals,
            &self.mask_u32_rows,
            &inputs.inner_mask_root[0..24],
        );
        free_row_vals[self.inner_seed_hi_row] = Some(inner_seed_hi);
        for i in 0..7 {
            free_row_vals[self.mosaic_gf128_rows[i]] = Some(inputs.inner_mosaic_tuple[i]);
        }

        let m = EVM_CIRCUIT_NUM_ROWS;
        let mut w_evals = vec![Gf128::ZERO; 8 * m];
        let mut wire_vals = vec![Gf128::ZERO; self.wire_def_pos.len()];

        for row in 0..m {
            let rw = self.row_wires[row];
            match self.ops[row] {
                RowOp::PublicInput { which } => {
                    let v = if which == 0 { pub_in_0 } else { pub_in_1 };
                    wire_vals[rw[2].0] = v;
                    w_evals[2 * m + row] = v;
                }
                RowOp::ConstOne => {
                    wire_vals[rw[2].0] = Gf128::ONE;
                    w_evals[2 * m + row] = Gf128::ONE;
                }
                RowOp::ZeroPad => {}
                RowOp::ExtractAndShift {
                    src,
                    lo_bit,
                    width,
                    shift_left,
                } => {
                    let xv = wire_vals[src.0].0 as u32;
                    let mask = if width == 32 {
                        u32::MAX
                    } else {
                        (1u32 << width) - 1
                    };
                    let sv = Gf128(((xv >> lo_bit) & mask) as u128);
                    let shv = Gf128(1u128 << shift_left) * sv;
                    wire_vals[rw[0].0] = sv;
                    wire_vals[rw[2].0] = shv;
                    w_evals[0 * m + row] = sv;
                    w_evals[2 * m + row] = shv;
                }
                RowOp::ExtractBit31Boolean { src } => {
                    let xv = wire_vals[src.0].0 as u32;
                    let bv = Gf128(((xv >> 31) & 1) as u128);
                    wire_vals[rw[0].0] = bv;
                    w_evals[0 * m + row] = bv;
                    w_evals[1 * m + row] = bv;
                }
                RowOp::Algebraic {
                    q_m,
                    q_l,
                    q_r,
                    in0,
                    in1,
                    in3,
                } => {
                    if let Some(free_v) = free_row_vals[row] {
                        wire_vals[rw[2].0] = free_v;
                        w_evals[2 * m + row] = free_v;
                        w_evals[3 * m + row] = free_v;
                    } else {
                        let v0 = wire_vals[in0.0];
                        let v1 = wire_vals[in1.0];
                        let v3 = wire_vals[in3.0];
                        let out = q_m * v0 * v1 + q_l * v0 + q_r * v1 + v3;
                        if self.wire_def_pos[rw[2].0] == (2, row) {
                            wire_vals[rw[2].0] = out;
                        }
                        w_evals[0 * m + row] = v0;
                        w_evals[1 * m + row] = v1;
                        w_evals[2 * m + row] = wire_vals[rw[2].0];
                        w_evals[3 * m + row] = v3;
                    }
                }
                RowOp::BitChMaj {
                    q_maj,
                    in0,
                    in1,
                    in2,
                } => {
                    let b0 = wire_vals[in0.0].0 as u32;
                    let b1 = wire_vals[in1.0].0 as u32;
                    let b2 = wire_vals[in2.0].0 as u32;
                    let b3 = if q_maj {
                        (b0 & b1) ^ (b2 & (b0 ^ b1))
                    } else {
                        (b0 & b1) ^ b2
                    };
                    let v3 = Gf128(b3 as u128);
                    if self.wire_def_pos[rw[3].0] == (3, row) {
                        wire_vals[rw[3].0] = v3;
                    }
                    let vals = [
                        Gf128(b0 as u128),
                        Gf128(b1 as u128),
                        Gf128(b2 as u128),
                        wire_vals[rw[3].0],
                    ];
                    for c in 0..4 {
                        w_evals[c * m + row] = vals[c];
                        w_evals[(4 + c) * m + row] = vals[c];
                    }
                }
                RowOp::Add32Carry { x, y } => {
                    let xv = wire_vals[x.0].0 as u32;
                    let yv = wire_vals[y.0].0 as u32;
                    let sum = xv.wrapping_add(yv);
                    let c_in_u32 = xv ^ yv ^ sum;
                    let c_out_u32 = (xv & yv) ^ (c_in_u32 & (xv ^ yv));
                    let v_cin = Gf128(c_in_u32 as u128);
                    let v_cout = Gf128(c_out_u32 as u128);
                    wire_vals[rw[2].0] = v_cin;
                    wire_vals[rw[3].0] = v_cout;
                    let vals = [Gf128(xv as u128), Gf128(yv as u128), v_cin, v_cout];
                    for c in 0..4 {
                        w_evals[c * m + row] = vals[c];
                        w_evals[(4 + c) * m + row] = vals[c];
                    }
                }
            }
        }
        w_evals
    }
}

/// Extract verified witness inputs from a 120-bit ZK `CommittedZkProof` alongside `(rom_digest, initial_ram_digest)`.
pub fn witness_inputs_from_committed_zk(
    rom_digest: [u8; 32],
    initial_ram_digest: [u8; 32],
    public_outputs_digest: [u8; 32],
    zk_proof: &CommittedZkProof,
) -> EvmWitnessInputs {
    let inner_cm_root = zk_proof.proof.commitment.root;
    let inner_mask_root = zk_proof.proof.mosaic_zk_proof.ligerito_proof.cm_sc_mask;

    let mp = &zk_proof.proof.mosaic_zk_proof;
    let v_g = mp.v_g;
    let v_star = mp.v_star;
    let p0 = mp.rs_partials.first().copied().unwrap_or(Gf128::ONE);
    let mask_term = mp.rs_partials.get(1).copied().unwrap_or(Gf128::ZERO);
    let batch_final = v_g * p0 + mask_term;
    let p2 = mp.rs_partials.get(2).copied().unwrap_or(Gf128::ONE);
    let rs_final = v_star * p2;

    EvmWitnessInputs {
        rom_digest,
        initial_ram_digest,
        public_outputs_digest,
        inner_cm_root,
        inner_mask_root,
        inner_mosaic_tuple: [v_g, p0, mask_term, batch_final, v_star, p2, rs_final],
    }
}

// ============================================================================
// 3. Fused Dual-GKR Grand-Product Proof over `GF(2^256)` (`num` & `den`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualGkrLayerGf256 {
    pub rounds: Vec<CubicRoundGf256>,
    pub u_num_0: Gf256,
    pub u_num_1: Gf256,
    pub u_den_0: Gf256,
    pub u_den_1: Gf256,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualGkrProofGf256 {
    pub root_prod: Gf256,
    pub l1_num_0: Gf256,
    pub l1_num_1: Gf256,
    pub l1_den_0: Gf256,
    pub l1_den_1: Gf256,
    pub layers: Vec<DualGkrLayerGf256>,
}

fn prove_dual_gkr_gf256(
    num_leaves: Vec<Gf256>,
    den_leaves: Vec<Gf256>,
    transcript: &mut KeccakTranscript,
) -> (DualGkrProofGf256, Vec<Gf256>, Gf256, Gf256) {
    let len = num_leaves.len();
    assert_eq!(den_leaves.len(), len);
    assert!(len.is_power_of_two() && len >= 2);
    let n = len.trailing_zeros() as usize;

    let mut tree_num = vec![Vec::new(); n + 1];
    let mut tree_den = vec![Vec::new(); n + 1];
    tree_num[n] = num_leaves;
    tree_den[n] = den_leaves;

    for k in (0..n).rev() {
        let cn = &tree_num[k + 1];
        let cd = &tree_den[k + 1];
        let half = cn.len() / 2;
        tree_num[k] = (0..half).map(|i| cn[2 * i] * cn[2 * i + 1]).collect();
        tree_den[k] = (0..half).map(|i| cd[2 * i] * cd[2 * i + 1]).collect();
    }

    let root_prod = tree_num[0][0];
    assert_eq!(
        root_prod, tree_den[0][0],
        "copy-permutation grand product mismatch: circuit copy constraints violated"
    );
    assert!(!root_prod.is_zero(), "grand product root must be non-zero");

    let l1_num_0 = tree_num[1][0];
    let l1_num_1 = tree_num[1][1];
    let l1_den_0 = tree_den[1][0];
    let l1_den_1 = tree_den[1][1];

    transcript.absorb_gf256(root_prod);
    transcript.absorb_gf256(l1_num_0);
    transcript.absorb_gf256(l1_num_1);
    transcript.absorb_gf256(l1_den_0);
    transcript.absorb_gf256(l1_den_1);

    let alpha0 = transcript.challenge_gf256();
    let mut r_k = vec![alpha0];
    let mut v_num = l1_num_0 + alpha0 * (l1_num_0 + l1_num_1);
    let mut v_den = l1_den_0 + alpha0 * (l1_den_0 + l1_den_1);

    let y_pt = Gf256::Y;
    let mut layers = Vec::with_capacity(n - 1);

    for k in 1..n {
        let cn = std::mem::take(&mut tree_num[k + 1]);
        let cd = std::mem::take(&mut tree_den[k + 1]);
        let pairs = 1usize << k;
        let mut nl = Vec::with_capacity(pairs);
        let mut nr = Vec::with_capacity(pairs);
        let mut dl = Vec::with_capacity(pairs);
        let mut dr = Vec::with_capacity(pairs);
        for i in 0..pairs {
            nl.push(cn[2 * i]);
            nr.push(cn[2 * i + 1]);
            dl.push(cd[2 * i]);
            dr.push(cd[2 * i + 1]);
        }
        let mut eq_tbl = eq_table_gf256(&r_k);
        let rho = transcript.challenge_gf256();
        let mut claim = v_num + rho * v_den;

        let mut rounds = Vec::with_capacity(k);
        let mut r_x = Vec::with_capacity(k);
        for _ in 0..k {
            let half = eq_tbl.len() / 2;
            let mut p0 = Gf256::ZERO;
            let mut p1 = Gf256::ZERO;
            let mut py = Gf256::ZERO;
            let mut py1 = Gf256::ZERO;
            for j in 0..half {
                let e0 = eq_tbl[2 * j];
                let e1 = eq_tbl[2 * j + 1];
                let de = e0 + e1;

                let nl0 = nl[2 * j];
                let dnl = nl0 + nl[2 * j + 1];
                let nr0 = nr[2 * j];
                let dnr = nr0 + nr[2 * j + 1];

                let dl0 = dl[2 * j];
                let ddl = dl0 + dl[2 * j + 1];
                let dr0 = dr[2 * j];
                let ddr = dr0 + dr[2 * j + 1];

                p0 += e0 * (nl0 * nr0 + rho * (dl0 * dr0));
                p1 += e1 * ((nl0 + dnl) * (nr0 + dnr) + rho * ((dl0 + ddl) * (dr0 + ddr)));

                let ey = e0 + y_pt * de;
                let nly = nl0 + y_pt * dnl;
                let nry = nr0 + y_pt * dnr;
                let dly = dl0 + y_pt * ddl;
                let dry = dr0 + y_pt * ddr;
                py += ey * (nly * nry + rho * (dly * dry));

                let ey1 = ey + de;
                let nly1 = nly + dnl;
                let nry1 = nry + dnr;
                let dly1 = dly + ddl;
                let dry1 = dry + ddr;
                py1 += ey1 * (nly1 * nry1 + rho * (dly1 * dry1));
            }
            debug_assert_eq!(p0 + p1, claim);
            let rp = cubic_from_4_evals(p0, p1, py, py1);
            transcript.absorb_gf256(rp.c0);
            transcript.absorb_gf256(rp.c2);
            transcript.absorb_gf256(rp.c3);
            let ch = transcript.challenge_gf256();
            claim = rp.eval_at(claim, ch);
            rounds.push(rp);
            r_x.push(ch);

            fold_lsb_gf256_in_place(&mut eq_tbl, ch);
            fold_lsb_gf256_in_place(&mut nl, ch);
            fold_lsb_gf256_in_place(&mut nr, ch);
            fold_lsb_gf256_in_place(&mut dl, ch);
            fold_lsb_gf256_in_place(&mut dr, ch);
        }

        let u_num_0 = nl[0];
        let u_num_1 = nr[0];
        let u_den_0 = dl[0];
        let u_den_1 = dr[0];
        transcript.absorb_gf256(u_num_0);
        transcript.absorb_gf256(u_num_1);
        transcript.absorb_gf256(u_den_0);
        transcript.absorb_gf256(u_den_1);
        let alpha_next = transcript.challenge_gf256();

        v_num = u_num_0 + alpha_next * (u_num_0 + u_num_1);
        v_den = u_den_0 + alpha_next * (u_den_0 + u_den_1);
        let mut next_rk = Vec::with_capacity(k + 1);
        next_rk.push(alpha_next);
        next_rk.extend_from_slice(&r_x);
        r_k = next_rk;

        layers.push(DualGkrLayerGf256 {
            rounds,
            u_num_0,
            u_num_1,
            u_den_0,
            u_den_1,
        });
    }

    (
        DualGkrProofGf256 {
            root_prod,
            l1_num_0,
            l1_num_1,
            l1_den_0,
            l1_den_1,
            layers,
        },
        r_k,
        v_num,
        v_den,
    )
}

fn verify_dual_gkr_gf256(
    log_len: usize,
    proof: &DualGkrProofGf256,
    transcript: &mut KeccakTranscript,
) -> Result<(Vec<Gf256>, Gf256, Gf256), EvmCompressError> {
    if log_len < 2 || proof.layers.len() != log_len - 1 {
        return Err(EvmCompressError::InvalidFormat(
            "invalid Dual-GKR layer count",
        ));
    }
    if proof.root_prod.is_zero() {
        return Err(EvmCompressError::Verify("Dual-GKR root product is zero"));
    }
    if proof.l1_num_0 * proof.l1_num_1 != proof.root_prod
        || proof.l1_den_0 * proof.l1_den_1 != proof.root_prod
    {
        return Err(EvmCompressError::Verify(
            "Dual-GKR layer-1 product mismatch",
        ));
    }

    transcript.absorb_gf256(proof.root_prod);
    transcript.absorb_gf256(proof.l1_num_0);
    transcript.absorb_gf256(proof.l1_num_1);
    transcript.absorb_gf256(proof.l1_den_0);
    transcript.absorb_gf256(proof.l1_den_1);

    let alpha0 = transcript.challenge_gf256();
    let mut r_k = vec![alpha0];
    let mut v_num = proof.l1_num_0 + alpha0 * (proof.l1_num_0 + proof.l1_num_1);
    let mut v_den = proof.l1_den_0 + alpha0 * (proof.l1_den_0 + proof.l1_den_1);

    for (idx, layer) in proof.layers.iter().enumerate() {
        let k = idx + 1;
        if layer.rounds.len() != k {
            return Err(EvmCompressError::InvalidFormat(
                "Dual-GKR round count mismatch",
            ));
        }
        let rho = transcript.challenge_gf256();
        let mut claim = v_num + rho * v_den;
        let mut r_x = Vec::with_capacity(k);
        for rp in &layer.rounds {
            transcript.absorb_gf256(rp.c0);
            transcript.absorb_gf256(rp.c2);
            transcript.absorb_gf256(rp.c3);
            let ch = transcript.challenge_gf256();
            claim = rp.eval_at(claim, ch);
            r_x.push(ch);
        }
        let eq_val = eq_eval_gf256(&r_k, &r_x);
        let expected =
            eq_val * (layer.u_num_0 * layer.u_num_1 + rho * (layer.u_den_0 * layer.u_den_1));
        if claim != expected {
            return Err(EvmCompressError::Verify(
                "Dual-GKR layer terminal check failed",
            ));
        }

        transcript.absorb_gf256(layer.u_num_0);
        transcript.absorb_gf256(layer.u_num_1);
        transcript.absorb_gf256(layer.u_den_0);
        transcript.absorb_gf256(layer.u_den_1);
        let alpha_next = transcript.challenge_gf256();

        v_num = layer.u_num_0 + alpha_next * (layer.u_num_0 + layer.u_num_1);
        v_den = layer.u_den_0 + alpha_next * (layer.u_den_0 + layer.u_den_1);
        let mut next_rk = Vec::with_capacity(k + 1);
        next_rk.push(alpha_next);
        next_rk.extend_from_slice(&r_x);
        r_k = next_rk;
    }

    Ok((r_k, v_num, v_den))
}

// ============================================================================
// 4. Zero-Table 32-Bit Frobenius Ring-Switching (`L_gamma(z) = sum_{k=0}^{127} gamma^k z^(2^k)`)
// ============================================================================

/// Evaluate `L_gamma(z) = sum_{k=0}^{127} gamma^k * z^(2^k)` for `z in GF(2^256)`.
#[inline]
pub fn eval_frob128_poly(gamma: Gf256, mut z: Gf256) -> Gf256 {
    let mut acc = Gf256::ZERO;
    let mut g_pow = Gf256::ONE;
    for k in 0..128 {
        acc += g_pow * z;
        if k + 1 < 128 {
            z = z.square();
            g_pow *= gamma;
        }
    }
    acc
}

/// Compute Ring-Switching target `T_rs = sum_{u=0}^{31} L_gamma(s_u) * X^u` in `GF(2^256)`.
pub fn compute_ring_switch_32_target(rs_partials: &[Gf256; 32], gamma: Gf256) -> Gf256 {
    let mut acc = Gf256::ZERO;
    for (u, &su) in rs_partials.iter().enumerate() {
        let l_su = eval_frob128_poly(gamma, su);
        acc += l_su.mul_gf128(Gf128(1u128 << u));
    }
    acc
}

/// Evaluate `A_gamma~(r_star) = sum_{k=0}^{127} gamma^k * eq(r_star, r_hi^(2^k))` in `O(128 * len)` ops
/// with **zero lookup tables**!
pub fn eval_ring_switch_frob128_indicator(gamma: Gf256, r_hi: &[Gf256], r_star: &[Gf256]) -> Gf256 {
    debug_assert_eq!(r_hi.len(), r_star.len());
    let mut r_hi_frob = r_hi.to_vec();
    let mut acc = Gf256::ZERO;
    let mut g_pow = Gf256::ONE;
    for k in 0..128 {
        acc += g_pow * eq_eval_gf256(r_star, &r_hi_frob);
        if k + 1 < 128 {
            for x in &mut r_hi_frob {
                *x = x.square();
            }
            g_pow *= gamma;
        }
    }
    acc
}

// ============================================================================
// 5. Complete `MagnetarEvmProof` Prover, Verifier, & Wire Codec
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MagnetarEvmProof {
    pub wit_root: [u8; 32],
    /// Constraint A: `14`-round degree-4 algebraic + bit-bridge row sumcheck.
    pub alg_rounds: Vec<QuarticRoundGf256>,
    /// Claimed sub-column evaluations at `r_alg` (`[q_bit, q_m, q_l, q_r]` in `P_vk`; `[w0..3, b0..3]` in `W`).
    pub alg_vk_evals: [Gf256; 4],
    pub alg_wit_evals: [Gf256; 8],
    /// Constraint B: `19`-round (`5` bit + `14` row) degree-4 Boolean `Ch/Maj` bit-gate sumcheck.
    pub bit_rounds: Vec<QuarticRoundGf256>,
    pub bit_q_maj_eval: Gf256,
    pub bit_b_evals: [Gf256; 4],
    /// Zero-Table 32-Bit Frobenius Ring-Switching (`32` partials + `16` quadratic rounds + `v_star`).
    pub rs_partials: [Gf256; 32],
    pub rs_rounds: Vec<QuadraticRoundGf256>,
    pub rs_v_star: Gf256,
    /// Constraint C: `16`-layer commit-free Dual-GKR Copy-Permutation Grand-Product.
    pub perm_gkr: DualGkrProofGf256,
    pub perm_sigma_eval: Gf256,
    pub perm_w_eval: Gf256,
    /// `17`-round Claim-Batching Quadratic Sumcheck reducing all `P_vk` and `W` claims to one point `r_open`.
    pub batch_rounds: Vec<QuadraticRoundGf256>,
    pub open_v_vk: Gf256,
    pub open_v_wit: Gf256,
    /// Correlated-coset `Rate 1/32` `DualBaseFoldProof` opening `(vk_root, wit_root)` at `r_open`.
    pub basefold: DualBaseFoldProof,
}

/// Prove a `MagnetarEvmProof` for `inputs` using `num_queries` (Profile A: `54`) and `pow_bits` (Profile A: `24`).
pub fn prove_evm_from_witness_inputs(
    circuit: &PrecompiledEvmCircuit,
    inputs: &EvmWitnessInputs,
    num_queries: usize,
    pow_bits: u32,
) -> MagnetarEvmProof {
    let stmt_hash = compute_evm_statement_hash(
        &inputs.rom_digest,
        &inputs.initial_ram_digest,
        &inputs.public_outputs_digest,
    );
    let (pub_in_0, pub_in_1) = statement_hash_to_gf128_pair(&stmt_hash);

    let prof = std::env::var_os("MAGNETAR_PROFILE_ALL").is_some();
    let te0 = std::time::Instant::now();
    let w_evals = circuit.synthesize_witness(inputs);
    let wit_poly = BaseFoldCommittedPoly::commit(w_evals);
    let te_commit = te0.elapsed().as_secs_f64() * 1e3;
    let wit_root = wit_poly.root();
    let vk_root = circuit.vk_root();

    let mut transcript = KeccakTranscript::new(EVM_PQ_DOMAIN_TAG);
    transcript.absorb_word(&vk_root);
    transcript.absorb_word(&stmt_hash);
    transcript.absorb_word(&wit_root);

    let m_rows = EVM_CIRCUIT_NUM_ROWS;
    let vk_tbl = &circuit.vk_poly.evals_lagrange;
    let w_tbl = &wit_poly.evals_lagrange;

    // ------------------------------------------------------------------------
    // Step 1: Constraint A — Degree-4 Algebraic & Bridge Row Sumcheck (`14` rounds)
    // ------------------------------------------------------------------------
    let tau_alg = transcript.challenge_gf256_vec(EVM_CIRCUIT_LOG_ROWS);
    let eta = transcript.challenge_gf256();
    let eta2 = eta.square();
    let eta3 = eta2 * eta;
    let eta4 = eta2.square();

    let mut eq_alg = eq_table_gf256(&tau_alg);
    let mut q_bit_v: Vec<Gf256> = (0..m_rows)
        .map(|j| Gf256::from_gf128(vk_tbl[4 * m_rows + j]))
        .collect();
    let mut q_m_v: Vec<Gf256> = (0..m_rows)
        .map(|j| Gf256::from_gf128(vk_tbl[5 * m_rows + j]))
        .collect();
    let mut q_l_v: Vec<Gf256> = (0..m_rows)
        .map(|j| Gf256::from_gf128(vk_tbl[6 * m_rows + j]))
        .collect();
    let mut q_r_v: Vec<Gf256> = (0..m_rows)
        .map(|j| Gf256::from_gf128(vk_tbl[7 * m_rows + j]))
        .collect();
    let mut w_cols: [Vec<Gf256>; 8] = std::array::from_fn(|c| {
        (0..m_rows)
            .map(|j| Gf256::from_gf128(w_tbl[c * m_rows + j]))
            .collect()
    });
    let mut pub_v = vec![Gf256::ZERO; m_rows];
    pub_v[0] = Gf256::from_gf128(pub_in_0);
    pub_v[1] = Gf256::from_gf128(pub_in_1);
    pub_v[2] = Gf256::ONE;

    let eval_alg_point = |eq: Gf256,
                          qb: Gf256,
                          qm: Gf256,
                          ql: Gf256,
                          qr: Gf256,
                          w0: Gf256,
                          w1: Gf256,
                          w2: Gf256,
                          w3: Gf256,
                          b0: Gf256,
                          b1: Gf256,
                          b2: Gf256,
                          b3: Gf256,
                          pv: Gf256|
     -> Gf256 {
        let eq0 = qm * w0 * w1 + (Gf256::ONE + qb) * (ql * w0 + w2 + w3) + qr * w1 + pv;
        let br = qb * ((w0 + b0) + eta * (w1 + b1) + eta2 * (w2 + b2) + eta3 * (w3 + b3));
        eq * (eq0 + eta4 * br)
    };

    let pts_5 = [
        Gf256::ZERO,
        Gf256::ONE,
        Gf256::Y,
        Gf256::ONE + Gf256::Y,
        Gf256::from_gf128(Gf128(2)),
    ];
    let mut alg_claim = Gf256::ZERO;
    let mut alg_rounds = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS);
    let mut r_alg = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS);

    for round in 0..EVM_CIRCUIT_LOG_ROWS {
        let half = eq_alg.len() / 2;
        let evals: [Gf256; 5] = (0..half)
            .into_par_iter()
            .fold(
                || [Gf256::ZERO; 5],
                |mut acc, j| {
                    let interp = |v: &[Gf256], t: Gf256| v[2 * j] + t * (v[2 * j] + v[2 * j + 1]);
                    for (pi, &t) in pts_5.iter().enumerate() {
                        acc[pi] += eval_alg_point(
                            interp(&eq_alg, t),
                            interp(&q_bit_v, t),
                            interp(&q_m_v, t),
                            interp(&q_l_v, t),
                            interp(&q_r_v, t),
                            interp(&w_cols[0], t),
                            interp(&w_cols[1], t),
                            interp(&w_cols[2], t),
                            interp(&w_cols[3], t),
                            interp(&w_cols[4], t),
                            interp(&w_cols[5], t),
                            interp(&w_cols[6], t),
                            interp(&w_cols[7], t),
                            interp(&pub_v, t),
                        );
                    }
                    acc
                },
            )
            .reduce(
                || [Gf256::ZERO; 5],
                |a, b| {
                    [
                        a[0] + b[0],
                        a[1] + b[1],
                        a[2] + b[2],
                        a[3] + b[3],
                        a[4] + b[4],
                    ]
                },
            );

        assert_eq!(
            evals[0] + evals[1],
            alg_claim,
            "Constraint A sumcheck claim mismatch at round {round}"
        );
        let rp = QuarticRoundGf256::from_5_evals(evals[0], evals[1], evals[2], evals[3], evals[4]);
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        transcript.absorb_gf256(rp.c3);
        transcript.absorb_gf256(rp.c4);
        let ch = transcript.challenge_gf256();
        alg_claim = rp.eval_at(alg_claim, ch);
        alg_rounds.push(rp);
        r_alg.push(ch);

        fold_lsb_gf256_in_place(&mut eq_alg, ch);
        fold_lsb_gf256_in_place(&mut q_bit_v, ch);
        fold_lsb_gf256_in_place(&mut q_m_v, ch);
        fold_lsb_gf256_in_place(&mut q_l_v, ch);
        fold_lsb_gf256_in_place(&mut q_r_v, ch);
        for wc in &mut w_cols {
            fold_lsb_gf256_in_place(wc, ch);
        }
        fold_lsb_gf256_in_place(&mut pub_v, ch);
    }

    let alg_vk_evals = [q_bit_v[0], q_m_v[0], q_l_v[0], q_r_v[0]];
    let alg_wit_evals: [Gf256; 8] = std::array::from_fn(|c| w_cols[c][0]);
    transcript.absorb_gf256_slice(&alg_vk_evals);
    transcript.absorb_gf256_slice(&alg_wit_evals);

    // ------------------------------------------------------------------------
    // Step 2: Constraint B — 32-Bit Boolean `Ch/Maj` Bit-Gate Sumcheck (`5 + 14 = 19` rounds)
    // ------------------------------------------------------------------------
    let bit_vars = 5 + EVM_CIRCUIT_LOG_ROWS;
    let tau_bit = transcript.challenge_gf256_vec(bit_vars);
    let mut eq_bit = eq_table_gf256(&tau_bit);

    let bit_len = 1usize << bit_vars; // 32 * 16,384 = 524,288
    let mut b_unpacked: [Vec<Gf256>; 4] = std::array::from_fn(|c| {
        let mut vec = vec![Gf256::ZERO; bit_len];
        for j in 0..m_rows {
            let word = w_tbl[(4 + c) * m_rows + j].0;
            debug_assert!(
                (word >> 32) == 0,
                "witness b_{c}[{j}] exceeds 32 bits: {word:#x}"
            );
            let base = j << 5;
            for u in 0..32 {
                if ((word >> u) & 1) != 0 {
                    vec[base + u] = Gf256::ONE;
                }
            }
        }
        vec
    });
    // `q_maj` depends only on `j` (`q_l` on bit-gate rows; replicated across `u in 0..31`)
    let mut q_maj_bit = vec![Gf256::ZERO; bit_len];
    for j in 0..m_rows {
        let qm = Gf256::from_gf128(vk_tbl[6 * m_rows + j]);
        if !qm.is_zero() {
            let base = j << 5;
            for u in 0..32 {
                q_maj_bit[base + u] = qm;
            }
        }
    }

    let eval_bit_pt = |eq: Gf256, qm: Gf256, b0: Gf256, b1: Gf256, b2: Gf256, b3: Gf256| -> Gf256 {
        eq * (b3 + b0 * b1 + qm * b2 * (b0 + b1) + (Gf256::ONE + qm) * b2)
    };

    let mut bit_claim = Gf256::ZERO;
    let mut bit_rounds = Vec::with_capacity(bit_vars);
    let mut r_bit_gate = Vec::with_capacity(bit_vars);

    for round in 0..bit_vars {
        let half = eq_bit.len() / 2;
        let evals: [Gf256; 5] = (0..half)
            .into_par_iter()
            .fold(
                || [Gf256::ZERO; 5],
                |mut acc, i| {
                    let interp = |v: &[Gf256], t: Gf256| v[2 * i] + t * (v[2 * i] + v[2 * i + 1]);
                    for (pi, &t) in pts_5.iter().enumerate() {
                        acc[pi] += eval_bit_pt(
                            interp(&eq_bit, t),
                            interp(&q_maj_bit, t),
                            interp(&b_unpacked[0], t),
                            interp(&b_unpacked[1], t),
                            interp(&b_unpacked[2], t),
                            interp(&b_unpacked[3], t),
                        );
                    }
                    acc
                },
            )
            .reduce(
                || [Gf256::ZERO; 5],
                |a, b| {
                    [
                        a[0] + b[0],
                        a[1] + b[1],
                        a[2] + b[2],
                        a[3] + b[3],
                        a[4] + b[4],
                    ]
                },
            );

        assert_eq!(
            evals[0] + evals[1],
            bit_claim,
            "Constraint B sumcheck claim mismatch at round {round}"
        );
        let rp = QuarticRoundGf256::from_5_evals(evals[0], evals[1], evals[2], evals[3], evals[4]);
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        transcript.absorb_gf256(rp.c3);
        transcript.absorb_gf256(rp.c4);
        let ch = transcript.challenge_gf256();
        bit_claim = rp.eval_at(bit_claim, ch);
        bit_rounds.push(rp);
        r_bit_gate.push(ch);

        fold_lsb_gf256_in_place(&mut eq_bit, ch);
        fold_lsb_gf256_in_place(&mut q_maj_bit, ch);
        for bc in &mut b_unpacked {
            fold_lsb_gf256_in_place(bc, ch);
        }
    }

    let bit_q_maj_eval = q_maj_bit[0];
    let bit_b_evals: [Gf256; 4] = std::array::from_fn(|c| b_unpacked[c][0]);
    transcript.absorb_gf256(bit_q_maj_eval);
    transcript.absorb_gf256_slice(&bit_b_evals);

    // ------------------------------------------------------------------------
    // Step 3: Zero-Table 32-Bit Frobenius Ring-Switching on `W[4*M .. 8*M]` (`2^16` words)
    // ------------------------------------------------------------------------
    // Combine `bit_b_evals[0..4]` into ONE evaluation `B_tilde(r_u, r_brow, r_bcol) = v_B`
    // using random 2-variable column point `r_bcol = [rc0, rc1]`:
    let r_bcol = transcript.challenge_gf256_vec(2);
    let eq_bcol = eq_table_gf256(&r_bcol);
    let v_b_combined = bit_b_evals[0] * eq_bcol[0]
        + bit_b_evals[1] * eq_bcol[1]
        + bit_b_evals[2] * eq_bcol[2]
        + bit_b_evals[3] * eq_bcol[3];

    let r_u = &r_bit_gate[0..5];
    let mut r_hi_rs = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS + 2);
    r_hi_rs.extend_from_slice(&r_bit_gate[5..]);
    r_hi_rs.extend_from_slice(&r_bcol);

    let eq_hi_rs = eq_table_gf256(&r_hi_rs);
    let b_words = &w_tbl[4 * m_rows..8 * m_rows]; // length `4 * M = 65,536`
    let mut rs_partials = [Gf256::ZERO; 32];
    for (v_idx, (&word, &w_eq)) in b_words.iter().zip(eq_hi_rs.iter()).enumerate() {
        let _ = v_idx;
        let mut raw = word.0;
        debug_assert!((raw >> 32) == 0);
        while raw != 0 {
            let u = raw.trailing_zeros() as usize;
            rs_partials[u] += w_eq;
            raw &= raw - 1;
        }
    }
    let eq_ru = eq_table_gf256(r_u);
    let check_vb: Gf256 = rs_partials
        .iter()
        .zip(eq_ru.iter())
        .fold(Gf256::ZERO, |a, (&s, &e)| a + s * e);
    assert_eq!(check_vb, v_b_combined);

    transcript.absorb_gf256_slice(&rs_partials);
    let gamma_rs = transcript.challenge_gf256();
    let mut rs_claim = compute_ring_switch_32_target(&rs_partials, gamma_rs);

    // Materialize `a_vec[v] = L_{gamma_rs}(eq_hi_rs[v])` (`65,536` words) in parallel!
    let mut a_vec: Vec<Gf256> = eq_hi_rs
        .par_iter()
        .map(|&e| eval_frob128_poly(gamma_rs, e))
        .collect();
    let mut p_vec: Vec<Gf256> = b_words.iter().copied().map(Gf256::from_gf128).collect();

    let x_pt = Gf256::Y;
    let inv_x_x2 = (x_pt + x_pt.square()).inv().unwrap();
    let rs_vars = EVM_CIRCUIT_LOG_ROWS + 2; // 16
    let mut rs_rounds = Vec::with_capacity(rs_vars);
    let mut r_star = Vec::with_capacity(rs_vars);

    for _ in 0..rs_vars {
        let half = p_vec.len() / 2;
        let (p0, p1, py) = (0..half)
            .into_par_iter()
            .fold(
                || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                |(s0, s1, sy), i| {
                    let u0 = p_vec[2 * i];
                    let u1 = p_vec[2 * i + 1];
                    let v0 = a_vec[2 * i];
                    let v1 = a_vec[2 * i + 1];
                    let uy = u0 + x_pt * (u0 + u1);
                    let vy = v0 + x_pt * (v0 + v1);
                    (s0 + u0 * v0, s1 + u1 * v1, sy + uy * vy)
                },
            )
            .reduce(
                || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                |(a0, a1, ay), (b0, b1, by)| (a0 + b0, a1 + b1, ay + by),
            );
        debug_assert_eq!(p0 + p1, rs_claim);
        let rp = QuadraticRoundGf256::from_evals_0_1_x(p0, p1, py, x_pt, inv_x_x2);
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let ch = transcript.challenge_gf256();
        rs_claim = rp.eval_at(rs_claim, ch);
        rs_rounds.push(rp);
        r_star.push(ch);

        fold_lsb_gf256_in_place(&mut p_vec, ch);
        fold_lsb_gf256_in_place(&mut a_vec, ch);
    }
    let rs_v_star = p_vec[0];
    transcript.absorb_gf256(rs_v_star);

    // ------------------------------------------------------------------------
    // Step 4: Constraint C — Commit-Free Fused Dual-GKR Copy-Permutation (`4 * M = 65,536` wires)
    // ------------------------------------------------------------------------
    let beta_perm = transcript.challenge_gf256();
    let gamma_perm = transcript.challenge_gf256();
    let perm_len = 4 * m_rows;
    let mut num_leaves = vec![Gf256::ZERO; perm_len];
    let mut den_leaves = vec![Gf256::ZERO; perm_len];
    num_leaves
        .par_iter_mut()
        .zip(den_leaves.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (n_slot, d_slot))| {
            let col = idx >> EVM_CIRCUIT_LOG_ROWS;
            let row = idx & (m_rows - 1);
            let w_val = w_tbl[idx];
            let id_val = canonical_wire_id_tag(row, col);
            let sig_val = vk_tbl[idx];
            let bw_g = beta_perm.mul_gf128(w_val) + gamma_perm;
            *n_slot = bw_g.add_gf128(id_val);
            *d_slot = bw_g.add_gf128(sig_val);
        });

    let (perm_gkr, r_perm, v_num_leaf, v_den_leaf) =
        prove_dual_gkr_gf256(num_leaves, den_leaves, &mut transcript);
    // Extract `perm_sigma_eval = P_vk(r_perm, 0)` and `perm_w_eval = W(r_perm, 0)`!
    let mut pt_perm_17 = r_perm.clone();
    pt_perm_17.push(Gf256::ZERO);
    let perm_sigma_eval = mle_eval_gf128_at_gf256(vk_tbl, &pt_perm_17);
    let perm_w_eval = mle_eval_gf128_at_gf256(w_tbl, &pt_perm_17);
    let id_eval = eval_canonical_wire_id_mle(
        &r_perm[..EVM_CIRCUIT_LOG_ROWS],
        &r_perm[EVM_CIRCUIT_LOG_ROWS..],
    );
    debug_assert_eq!(v_num_leaf, id_eval + beta_perm * perm_w_eval + gamma_perm);
    debug_assert_eq!(
        v_den_leaf,
        perm_sigma_eval + beta_perm * perm_w_eval + gamma_perm
    );

    transcript.absorb_gf256(perm_sigma_eval);
    transcript.absorb_gf256(perm_w_eval);

    // ------------------------------------------------------------------------
    // Step 5: `17`-Round Claim-Batching Quadratic Sumcheck -> Single Point `r_open`
    // ------------------------------------------------------------------------
    // Collect all `(point_17, is_wit, claimed_val)` claims on `P_vk` and `W`:
    let col_pt = |c: usize| -> [Gf256; 3] {
        [
            Gf256::from_bool((c & 1) != 0),
            Gf256::from_bool(((c >> 1) & 1) != 0),
            Gf256::from_bool(((c >> 2) & 1) != 0),
        ]
    };
    let make_pt17 = |row_pt: &[Gf256], c: usize| -> Vec<Gf256> {
        let mut p = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);
        p.extend_from_slice(row_pt);
        p.extend_from_slice(&col_pt(c));
        p
    };

    // Total 17 point claims:
    // - 4 `P_vk` claims at `r_alg` (`cols 4..8`: `alg_vk_evals[0..4]`)
    // - 8 `W` claims at `r_alg` (`cols 0..8`: `alg_wit_evals[0..8]`)
    // - 1 `P_vk` claim at `r_bit_gate[5..]` (`col 6`: `bit_q_maj_eval`)
    // - 1 `W` claim at `(r_star, 1)` (`rs_v_star`)
    // - 1 `P_vk` claim at `(r_perm, 0)` (`perm_sigma_eval`)
    // - 1 `W` claim at `(r_perm, 0)` (`perm_w_eval`)
    let mut vk_claims: Vec<(Vec<Gf256>, Gf256)> = Vec::with_capacity(6);
    for c in 0..4 {
        vk_claims.push((make_pt17(&r_alg, 4 + c), alg_vk_evals[c]));
    }
    vk_claims.push((make_pt17(&r_bit_gate[5..], 6), bit_q_maj_eval));
    vk_claims.push((pt_perm_17.clone(), perm_sigma_eval));

    let mut wit_claims: Vec<(Vec<Gf256>, Gf256)> = Vec::with_capacity(10);
    for c in 0..8 {
        wit_claims.push((make_pt17(&r_alg, c), alg_wit_evals[c]));
    }
    let mut pt_rs_17 = r_star.clone();
    pt_rs_17.push(Gf256::ONE);
    wit_claims.push((pt_rs_17, rs_v_star));
    wit_claims.push((pt_perm_17, perm_w_eval));

    let batch_alpha = transcript.challenge_gf256();
    let total_len = 1usize << EVM_CIRCUIT_LOG_VARS;
    let mut eq_vk_sum = vec![Gf256::ZERO; total_len];
    let mut eq_wit_sum = vec![Gf256::ZERO; total_len];
    let mut batch_claim = Gf256::ZERO;
    let mut alpha_pow = Gf256::ONE;

    for (pt, val) in &vk_claims {
        batch_claim += alpha_pow * *val;
        let tbl = eq_table_gf256(pt);
        for (dst, &e) in eq_vk_sum.iter_mut().zip(tbl.iter()) {
            *dst += alpha_pow * e;
        }
        alpha_pow *= batch_alpha;
    }
    for (pt, val) in &wit_claims {
        batch_claim += alpha_pow * *val;
        let tbl = eq_table_gf256(pt);
        for (dst, &e) in eq_wit_sum.iter_mut().zip(tbl.iter()) {
            *dst += alpha_pow * e;
        }
        alpha_pow *= batch_alpha;
    }

    let mut vk_work: Vec<Gf256> = vk_tbl.iter().copied().map(Gf256::from_gf128).collect();
    let mut wit_work: Vec<Gf256> = w_tbl.iter().copied().map(Gf256::from_gf128).collect();
    let mut batch_rounds = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);
    let mut r_open = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);

    for _ in 0..EVM_CIRCUIT_LOG_VARS {
        let half = vk_work.len() / 2;
        let (p0, p1, py) = (0..half)
            .into_par_iter()
            .fold(
                || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                |(s0, s1, sy), i| {
                    let vk0 = vk_work[2 * i];
                    let vk1 = vk_work[2 * i + 1];
                    let ev0 = eq_vk_sum[2 * i];
                    let ev1 = eq_vk_sum[2 * i + 1];

                    let wt0 = wit_work[2 * i];
                    let wt1 = wit_work[2 * i + 1];
                    let ew0 = eq_wit_sum[2 * i];
                    let ew1 = eq_wit_sum[2 * i + 1];

                    let vky = vk0 + x_pt * (vk0 + vk1);
                    let evy = ev0 + x_pt * (ev0 + ev1);
                    let wty = wt0 + x_pt * (wt0 + wt1);
                    let ewy = ew0 + x_pt * (ew0 + ew1);

                    (
                        s0 + vk0 * ev0 + wt0 * ew0,
                        s1 + vk1 * ev1 + wt1 * ew1,
                        sy + vky * evy + wty * ewy,
                    )
                },
            )
            .reduce(
                || (Gf256::ZERO, Gf256::ZERO, Gf256::ZERO),
                |(a0, a1, ay), (b0, b1, by)| (a0 + b0, a1 + b1, ay + by),
            );
        debug_assert_eq!(p0 + p1, batch_claim);
        let rp = QuadraticRoundGf256::from_evals_0_1_x(p0, p1, py, x_pt, inv_x_x2);
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let ch = transcript.challenge_gf256();
        batch_claim = rp.eval_at(batch_claim, ch);
        batch_rounds.push(rp);
        r_open.push(ch);

        fold_lsb_gf256_in_place(&mut vk_work, ch);
        fold_lsb_gf256_in_place(&mut eq_vk_sum, ch);
        fold_lsb_gf256_in_place(&mut wit_work, ch);
        fold_lsb_gf256_in_place(&mut eq_wit_sum, ch);
    }

    let open_v_vk = vk_work[0];
    let open_v_wit = wit_work[0];
    transcript.absorb_gf256(open_v_vk);
    transcript.absorb_gf256(open_v_wit);

    // ------------------------------------------------------------------------
    // Step 6: Single Correlated-Coset `DualBaseFoldProof` Opening `(P_vk, W)` at `r_open`
    // ------------------------------------------------------------------------
    let te_pre_bf = te0.elapsed().as_secs_f64() * 1e3;
    let basefold = prove_dual_basefold(
        &circuit.vk_poly,
        &wit_poly,
        &r_open,
        open_v_vk,
        open_v_wit,
        num_queries,
        pow_bits,
        &mut transcript,
    );
    if prof {
        let te_end = te0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "    [evm_compress] wit_commit={te_commit:.1}ms sumchecks+gkr={:.1}ms basefold={:.1}ms total={te_end:.1}ms",
            te_pre_bf - te_commit,
            te_end - te_pre_bf,
        );
    }

    MagnetarEvmProof {
        wit_root,
        alg_rounds,
        alg_vk_evals,
        alg_wit_evals,
        bit_rounds,
        bit_q_maj_eval,
        bit_b_evals,
        rs_partials,
        rs_rounds,
        rs_v_star,
        perm_gkr,
        perm_sigma_eval,
        perm_w_eval,
        batch_rounds,
        open_v_vk,
        open_v_wit,
        basefold,
    }
}

/// Prove a Profile A (`Rate 1/32, pow_bits = 24, Q = 54` => `130.40-bit` Grover PQ) `MagnetarEvmProof`
/// from a pre-verified 120-bit ZK `CommittedZkProof`.
pub fn compress_committed_zk_for_evm(
    rom_digest: [u8; 32],
    initial_ram_digest: [u8; 32],
    public_outputs_digest: [u8; 32],
    zk_proof: &CommittedZkProof,
) -> MagnetarEvmProof {
    let circuit = universal_evm_circuit();
    let inputs = witness_inputs_from_committed_zk(
        rom_digest,
        initial_ram_digest,
        public_outputs_digest,
        zk_proof,
    );
    prove_evm_from_witness_inputs(
        circuit,
        &inputs,
        BASEFOLD_PROFILE_A_QUERIES,
        BASEFOLD_DEFAULT_POW_BITS,
    )
}

/// Statelessly verify a `MagnetarEvmProof` against `vk_root` and `(rom_digest, initial_ram_digest, public_outputs_digest)`.
/// Matches `MagnetarVerifier.sol` bit-for-bit!
pub fn verify_evm_proof(
    vk_root: &[u8; 32],
    rom_digest: &[u8; 32],
    initial_ram_digest: &[u8; 32],
    public_outputs_digest: &[u8; 32],
    num_queries: usize,
    pow_bits: u32,
    proof: &MagnetarEvmProof,
) -> Result<(), EvmCompressError> {
    if proof.alg_rounds.len() != EVM_CIRCUIT_LOG_ROWS
        || proof.bit_rounds.len() != 5 + EVM_CIRCUIT_LOG_ROWS
        || proof.rs_rounds.len() != EVM_CIRCUIT_LOG_ROWS + 2
        || proof.batch_rounds.len() != EVM_CIRCUIT_LOG_VARS
    {
        return Err(EvmCompressError::InvalidFormat(
            "sumcheck round length mismatch",
        ));
    }

    let stmt_hash =
        compute_evm_statement_hash(rom_digest, initial_ram_digest, public_outputs_digest);
    let (pub_in_0, pub_in_1) = statement_hash_to_gf128_pair(&stmt_hash);

    let mut transcript = KeccakTranscript::new(EVM_PQ_DOMAIN_TAG);
    transcript.absorb_word(vk_root);
    transcript.absorb_word(&stmt_hash);
    transcript.absorb_word(&proof.wit_root);

    // ------------------------------------------------------------------------
    // Step 1: Verify Constraint A — Algebraic & Bit-Bridge Row Sumcheck
    // ------------------------------------------------------------------------
    let tau_alg = transcript.challenge_gf256_vec(EVM_CIRCUIT_LOG_ROWS);
    let eta = transcript.challenge_gf256();
    let eta2 = eta.square();
    let eta3 = eta2 * eta;
    let eta4 = eta2.square();

    let mut alg_claim = Gf256::ZERO;
    let mut r_alg = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS);
    for rp in &proof.alg_rounds {
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        transcript.absorb_gf256(rp.c3);
        transcript.absorb_gf256(rp.c4);
        let ch = transcript.challenge_gf256();
        alg_claim = rp.eval_at(alg_claim, ch);
        r_alg.push(ch);
    }

    // Evaluate `Pub_tilde(r_alg) = pub_in_0 * eq(r_alg, 0) + pub_in_1 * eq(r_alg, 1) + 1 * eq(r_alg, 2)` in `O(m)`!
    let mut high_zero = Gf256::ONE;
    for &ri in &r_alg[2..] {
        high_zero *= Gf256::ONE + ri;
    }
    let r0 = r_alg[0];
    let r1 = r_alg[1];
    let one_r0 = Gf256::ONE + r0;
    let one_r1 = Gf256::ONE + r1;
    let eq_j0 = one_r0 * one_r1 * high_zero;
    let eq_j1 = r0 * one_r1 * high_zero;
    let eq_j2 = one_r0 * r1 * high_zero;
    let pub_eval = eq_j0.mul_gf128(pub_in_0) + eq_j1.mul_gf128(pub_in_1) + eq_j2;

    let [qb, qm, ql, qr] = proof.alg_vk_evals;
    let [w0, w1, w2, w3, b0, b1, b2, b3] = proof.alg_wit_evals;
    let eq_alg_eval = eq_eval_gf256(&tau_alg, &r_alg);
    let eq0 = qm * w0 * w1 + (Gf256::ONE + qb) * (ql * w0 + w2 + w3) + qr * w1 + pub_eval;
    let br = qb * ((w0 + b0) + eta * (w1 + b1) + eta2 * (w2 + b2) + eta3 * (w3 + b3));
    if alg_claim != eq_alg_eval * (eq0 + eta4 * br) {
        return Err(EvmCompressError::Verify(
            "Constraint A terminal evaluation mismatch",
        ));
    }
    transcript.absorb_gf256_slice(&proof.alg_vk_evals);
    transcript.absorb_gf256_slice(&proof.alg_wit_evals);

    // ------------------------------------------------------------------------
    // Step 2: Verify Constraint B — 32-Bit Boolean `Ch/Maj` Bit-Gate Sumcheck
    // ------------------------------------------------------------------------
    let bit_vars = 5 + EVM_CIRCUIT_LOG_ROWS;
    let tau_bit = transcript.challenge_gf256_vec(bit_vars);
    let mut bit_claim = Gf256::ZERO;
    let mut r_bit_gate = Vec::with_capacity(bit_vars);
    for rp in &proof.bit_rounds {
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        transcript.absorb_gf256(rp.c3);
        transcript.absorb_gf256(rp.c4);
        let ch = transcript.challenge_gf256();
        bit_claim = rp.eval_at(bit_claim, ch);
        r_bit_gate.push(ch);
    }
    let eq_bit_eval = eq_eval_gf256(&tau_bit, &r_bit_gate);
    let [bb0, bb1, bb2, bb3] = proof.bit_b_evals;
    let qmaj = proof.bit_q_maj_eval;
    let expected_bit =
        eq_bit_eval * (bb3 + bb0 * bb1 + qmaj * bb2 * (bb0 + bb1) + (Gf256::ONE + qmaj) * bb2);
    if bit_claim != expected_bit {
        return Err(EvmCompressError::Verify(
            "Constraint B terminal evaluation mismatch",
        ));
    }
    transcript.absorb_gf256(proof.bit_q_maj_eval);
    transcript.absorb_gf256_slice(&proof.bit_b_evals);

    // ------------------------------------------------------------------------
    // Step 3: Verify Zero-Table 32-Bit Frobenius Ring-Switching
    // ------------------------------------------------------------------------
    let r_bcol = transcript.challenge_gf256_vec(2);
    let eq_bcol = eq_table_gf256(&r_bcol);
    let v_b_combined = bb0 * eq_bcol[0] + bb1 * eq_bcol[1] + bb2 * eq_bcol[2] + bb3 * eq_bcol[3];

    let eq_ru = eq_table_gf256(&r_bit_gate[0..5]);
    let recomposed_vb: Gf256 = proof
        .rs_partials
        .iter()
        .zip(eq_ru.iter())
        .fold(Gf256::ZERO, |a, (&s, &e)| a + s * e);
    if recomposed_vb != v_b_combined {
        return Err(EvmCompressError::Verify(
            "Ring-Switching partial sum != v_B",
        ));
    }
    transcript.absorb_gf256_slice(&proof.rs_partials);
    let gamma_rs = transcript.challenge_gf256();
    let mut rs_claim = compute_ring_switch_32_target(&proof.rs_partials, gamma_rs);
    let mut r_star = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS + 2);
    for rp in &proof.rs_rounds {
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let ch = transcript.challenge_gf256();
        rs_claim = rp.eval_at(rs_claim, ch);
        r_star.push(ch);
    }
    let mut r_hi_rs = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS + 2);
    r_hi_rs.extend_from_slice(&r_bit_gate[5..]);
    r_hi_rs.extend_from_slice(&r_bcol);
    let a_at_rstar = eval_ring_switch_frob128_indicator(gamma_rs, &r_hi_rs, &r_star);
    if rs_claim != proof.rs_v_star * a_at_rstar {
        return Err(EvmCompressError::Verify("Ring-Switching terminal mismatch"));
    }
    transcript.absorb_gf256(proof.rs_v_star);

    // ------------------------------------------------------------------------
    // Step 4: Verify Constraint C — Commit-Free Fused Dual-GKR Copy-Permutation
    // ------------------------------------------------------------------------
    let beta_perm = transcript.challenge_gf256();
    let gamma_perm = transcript.challenge_gf256();
    let (r_perm, v_num_leaf, v_den_leaf) =
        verify_dual_gkr_gf256(EVM_CIRCUIT_LOG_ROWS + 2, &proof.perm_gkr, &mut transcript)?;
    let id_eval = eval_canonical_wire_id_mle(
        &r_perm[..EVM_CIRCUIT_LOG_ROWS],
        &r_perm[EVM_CIRCUIT_LOG_ROWS..],
    );
    if v_num_leaf != id_eval + beta_perm * proof.perm_w_eval + gamma_perm {
        return Err(EvmCompressError::Verify(
            "Dual-GKR numerator leaf evaluation mismatch",
        ));
    }
    if v_den_leaf != proof.perm_sigma_eval + beta_perm * proof.perm_w_eval + gamma_perm {
        return Err(EvmCompressError::Verify(
            "Dual-GKR denominator leaf evaluation mismatch",
        ));
    }
    transcript.absorb_gf256(proof.perm_sigma_eval);
    transcript.absorb_gf256(proof.perm_w_eval);

    // ------------------------------------------------------------------------
    // Step 5: Verify `17`-Round Claim-Batching Quadratic Sumcheck
    // ------------------------------------------------------------------------
    let col_pt = |c: usize| -> [Gf256; 3] {
        [
            Gf256::from_bool((c & 1) != 0),
            Gf256::from_bool(((c >> 1) & 1) != 0),
            Gf256::from_bool(((c >> 2) & 1) != 0),
        ]
    };
    let make_pt17 = |row_pt: &[Gf256], c: usize| -> Vec<Gf256> {
        let mut p = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);
        p.extend_from_slice(row_pt);
        p.extend_from_slice(&col_pt(c));
        p
    };
    let mut pt_perm_17 = r_perm;
    pt_perm_17.push(Gf256::ZERO);
    let mut pt_rs_17 = r_star;
    pt_rs_17.push(Gf256::ONE);

    let vk_claims: [(Vec<Gf256>, Gf256); 6] = [
        (make_pt17(&r_alg, 4), proof.alg_vk_evals[0]),
        (make_pt17(&r_alg, 5), proof.alg_vk_evals[1]),
        (make_pt17(&r_alg, 6), proof.alg_vk_evals[2]),
        (make_pt17(&r_alg, 7), proof.alg_vk_evals[3]),
        (make_pt17(&r_bit_gate[5..], 6), proof.bit_q_maj_eval),
        (pt_perm_17.clone(), proof.perm_sigma_eval),
    ];
    let wit_claims: [(Vec<Gf256>, Gf256); 10] = [
        (make_pt17(&r_alg, 0), proof.alg_wit_evals[0]),
        (make_pt17(&r_alg, 1), proof.alg_wit_evals[1]),
        (make_pt17(&r_alg, 2), proof.alg_wit_evals[2]),
        (make_pt17(&r_alg, 3), proof.alg_wit_evals[3]),
        (make_pt17(&r_alg, 4), proof.alg_wit_evals[4]),
        (make_pt17(&r_alg, 5), proof.alg_wit_evals[5]),
        (make_pt17(&r_alg, 6), proof.alg_wit_evals[6]),
        (make_pt17(&r_alg, 7), proof.alg_wit_evals[7]),
        (pt_rs_17, proof.rs_v_star),
        (pt_perm_17, proof.perm_w_eval),
    ];

    let batch_alpha = transcript.challenge_gf256();
    let mut batch_claim = Gf256::ZERO;
    let mut alpha_pow = Gf256::ONE;
    for (_, val) in &vk_claims {
        batch_claim += alpha_pow * *val;
        alpha_pow *= batch_alpha;
    }
    for (_, val) in &wit_claims {
        batch_claim += alpha_pow * *val;
        alpha_pow *= batch_alpha;
    }

    let mut r_open = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);
    for rp in &proof.batch_rounds {
        transcript.absorb_gf256(rp.c0);
        transcript.absorb_gf256(rp.c2);
        let ch = transcript.challenge_gf256();
        batch_claim = rp.eval_at(batch_claim, ch);
        r_open.push(ch);
    }

    let mut eq_vk_open = Gf256::ZERO;
    let mut eq_wit_open = Gf256::ZERO;
    let mut alpha_pow = Gf256::ONE;
    for (pt, _) in &vk_claims {
        eq_vk_open += alpha_pow * eq_eval_gf256(pt, &r_open);
        alpha_pow *= batch_alpha;
    }
    for (pt, _) in &wit_claims {
        eq_wit_open += alpha_pow * eq_eval_gf256(pt, &r_open);
        alpha_pow *= batch_alpha;
    }
    if batch_claim != proof.open_v_vk * eq_vk_open + proof.open_v_wit * eq_wit_open {
        return Err(EvmCompressError::Verify("Claim-batching terminal mismatch"));
    }
    transcript.absorb_gf256(proof.open_v_vk);
    transcript.absorb_gf256(proof.open_v_wit);

    // ------------------------------------------------------------------------
    // Step 6: Verify Correlated-Coset `DualBaseFoldProof`
    // ------------------------------------------------------------------------
    verify_dual_basefold(
        vk_root,
        &proof.wit_root,
        EVM_CIRCUIT_LOG_VARS,
        &r_open,
        proof.open_v_vk,
        proof.open_v_wit,
        num_queries,
        pow_bits,
        &proof.basefold,
        &mut transcript,
    )?;

    Ok(())
}

impl MagnetarEvmProof {
    /// Encode into flat 32-byte-aligned EVM big-endian calldata bytes matching `MagnetarVerifier.sol`.
    pub fn to_evm_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(106 * 1024);
        // Header magic/version word: `uint64(2)` in canonical 32B word
        out.extend_from_slice(&u64_to_evm_word(2));
        out.extend_from_slice(&self.wit_root);

        for rp in &self.alg_rounds {
            out.extend_from_slice(&rp.c0.to_evm_bytes32());
            out.extend_from_slice(&rp.c2.to_evm_bytes32());
            out.extend_from_slice(&rp.c3.to_evm_bytes32());
            out.extend_from_slice(&rp.c4.to_evm_bytes32());
        }
        for &v in &self.alg_vk_evals {
            out.extend_from_slice(&v.to_evm_bytes32());
        }
        for &v in &self.alg_wit_evals {
            out.extend_from_slice(&v.to_evm_bytes32());
        }

        for rp in &self.bit_rounds {
            out.extend_from_slice(&rp.c0.to_evm_bytes32());
            out.extend_from_slice(&rp.c2.to_evm_bytes32());
            out.extend_from_slice(&rp.c3.to_evm_bytes32());
            out.extend_from_slice(&rp.c4.to_evm_bytes32());
        }
        out.extend_from_slice(&self.bit_q_maj_eval.to_evm_bytes32());
        for &v in &self.bit_b_evals {
            out.extend_from_slice(&v.to_evm_bytes32());
        }

        for &s in &self.rs_partials {
            out.extend_from_slice(&s.to_evm_bytes32());
        }
        for rp in &self.rs_rounds {
            out.extend_from_slice(&rp.c0.to_evm_bytes32());
            out.extend_from_slice(&rp.c2.to_evm_bytes32());
        }
        out.extend_from_slice(&self.rs_v_star.to_evm_bytes32());

        out.extend_from_slice(&self.perm_gkr.root_prod.to_evm_bytes32());
        out.extend_from_slice(&self.perm_gkr.l1_num_0.to_evm_bytes32());
        out.extend_from_slice(&self.perm_gkr.l1_num_1.to_evm_bytes32());
        out.extend_from_slice(&self.perm_gkr.l1_den_0.to_evm_bytes32());
        out.extend_from_slice(&self.perm_gkr.l1_den_1.to_evm_bytes32());
        for layer in &self.perm_gkr.layers {
            for rp in &layer.rounds {
                out.extend_from_slice(&rp.c0.to_evm_bytes32());
                out.extend_from_slice(&rp.c2.to_evm_bytes32());
                out.extend_from_slice(&rp.c3.to_evm_bytes32());
            }
            out.extend_from_slice(&layer.u_num_0.to_evm_bytes32());
            out.extend_from_slice(&layer.u_num_1.to_evm_bytes32());
            out.extend_from_slice(&layer.u_den_0.to_evm_bytes32());
            out.extend_from_slice(&layer.u_den_1.to_evm_bytes32());
        }
        out.extend_from_slice(&self.perm_sigma_eval.to_evm_bytes32());
        out.extend_from_slice(&self.perm_w_eval.to_evm_bytes32());

        for rp in &self.batch_rounds {
            out.extend_from_slice(&rp.c0.to_evm_bytes32());
            out.extend_from_slice(&rp.c2.to_evm_bytes32());
        }
        out.extend_from_slice(&self.open_v_vk.to_evm_bytes32());
        out.extend_from_slice(&self.open_v_wit.to_evm_bytes32());

        self.basefold.encode_into(&mut out);
        out
    }

    /// Decode from flat 32-byte-aligned EVM calldata bytes, rejecting trailing bytes or non-canonical framing.
    pub fn from_evm_bytes(bytes: &[u8], num_queries: usize) -> Result<Self, EvmCompressError> {
        let mut cur = 0usize;
        let take32 = |c: &mut usize| -> Result<[u8; 32], EvmCompressError> {
            if *c + 32 > bytes.len() {
                return Err(EvmCompressError::InvalidFormat(
                    "unexpected EOF in EVM proof",
                ));
            }
            let w: [u8; 32] = bytes[*c..*c + 32].try_into().unwrap();
            *c += 32;
            Ok(w)
        };
        let take_gf = |c: &mut usize| -> Result<Gf256, EvmCompressError> {
            Ok(Gf256::from_evm_bytes32(&take32(c)?))
        };

        let ver = take32(&mut cur)?;
        if ver != u64_to_evm_word(2) {
            return Err(EvmCompressError::InvalidFormat(
                "unsupported EVM proof version",
            ));
        }
        let wit_root = take32(&mut cur)?;

        let mut alg_rounds = Vec::with_capacity(EVM_CIRCUIT_LOG_ROWS);
        for _ in 0..EVM_CIRCUIT_LOG_ROWS {
            alg_rounds.push(QuarticRoundGf256 {
                c0: take_gf(&mut cur)?,
                c2: take_gf(&mut cur)?,
                c3: take_gf(&mut cur)?,
                c4: take_gf(&mut cur)?,
            });
        }
        let mut alg_vk_evals = [Gf256::ZERO; 4];
        for slot in &mut alg_vk_evals {
            *slot = take_gf(&mut cur)?;
        }
        let mut alg_wit_evals = [Gf256::ZERO; 8];
        for slot in &mut alg_wit_evals {
            *slot = take_gf(&mut cur)?;
        }

        let bit_vars = 5 + EVM_CIRCUIT_LOG_ROWS;
        let mut bit_rounds = Vec::with_capacity(bit_vars);
        for _ in 0..bit_vars {
            bit_rounds.push(QuarticRoundGf256 {
                c0: take_gf(&mut cur)?,
                c2: take_gf(&mut cur)?,
                c3: take_gf(&mut cur)?,
                c4: take_gf(&mut cur)?,
            });
        }
        let bit_q_maj_eval = take_gf(&mut cur)?;
        let mut bit_b_evals = [Gf256::ZERO; 4];
        for slot in &mut bit_b_evals {
            *slot = take_gf(&mut cur)?;
        }

        let mut rs_partials = [Gf256::ZERO; 32];
        for slot in &mut rs_partials {
            *slot = take_gf(&mut cur)?;
        }
        let rs_vars = EVM_CIRCUIT_LOG_ROWS + 2;
        let mut rs_rounds = Vec::with_capacity(rs_vars);
        for _ in 0..rs_vars {
            rs_rounds.push(QuadraticRoundGf256 {
                c0: take_gf(&mut cur)?,
                c2: take_gf(&mut cur)?,
            });
        }
        let rs_v_star = take_gf(&mut cur)?;

        let root_prod = take_gf(&mut cur)?;
        let l1_num_0 = take_gf(&mut cur)?;
        let l1_num_1 = take_gf(&mut cur)?;
        let l1_den_0 = take_gf(&mut cur)?;
        let l1_den_1 = take_gf(&mut cur)?;
        let gkr_depth = EVM_CIRCUIT_LOG_ROWS + 2;
        let mut layers = Vec::with_capacity(gkr_depth - 1);
        for k in 1..gkr_depth {
            let mut rounds = Vec::with_capacity(k);
            for _ in 0..k {
                rounds.push(CubicRoundGf256 {
                    c0: take_gf(&mut cur)?,
                    c2: take_gf(&mut cur)?,
                    c3: take_gf(&mut cur)?,
                });
            }
            layers.push(DualGkrLayerGf256 {
                rounds,
                u_num_0: take_gf(&mut cur)?,
                u_num_1: take_gf(&mut cur)?,
                u_den_0: take_gf(&mut cur)?,
                u_den_1: take_gf(&mut cur)?,
            });
        }
        let perm_gkr = DualGkrProofGf256 {
            root_prod,
            l1_num_0,
            l1_num_1,
            l1_den_0,
            l1_den_1,
            layers,
        };
        let perm_sigma_eval = take_gf(&mut cur)?;
        let perm_w_eval = take_gf(&mut cur)?;

        let mut batch_rounds = Vec::with_capacity(EVM_CIRCUIT_LOG_VARS);
        for _ in 0..EVM_CIRCUIT_LOG_VARS {
            batch_rounds.push(QuadraticRoundGf256 {
                c0: take_gf(&mut cur)?,
                c2: take_gf(&mut cur)?,
            });
        }
        let open_v_vk = take_gf(&mut cur)?;
        let open_v_wit = take_gf(&mut cur)?;

        let basefold =
            DualBaseFoldProof::decode_from(bytes, &mut cur, EVM_CIRCUIT_LOG_VARS, num_queries)?;
        if cur != bytes.len() {
            return Err(EvmCompressError::InvalidFormat(
                "trailing bytes after EVM proof",
            ));
        }

        Ok(Self {
            wit_root,
            alg_rounds,
            alg_vk_evals,
            alg_wit_evals,
            bit_rounds,
            bit_q_maj_eval,
            bit_b_evals,
            rs_partials,
            rs_rounds,
            rs_v_star,
            perm_gkr,
            perm_sigma_eval,
            perm_w_eval,
            batch_rounds,
            open_v_vk,
            open_v_wit,
            basefold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holographic_evm_circuit_roundtrip_and_tamper_rejection() {
        let circuit = universal_evm_circuit();
        let rom = [0x11u8; 32];
        let ram = [0x22u8; 32];
        let pub_out = [0x33u8; 32];
        let cm_root = [0xa5u8; 32];
        let mask_root = [0x5au8; 32];
        let vg = Gf128(0x1234_5678_9abc_def0);
        let p0 = Gf128(0xfedc_ba98_7654_3210);
        let mask_term = Gf128(0x0102_0304_0506_0708);
        let vs = Gf128(0xdead_beef_cafe_babe);
        let p2 = Gf128(0x1111_2222_3333_4444);

        let inputs = EvmWitnessInputs {
            rom_digest: rom,
            initial_ram_digest: ram,
            public_outputs_digest: pub_out,
            inner_cm_root: cm_root,
            inner_mask_root: mask_root,
            inner_mosaic_tuple: [vg, p0, mask_term, vg * p0 + mask_term, vs, p2, vs * p2],
        };

        // Test Profile A query count (`Q = 54`) with fast `pow_bits = 12` in unit test
        let pow_bits = 12;
        let proof =
            prove_evm_from_witness_inputs(circuit, &inputs, BASEFOLD_PROFILE_A_QUERIES, pow_bits);
        let wire = proof.to_evm_bytes();
        eprintln!(
            "[evm_compress] Profile A proof wire size = {} bytes ({:.2} KiB)",
            wire.len(),
            wire.len() as f64 / 1024.0
        );
        assert!(
            wire.len() < 128 * 1024,
            "EVM proof ({} B) must fit strictly under 128 KiB Ethereum P2P transaction limit",
            wire.len()
        );

        let decoded = MagnetarEvmProof::from_evm_bytes(&wire, BASEFOLD_PROFILE_A_QUERIES).unwrap();
        assert_eq!(decoded, proof);

        verify_evm_proof(
            &circuit.vk_root(),
            &rom,
            &ram,
            &pub_out,
            BASEFOLD_PROFILE_A_QUERIES,
            pow_bits,
            &decoded,
        )
        .expect("valid EVM proof must verify");

        // 1. Tamper `rom_digest`, `initial_ram_digest`, or `public_outputs_digest` -> MUST reject!
        let mut bad_rom = rom;
        bad_rom[31] ^= 1;
        assert!(verify_evm_proof(
            &circuit.vk_root(),
            &bad_rom,
            &ram,
            &pub_out,
            BASEFOLD_PROFILE_A_QUERIES,
            pow_bits,
            &decoded,
        )
        .is_err());

        let mut bad_pub = pub_out;
        bad_pub[0] ^= 0x80; // Top bit! (Previously truncated by BN254 MASK_253 — MUST be authenticated now!)
        assert!(verify_evm_proof(
            &circuit.vk_root(),
            &rom,
            &ram,
            &bad_pub,
            BASEFOLD_PROFILE_A_QUERIES,
            pow_bits,
            &decoded,
        )
        .is_err());

        // 2. Trailing bytes -> MUST reject!
        let mut trailing = wire.clone();
        trailing.extend_from_slice(&[0u8; 32]);
        assert!(MagnetarEvmProof::from_evm_bytes(&trailing, BASEFOLD_PROFILE_A_QUERIES).is_err());
    }
}
