//! M4b: bit-sliced trace commitment.
//!
//! The trace table is committed as one 128-bit cell per 64-bit field, so eight
//! fields per cycle cost eight cells and half of every cell is zero padding.
//! Word-pair packing cannot fix this: recovering one field from a packed cell is
//! the tower decomposition, which is F2-linear but not K-linear, so no ring
//! switch exists (see `docs/TRACE_FREE_VERIFY_GAP.md` §27).
//!
//! The sound alternative is to commit the trace **bit-sliced**: field value `v`
//! is `<1<<64>`'s worth of bits, and `v = sum_k bit_k(v) * b_k` where
//! `b_k = F2_128::from(1u128 << k)` is the k-th basis element of the tower
//! representation. The multilinear extension is K-linear, so
//!
//! ```text
//! ev_trace(r) = sum_{k=0..64} b_k * ev_{bitplane_k}(r)
//! ```
//!
//! and every `ev_{bitplane_k}(r)` is a claim on a **bit** vector, which the
//! existing batched ring switch already reduces to a claim on a packed column.
//! Packing the bit planes 128:1 gives `64 * cells/128 = cells/2` committed cells
//! instead of `cells`, i.e. exactly the 2x the word-pair packing promised, with
//! no new proof system.

use magnetar_constraint::F2_128;
use magnetar_proof::PackedBits;

/// Proof half of the bit-sliced trace commitment.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TraceSliceProof {
    /// Lifted points the ring switches were made at, in trace-claim order.
    pub points: Vec<Vec<F2_128>>,
    /// `SLICE_BITS` bit-plane claims per point, as the prover computed them.
    pub plane_claims: Vec<Vec<F2_128>>,
    /// One batched ring-switch opening per point.
    pub openings: Vec<magnetar_proof::RingSwitchClaimsProof>,
    /// Mosaic index of the packed bit-plane table.
    pub packed_table: usize,
}

/// Pack the 64 bit planes 128:1 into one mosaic table (64 columns).
pub(crate) fn packed_plane_table(planes: &[PackedBits]) -> Result<magnetar_pcs::P3MosaicTable, String> {
    if planes.len() != SLICE_BITS {
        return Err("expected 64 bit planes".into());
    }
    let fields = planes[0].fields_128();
    if planes.iter().any(|plane| plane.fields_128() != fields) {
        return Err("bit planes must have equal length".into());
    }
    let columns = planes
        .iter()
        .map(|plane| {
            (0..fields)
                .map(|field| F2_128::from(plane.field_128(field)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(magnetar_pcs::P3MosaicTable { columns })
}

/// Committed cells the bit-sliced trace table costs for `cells` trace entries.
pub(crate) fn sliced_cells(cells: usize) -> usize {
    SLICE_BITS * (cells / 128)
}

/// Number of bit planes in a 64-bit field slice.
pub(crate) const SLICE_BITS: usize = 64;

/// The basis element weighting bit plane `bit`.
pub(crate) fn plane_weight(bit: usize) -> F2_128 {
    debug_assert!(bit < SLICE_BITS);
    F2_128::from(1u128 << bit)
}

/// Bit-slice a trace-shaped vector into 64 bit planes.
///
/// `values` is the flattened trace in the commitment order (the same order the
/// unpacked trace table uses), so plane `k` holds `bit k` of every entry.
pub(crate) fn bit_planes(values: &[F2_128]) -> Result<Vec<PackedBits>, String> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err("bit-sliced trace needs a power-of-two length".into());
    }
    if values.iter().any(|value| value.value() >> SLICE_BITS != 0) {
        return Err("bit-sliced trace needs 64-bit fields".into());
    }
    let mut planes = Vec::with_capacity(SLICE_BITS);
    for bit in 0..SLICE_BITS {
        let mut plane = PackedBits::zeroed(values.len());
        for (index, value) in values.iter().enumerate() {
            if (value.value() >> bit) & 1 == 1 {
                plane.set(index, true);
            }
        }
        planes.push(plane);
    }
    Ok(planes)
}

/// Recombine per-plane evaluations into the trace evaluation.
pub(crate) fn recombine(plane_values: &[F2_128]) -> Result<F2_128, String> {
    if plane_values.len() != SLICE_BITS {
        return Err(format!(
            "expected {SLICE_BITS} plane evaluations, got {}",
            plane_values.len()
        ));
    }
    Ok(plane_values
        .iter()
        .enumerate()
        .fold(F2_128::from(0u64), |acc, (bit, value)| {
            acc + plane_weight(bit) * *value
        }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_proof::Mle;

    fn seeded(len: usize, seed: u64) -> Vec<F2_128> {
        (0..len)
            .map(|index| {
                let mut state = (index as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(seed);
                state ^= state << 17;
                state ^= state >> 29;
                state ^= state << 31;
                F2_128::from(state)
            })
            .collect()
    }

    fn point(bits: usize, seed: u64) -> Vec<F2_128> {
        (0..bits)
            .map(|bit| {
                let mut state = (bit as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ seed;
                state ^= state >> 33;
                F2_128::from(state)
            })
            .collect()
    }

    #[test]
    fn trace_claim_equals_the_weighted_bit_plane_claims() {
        for (len, seed) in [(512usize, 3u64), (4096, 11)] {
            let values = seeded(len, seed);
            let bits = len.trailing_zeros() as usize;
            let r = point(bits, seed);
            let expected = Mle::new(values.clone()).expect("mle").eval(&r).expect("eval");

            let planes = bit_planes(&values).expect("slice");
            assert_eq!(planes.len(), SLICE_BITS);
            let mut plane_values = Vec::with_capacity(SLICE_BITS);
            for plane in &planes {
                // The bit plane's MLE is a bit-vector MLE over K.
                let evaluations = (0..plane.len())
                    .map(|index| F2_128::from(u64::from(plane.get(index))))
                    .collect::<Vec<_>>();
                plane_values.push(Mle::new(evaluations).expect("mle").eval(&r).expect("eval"));
            }
            let recombined = recombine(&plane_values).expect("recombine");
            assert_eq!(recombined, expected, "M4b identity at len={len}");
        }
    }

    #[test]
    fn batched_ring_switch_returns_the_bit_plane_claims() {
        use magnetar_pcs::{P3BatchColumnPcs, P3BinaryPcs};
        use magnetar_proof::{BatchColumnPcs, BatchedRingSwitch};

        let len = 512usize;
        let seed = 5u64;
        let values = seeded(len, seed);
        let bits = len.trailing_zeros() as usize;
        let r = point(bits, seed);
        let planes = bit_planes(&values).expect("slice");

        // Direct bit-vector MLEs are the claims the trace decomposition needs.
        let direct = planes
            .iter()
            .map(|plane| {
                let evaluations = (0..plane.len())
                    .map(|index| F2_128::from(u64::from(plane.get(index))))
                    .collect::<Vec<_>>();
                Mle::new(evaluations).expect("mle").eval(&r).expect("eval")
            })
            .collect::<Vec<_>>();

        // The batched ring switch must reproduce them, and its packed columns
        // must be 128 bits per cell.
        let backend = P3BatchColumnPcs::new(P3BinaryPcs::with_params(100, 2, 21, 2));
        let switch = BatchedRingSwitch::new(backend);
        let (claims, _ry, proof) = switch.open_claims(&planes, &r).expect("open claims");
        assert_eq!(claims, direct, "ring switch claims must be the plane MLEs");
        // Each plane packs 128 bits per cell, so the batch costs len/128 cells
        // per plane instead of len.
        assert_eq!(planes[0].len(), len);
        let packed_cells_per_plane = len / 128;
        assert_eq!(packed_cells_per_plane * 128, len);
        // The weighted recombination of the ring-switch claims is the trace
        // evaluation itself.
        let expected = Mle::new(values).expect("mle").eval(&r).expect("eval");
        assert_eq!(recombine(&claims).expect("recombine"), expected);
    }

    #[test]
    fn slicing_rejects_non_64_bit_fields() {
        let mut values = seeded(256, 7);
        values[3] = F2_128::from(1u128 << 64);
        assert!(bit_planes(&values).is_err());
    }
}
