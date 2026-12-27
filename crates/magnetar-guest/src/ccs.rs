//! Bare-metal `#![no_std]` guest interface for pluggable custom Structured CCS coprocessors.
//!
//! Each registered host plugin occupies a slot `SLOT in 0..16`, mapped to:
//! - syscall number `a7 = SYS_CUSTOM_CCS_BASE + SLOT` (`0x0200..=0x020F`)
//! - DMA bus tag `TAG_CUSTOM_CCS_BASE + SLOT` (`16..=31`)
//!
//! Calling convention (matches built-in precompiles):
//! - `a0`: pointer to `u64` output buffer (`out_ptr`)
//! - `a1`: pointer to `u64` input buffer (`in_ptr`)

/// Base syscall number for custom CCS coprocessor slots (`0x0200..=0x020F`).
pub const SYS_CUSTOM_CCS_BASE: u64 = 0x0200;

/// Maximum number of simultaneous custom CCS coprocessor slots.
pub const MAX_CUSTOM_CCS_SLOTS: usize = 16;

/// Invoke a registered custom CCS coprocessor plugin at `SLOT` (`0..16`).
///
/// # Safety
/// - `SLOT` must be strictly less than [`MAX_CUSTOM_CCS_SLOTS`] (`16`).
/// - `in_ptr` must be valid for reads of the plugin's declared input word count (`8`-byte aligned).
/// - `out_ptr` must be valid for writes of the plugin's declared output word count (`8`-byte aligned).
#[inline(always)]
pub unsafe fn call_ccs<const SLOT: u8>(in_ptr: *const u64, out_ptr: *mut u64) {
    assert!((SLOT as usize) < MAX_CUSTOM_CCS_SLOTS);
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!(
        "ecall",
        in("a0") out_ptr,
        in("a1") in_ptr,
        in("a7") SYS_CUSTOM_CCS_BASE + (SLOT as u64),
        options(nostack),
    );
    #[cfg(not(target_arch = "riscv64"))]
    {
        let _ = (in_ptr, out_ptr);
        panic!("call_ccs is only supported on target_arch = \"riscv64\"");
    }
}

/// Safe slice wrapper around [`call_ccs`].
///
/// The caller must ensure `inputs.len()` and `outputs.len()` match the word counts declared
/// in the host plugin's [`DualCcsSpec`] DMA layout, and both slices are `u64`-aligned.
#[inline(always)]
pub fn invoke_ccs<const SLOT: u8>(inputs: &[u64], outputs: &mut [u64]) {
    assert!((SLOT as usize) < MAX_CUSTOM_CCS_SLOTS);
    // SAFETY: slices are valid, properly aligned (`u64`), and caller guarantees length parity
    // with the registered plugin spec.
    unsafe {
        call_ccs::<SLOT>(inputs.as_ptr(), outputs.as_mut_ptr());
    }
}
