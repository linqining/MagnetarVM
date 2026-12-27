//! Linux-like RISC-V syscall numbers shared by the guest ABI and executor.

pub const SYS_EXIT: u64 = 93;
pub const SYS_READ: u64 = 63;
pub const SYS_WRITE: u64 = 64;
pub const SYS_HINT: u64 = 1000;
pub const SYS_CLOCK: u64 = 1001;
pub const SYS_HINT_LEN: u64 = 1002;
pub const SYS_COMMIT: u64 = 1003;
pub const SYS_HINT_READ16: u64 = 1004;

// Magnetar hardware precompile syscalls (a7 / x17)
pub const SYS_SHA256_COMPRESS: u64 = 0x0101;
pub const SYS_KECCAK_PERMUTE: u64 = 0x0102;
pub const SYS_GF128_MUL: u64 = 0x0103;
pub const SYS_GF128_DOT16: u64 = 0x0104;
pub const SYS_MUL32_8: u64 = 0x0105;
pub const SYS_NTT_BFLY8: u64 = 0x0106;
pub const SYS_GF128_MUL16: u64 = 0x0107;
pub const SYS_BLAKE3_COMPRESS: u64 = 0x0108;
pub const SYS_UINT256_MODMUL: u64 = 0x0109;
pub const SYS_VERIFY_DEFERRED: u64 = 0x010A;
pub const SYS_M31_MUL8: u64 = 0x010B;
pub const SYS_GFB254_MUL: u64 = 0x010C;

// Pluggable user-defined Structured CCS coprocessor syscalls (`0x0200..=0x020F`)
pub const SYS_CUSTOM_CCS_BASE: u64 = 0x0200;
pub const MAX_CUSTOM_CCS_SLOTS: usize = 16;
