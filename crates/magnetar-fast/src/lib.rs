//! High-speed, paper-faithful Magnetar RV64I zkVM engine (ePrint 2026/2423).

pub mod bus;
pub mod ccs;
pub mod continuation;
pub mod elf;
pub mod evm_compress;
pub mod field;
pub mod gf256;
pub mod gpu;
pub mod guest_wire;
pub mod keccak_pcs;
pub mod ligerito;
pub mod magnetar;
pub mod mem_cont;
pub mod merkle;
pub mod mosaic;
pub mod muldiv;
pub mod ntt;
pub mod precompile;
pub mod profiler;
pub mod rng;
pub mod router;
pub mod rv64i;
pub mod sparse_ram;
pub mod sumcheck;
pub mod transcript;
pub mod tree_recursion;
pub mod twist_shout;
pub mod virtual_spartan;
pub mod workloads;
pub mod zk_sumcheck;

/// Current peak RSS of this process in bytes (macOS `ru_maxrss` is in bytes; Linux is KiB).
#[cfg(unix)]
pub fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            #[cfg(target_os = "macos")]
            {
                usage.ru_maxrss as u64
            }
            #[cfg(not(target_os = "macos"))]
            {
                (usage.ru_maxrss as u64) * 1024
            }
        } else {
            0
        }
    }
}

/// Current peak RSS of this process in bytes (unavailable without platform-specific APIs on non-Unix targets).
#[cfg(not(unix))]
pub fn peak_rss_bytes() -> u64 {
    0
}
