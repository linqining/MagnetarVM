//! Bare-metal `#![no_std]` guest runtime for MagnetarVM applications.
//!
//! # Quick Start (Guest Program)
//!
//! ```rust,ignore
//! #![no_std]
//! #![no_main]
//! extern crate alloc;
//!
//! magnetar_guest::entrypoint!(main);
//!
//! fn main() {
//!     let secret = magnetar_guest::io::read_bytes();
//!     let hash = magnetar_guest::precompile::sha256(&secret);
//!     magnetar_guest::io::commit_digest(&hash);
//! }
//! ```

#![no_std]
extern crate alloc;

#[cfg(all(target_arch = "riscv64", feature = "rt"))]
pub mod alloc_rt;
pub mod ccs;
pub mod ec;
pub mod io;
pub mod memops;
pub mod poseidon;
pub mod precompile;
pub mod syscall;

/// Define the bare-metal guest entry point for a MagnetarVM application.
///
/// Expands to `#[no_mangle] pub extern "C" fn rust_main()` which invokes `$main`
/// and cleanly terminates the VM via `SYS_EXIT(0)`.
#[macro_export]
macro_rules! entrypoint {
    ($main:path) => {
        #[no_mangle]
        pub extern "C" fn rust_main() {
            let f: fn() = $main;
            f();
            $crate::syscall::sys_exit(0);
        }
    };
}
