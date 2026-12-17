#![no_std]
#![no_main]

extern crate alloc;

use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    // Read private input bytes from the host hint tape (SYS_HINT).
    let preimage = io::read_bytes();

    // Hash with MagnetarVM's accelerated SHA-256 compression precompile.
    let digest = precompile::sha256(&preimage);

    // Commit the 32-byte digest as the public output (SYS_COMMIT -> x36..x39).
    io::commit_digest(&digest);
}
