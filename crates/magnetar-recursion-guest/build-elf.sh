#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
SYSROOT="$(rustc --print sysroot)"
VENDOR_DIR="$SYSROOT/lib/rustlib/src/rust/library/vendor"
RUSTC_BOOTSTRAP=1 cargo build \
  -Z build-std=core,alloc \
  -Z json-target-spec \
  --config "source.crates-io.replace-with=\"vendored-sources\"" \
  --config "source.vendored-sources.directory=\"$VENDOR_DIR\"" \
  --release --offline
