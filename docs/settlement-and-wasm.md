# Browser WASM & On-Chain EVM Settlement

MagnetarVM supports two complementary verification targets depending on your deployment environment:

1. **Client / Browser / Edge Web2 Verification** via `magnetar-verifier-wasm` (**275 KiB**, post-quantum, zero dependencies).
2. **On-Chain Ethereum / L2 Settlement** via `contracts/src/MagnetarVerifier.sol` + `magnetar_sdk::evm` (BN254 Groth16 outer-SNARK wrapper).

---

## 1. Browser & Node.js WASM Verifier (`crates/magnetar-verifier-wasm`)

`magnetar-verifier-wasm` compiles the `#![no_std]` `magnetar-verifier-guest` verifier (`verify_committed_magnetar_zk_guest`) directly to `wasm32-unknown-unknown` with **zero npm dependencies** and **no `wasm-bindgen` glue required**.

### Exported C-ABI (`wasm32-unknown-unknown`)

| Symbol | Signature | Description |
| :--- | :--- | :--- |
| `wasm_alloc` | `(len: usize) -> *mut u8` | Allocate `len` bytes in WASM linear memory |
| `wasm_free` | `(ptr: *mut u8, len: usize)` | Free a buffer previously allocated by `wasm_alloc` |
| `wasm_verify_zk` | `(rom_ptr, rom_len, ram_ptr, ram_len, proof_ptr, proof_len, out_digest_ptr) -> i32` | Verify a 120-bit ZK proof and write the 32-byte `SYS_COMMIT` digest to `out_digest_ptr` |

### Status Codes
- `0` (`STATUS_OK`): Cryptographic verification succeeded (`out_digest_ptr` holds the bound 32-byte `SYS_COMMIT` digest).
- `1` (`STATUS_BAD_ROM`): Malformed wire-encoded `PreprocessedRom`.
- `2` (`STATUS_BAD_RAM`): Malformed wire-encoded `SparseInitialRam`.
- `3` (`STATUS_BAD_PROOF`): Malformed wire-encoded `CommittedZkProof`.
- `4` (`STATUS_VERIFY_FAILED`): Cryptographic proof or public output mismatch (e.g., tampered proof/input/ROM).

### JavaScript / Browser Integration Example

```js
const { instance } = await WebAssembly.instantiateStreaming(
  fetch("/assets/magnetar_verifier.wasm"),
  {}
);
const { memory, wasm_alloc, wasm_free, wasm_verify_zk } = instance.exports;

const copyIn = (bytes) => {
  const ptr = wasm_alloc(bytes.length);
  new Uint8Array(memory.buffer, ptr, bytes.length).set(bytes);
  return ptr;
};

const rp = copyIn(romBytes);
const mp = copyIn(ramBytes);
const pp = copyIn(proofBytes);
const dp = wasm_alloc(32);

const status = wasm_verify_zk(rp, romBytes.length, mp, ramBytes.length, pp, proofBytes.length, dp);
const digest = new Uint8Array(memory.buffer, dp, 32).slice();

wasm_free(rp, romBytes.length);
wasm_free(mp, ramBytes.length);
wasm_free(pp, proofBytes.length);
wasm_free(dp, 32);
```

### Exporting WASM Fixtures from Rust Host Code

Use `magnetar_fast::guest_wire`:
- `encode_preprocessed_rom(pk.rom())`
- `encode_sparse_initial_ram(pk.initial_ram())`
- `encode_committed_zk_proof(&zk_proof)`

---

## 2. On-Chain EVM Settlement (`contracts/`)

Native MagnetarVM proofs (`~226–601 KiB`) are optimized for CPU/RAM efficiency and Web2/light-client verification. When settling state roots on Ethereum L1 or EVM rollups, an outer BN254 Groth16 wrapper compresses the Magnetar statement to 256 bytes verified by [`contracts/src/MagnetarVerifier.sol`](../contracts/src/MagnetarVerifier.sol) via EIP-196/197 precompiles (`0x06`, `0x07`, `0x08`).

### Statement Binding (`magnetar-sdk::evm`)

Both Solidity (`MagnetarVerifier.computePublicInput`) and Rust (`EvmPublicStatement::to_bn254_public_input`) derive the exact same 253-bit BN254 scalar (`< BN254_R`) with zero modular wrap ambiguity:

```rust
use magnetar_sdk::evm::EvmPublicStatement;

let stmt = EvmPublicStatement::from_vk_and_bundle(&vk, &bundle);
let bn254_public_input: [u8; 32] = stmt.to_bn254_public_input();
let abi_statement_bytes: [u8; 96] = stmt.encode_abi_statement();
```

### Running Solidity Tests

```bash
cd contracts
forge test -vvv
```
