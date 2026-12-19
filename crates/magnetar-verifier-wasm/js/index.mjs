/**
 * Zero-dependency ESM wrapper for `magnetar-verifier-wasm` (`wasm32-unknown-unknown`).
 *
 * Verifies post-quantum 120-bit Zero-Knowledge MagnetarVM proofs (single-shot inline ROM,
 * O(1) CommittedRom, RecursiveRootZk, and ContinuationRootZk) directly in browsers and Node.js.
 */

export const STATUS_OK = 0;
export const STATUS_BAD_ROM = 1;
export const STATUS_BAD_RAM = 2;
export const STATUS_BAD_PROOF = 3;
export const STATUS_VERIFY_FAILED = 4;
export const STATUS_BAD_STATEMENT = 5;

const STATUS_MESSAGES = {
  [STATUS_OK]: "ok",
  [STATUS_BAD_ROM]: "invalid ROM or CommittedRomHeader wire encoding",
  [STATUS_BAD_RAM]: "invalid SparseInitialRam wire encoding",
  [STATUS_BAD_PROOF]: "invalid CommittedZkProof wire encoding",
  [STATUS_VERIFY_FAILED]: "cryptographic proof verification failed",
  [STATUS_BAD_STATEMENT]: "invalid RecursionStatement or ContinuationStatement wire encoding",
};

export class MagnetarVerifyError extends Error {
  /** @param {number} code */
  constructor(code) {
    const msg = STATUS_MESSAGES[code] ?? `unknown verification status (${code})`;
    super(`MagnetarVM WASM verification failed (code ${code}): ${msg}`);
    this.name = "MagnetarVerifyError";
    this.code = code;
  }
}

/**
 * @param {Uint8Array | ArrayBuffer} input
 * @returns {Uint8Array}
 */
function asU8(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError("expected Uint8Array or ArrayBuffer");
}

export class MagnetarVerifierWasm {
  /** @param {WebAssembly.Instance} instance */
  constructor(instance) {
    this._instance = instance;
    this._exports = instance.exports;
  }

  /**
   * Instantiate from raw `.wasm` bytes (works in both browsers and Node.js).
   * @param {BufferSource} wasmBytes
   * @returns {Promise<MagnetarVerifierWasm>}
   */
  static async fromBytes(wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new MagnetarVerifierWasm(instance);
  }

  /**
   * Instantiate from a `Response` via `WebAssembly.instantiateStreaming` (browsers).
   * @param {Response | Promise<Response>} response
   * @returns {Promise<MagnetarVerifierWasm>}
   */
  static async fromResponse(response) {
    const { instance } = await WebAssembly.instantiateStreaming(response, {});
    return new MagnetarVerifierWasm(instance);
  }

  /**
   * Copy JS bytes into WASM linear memory; caller must free with `_free(ptr, len)`.
   * @param {Uint8Array} bytes
   * @returns {[number, number]}
   */
  _copyIn(bytes) {
    const len = bytes.byteLength;
    const ptr = this._exports.wasm_alloc(len);
    if (len > 0) {
      new Uint8Array(this._exports.memory.buffer, ptr, len).set(bytes);
    }
    return [ptr, len];
  }

  /**
   * @param {number} ptr
   * @param {number} len
   */
  _free(ptr, len) {
    if (ptr !== 0 && len > 0) {
      this._exports.wasm_free(ptr, len);
    }
  }

  /**
   * Verify a 120-bit ZK proof with inline `PreprocessedRom`.
   * Returns the cryptographically bound 32-byte `SYS_COMMIT` public output digest.
   *
   * @param {Uint8Array} romBytes
   * @param {Uint8Array} ramBytes
   * @param {Uint8Array} proofBytes
   * @returns {Uint8Array}
   */
  verifyZk(romBytes, ramBytes, proofBytes) {
    const rom = asU8(romBytes);
    const ram = asU8(ramBytes);
    const proof = asU8(proofBytes);
    const [romPtr, romLen] = this._copyIn(rom);
    const [ramPtr, ramLen] = this._copyIn(ram);
    const [proofPtr, proofLen] = this._copyIn(proof);
    const outPtr = this._exports.wasm_alloc(32);
    try {
      const code = this._exports.wasm_verify_zk(
        romPtr,
        romLen,
        ramPtr,
        ramLen,
        proofPtr,
        proofLen,
        outPtr,
      );
      if (code !== STATUS_OK) {
        throw new MagnetarVerifyError(code);
      }
      return new Uint8Array(this._exports.memory.buffer, outPtr, 32).slice();
    } finally {
      this._free(outPtr, 32);
      this._free(proofPtr, proofLen);
      this._free(ramPtr, ramLen);
      this._free(romPtr, romLen);
    }
  }

  /**
   * Verify a 120-bit ZK proof against a succinct `CommittedRomHeader` (O(1) ROM size).
   * Returns the cryptographically bound 32-byte `SYS_COMMIT` public output digest.
   *
   * @param {Uint8Array} romHdrBytes
   * @param {Uint8Array} ramBytes
   * @param {Uint8Array} proofBytes
   * @returns {Uint8Array}
   */
  verifyZkCommittedRom(romHdrBytes, ramBytes, proofBytes) {
    const romHdr = asU8(romHdrBytes);
    const ram = asU8(ramBytes);
    const proof = asU8(proofBytes);
    const [hdrPtr, hdrLen] = this._copyIn(romHdr);
    const [ramPtr, ramLen] = this._copyIn(ram);
    const [proofPtr, proofLen] = this._copyIn(proof);
    const outPtr = this._exports.wasm_alloc(32);
    try {
      const code = this._exports.wasm_verify_zk_committed_rom(
        hdrPtr,
        hdrLen,
        ramPtr,
        ramLen,
        proofPtr,
        proofLen,
        outPtr,
      );
      if (code !== STATUS_OK) {
        throw new MagnetarVerifyError(code);
      }
      return new Uint8Array(this._exports.memory.buffer, outPtr, 32).slice();
    } finally {
      this._free(outPtr, 32);
      this._free(proofPtr, proofLen);
      this._free(ramPtr, ramLen);
      this._free(hdrPtr, hdrLen);
    }
  }

  /**
   * Verify a 120-bit ZK recursive root proof (`RecursionStatement` + `CommittedZkProof`),
   * cryptographically binding both the verifier ELF and the application `(appRomDigest32, appRamDigest32)`.
   * Returns the authenticated 32-byte `stmt.folded_io_digest`.
   *
   * @param {Uint8Array} verifierRomHdrBytes
   * @param {Uint8Array} verifierRamBytes
   * @param {Uint8Array} expectedAppRomDigest32
   * @param {Uint8Array} expectedAppRamDigest32
   * @param {Uint8Array} stmtBytes
   * @param {Uint8Array} proofBytes
   * @returns {Uint8Array}
   */
  verifyRecursiveRootZk(
    verifierRomHdrBytes,
    verifierRamBytes,
    expectedAppRomDigest32,
    expectedAppRamDigest32,
    stmtBytes,
    proofBytes,
  ) {
    const appRom = asU8(expectedAppRomDigest32);
    const appRam = asU8(expectedAppRamDigest32);
    if (appRom.byteLength !== 32 || appRam.byteLength !== 32) {
      throw new RangeError("expectedAppRomDigest32 and expectedAppRamDigest32 must be 32 bytes each");
    }
    const hdr = asU8(verifierRomHdrBytes);
    const ram = asU8(verifierRamBytes);
    const stmt = asU8(stmtBytes);
    const proof = asU8(proofBytes);
    const [hdrPtr, hdrLen] = this._copyIn(hdr);
    const [ramPtr, ramLen] = this._copyIn(ram);
    const [arPtr, arLen] = this._copyIn(appRom);
    const [amPtr, amLen] = this._copyIn(appRam);
    const [stmtPtr, stmtLen] = this._copyIn(stmt);
    const [proofPtr, proofLen] = this._copyIn(proof);
    const outPtr = this._exports.wasm_alloc(32);
    try {
      const code = this._exports.wasm_verify_recursive_root_zk(
        hdrPtr,
        hdrLen,
        ramPtr,
        ramLen,
        arPtr,
        amPtr,
        stmtPtr,
        stmtLen,
        proofPtr,
        proofLen,
        outPtr,
      );
      if (code !== STATUS_OK) {
        throw new MagnetarVerifyError(code);
      }
      return new Uint8Array(this._exports.memory.buffer, outPtr, 32).slice();
    } finally {
      this._free(outPtr, 32);
      this._free(proofPtr, proofLen);
      this._free(stmtPtr, stmtLen);
      this._free(amPtr, amLen);
      this._free(arPtr, arLen);
      this._free(ramPtr, ramLen);
      this._free(hdrPtr, hdrLen);
    }
  }

  /**
   * Verify a finalized 120-bit ZK continuation recursive root proof in O(1) time,
   * cryptographically binding both the lift/join verifier ELFs and the application `(appRomDigest32, appRamDigest32)`.
   * Returns the authenticated 32-byte `stmt.pub_io_digest`.
   *
   * @param {Uint8Array} leafRomDigest32
   * @param {Uint8Array} leafRamDigest32
   * @param {Uint8Array} joinRomHdrBytes
   * @param {Uint8Array} joinRamBytes
   * @param {Uint8Array} expectedAppRomDigest32
   * @param {Uint8Array} expectedAppRamDigest32
   * @param {Uint8Array} stmtBytes
   * @param {Uint8Array} proofBytes
   * @returns {Uint8Array}
   */
  verifyContinuationRootZk(
    leafRomDigest32,
    leafRamDigest32,
    joinRomHdrBytes,
    joinRamBytes,
    expectedAppRomDigest32,
    expectedAppRamDigest32,
    stmtBytes,
    proofBytes,
  ) {
    const leafRom = asU8(leafRomDigest32);
    const leafRam = asU8(leafRamDigest32);
    const appRom = asU8(expectedAppRomDigest32);
    const appRam = asU8(expectedAppRamDigest32);
    if (
      leafRom.byteLength !== 32 ||
      leafRam.byteLength !== 32 ||
      appRom.byteLength !== 32 ||
      appRam.byteLength !== 32
    ) {
      throw new RangeError(
        "leafRomDigest32, leafRamDigest32, expectedAppRomDigest32, and expectedAppRamDigest32 must be 32 bytes each",
      );
    }
    const hdr = asU8(joinRomHdrBytes);
    const ram = asU8(joinRamBytes);
    const stmt = asU8(stmtBytes);
    const proof = asU8(proofBytes);
    const [lrPtr, lrLen] = this._copyIn(leafRom);
    const [lmPtr, lmLen] = this._copyIn(leafRam);
    const [hdrPtr, hdrLen] = this._copyIn(hdr);
    const [ramPtr, ramLen] = this._copyIn(ram);
    const [arPtr, arLen] = this._copyIn(appRom);
    const [amPtr, amLen] = this._copyIn(appRam);
    const [stmtPtr, stmtLen] = this._copyIn(stmt);
    const [proofPtr, proofLen] = this._copyIn(proof);
    const outPtr = this._exports.wasm_alloc(32);
    try {
      const code = this._exports.wasm_verify_continuation_root_zk(
        lrPtr,
        lmPtr,
        hdrPtr,
        hdrLen,
        ramPtr,
        ramLen,
        arPtr,
        amPtr,
        stmtPtr,
        stmtLen,
        proofPtr,
        proofLen,
        outPtr,
      );
      if (code !== STATUS_OK) {
        throw new MagnetarVerifyError(code);
      }
      return new Uint8Array(this._exports.memory.buffer, outPtr, 32).slice();
    } finally {
      this._free(outPtr, 32);
      this._free(proofPtr, proofLen);
      this._free(stmtPtr, stmtLen);
      this._free(amPtr, amLen);
      this._free(arPtr, arLen);
      this._free(ramPtr, ramLen);
      this._free(hdrPtr, hdrLen);
      this._free(lmPtr, lmLen);
      this._free(lrPtr, lrLen);
    }
  }
}
