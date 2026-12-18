export declare const STATUS_OK: 0;
export declare const STATUS_BAD_ROM: 1;
export declare const STATUS_BAD_RAM: 2;
export declare const STATUS_BAD_PROOF: 3;
export declare const STATUS_VERIFY_FAILED: 4;
export declare const STATUS_BAD_STATEMENT: 5;

export declare class MagnetarVerifyError extends Error {
  readonly code: number;
  constructor(code: number);
}

export declare class MagnetarVerifierWasm {
  static fromBytes(wasmBytes: BufferSource): Promise<MagnetarVerifierWasm>;
  static fromResponse(response: Response | Promise<Response>): Promise<MagnetarVerifierWasm>;

  verifyZk(
    romBytes: Uint8Array | ArrayBuffer,
    ramBytes: Uint8Array | ArrayBuffer,
    proofBytes: Uint8Array | ArrayBuffer,
  ): Uint8Array;

  verifyZkCommittedRom(
    romHdrBytes: Uint8Array | ArrayBuffer,
    ramBytes: Uint8Array | ArrayBuffer,
    proofBytes: Uint8Array | ArrayBuffer,
  ): Uint8Array;

  verifyRecursiveRootZk(
    verifierRomHdrBytes: Uint8Array | ArrayBuffer,
    verifierRamBytes: Uint8Array | ArrayBuffer,
    stmtBytes: Uint8Array | ArrayBuffer,
    proofBytes: Uint8Array | ArrayBuffer,
  ): Uint8Array;

  verifyContinuationRootZk(
    leafRomDigest32: Uint8Array | ArrayBuffer,
    leafRamDigest32: Uint8Array | ArrayBuffer,
    joinRomHdrBytes: Uint8Array | ArrayBuffer,
    joinRamBytes: Uint8Array | ArrayBuffer,
    stmtBytes: Uint8Array | ArrayBuffer,
    proofBytes: Uint8Array | ArrayBuffer,
  ): Uint8Array;
}
