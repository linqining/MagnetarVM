import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import {
  MagnetarVerifierWasm,
  MagnetarVerifyError,
  STATUS_VERIFY_FAILED,
} from "./index.mjs";

const wasmPath = process.argv[2];
const fixtureDir = process.argv[3];

if (!wasmPath || !fixtureDir) {
  console.error("Usage: node test_node.mjs <path/to/magnetar_verifier_wasm.wasm> <fixture_dir>");
  process.exit(1);
}

const wasmBytes = fs.readFileSync(wasmPath);
const verifier = await MagnetarVerifierWasm.fromBytes(wasmBytes);
const readBin = (name) => new Uint8Array(fs.readFileSync(path.join(fixtureDir, name)));

const inlineExpected = readBin("inline_expected_digest.bin");
const romBytes = readBin("inline_rom.bin");
const ramBytes = readBin("init_ram.bin");
const inlineProof = readBin("inline_zk_proof.bin");
const cromHdrBytes = readBin("committed_rom_hdr.bin");
const cromExpected = readBin("committed_rom_expected_digest.bin");
const cromProof = readBin("committed_rom_zk_proof.bin");
const appRomD = readBin("app_rom_digest.bin");
const appRamD = readBin("app_init_ram_digest.bin");
const recStmt = readBin("rec_stmt.bin");
const recExpectedFolded = readBin("rec_expected_folded.bin");
const contLeafRomD = readBin("cont_leaf_rom_d.bin");
const contLeafRamD = readBin("cont_leaf_ram_d.bin");
const contStmt = readBin("cont_stmt.bin");
const contProof = readBin("cont_zk_proof.bin");
const contExpectedIo = readBin("cont_expected_io.bin");

// 1. Inline-ROM 120-bit ZK proof
const t0 = performance.now();
const d1 = verifier.verifyZk(romBytes, ramBytes, inlineProof);
const dtInline = performance.now() - t0;
assert.deepEqual(d1, inlineExpected, "inline ZK digest mismatch");

// 2. O(1) CommittedRom 120-bit ZK proof
const t1 = performance.now();
const d2 = verifier.verifyZkCommittedRom(cromHdrBytes, ramBytes, cromProof);
const dtCrom = performance.now() - t1;
assert.deepEqual(d2, cromExpected, "CommittedRom ZK digest mismatch");

// 3. RecursiveRootZk proof
const t2 = performance.now();
const d3 = verifier.verifyRecursiveRootZk(
  cromHdrBytes,
  ramBytes,
  appRomD,
  appRamD,
  recStmt,
  cromProof,
);
const dtRec = performance.now() - t2;
assert.deepEqual(d3, recExpectedFolded, "RecursiveRootZk folded_io_digest mismatch");

// 4. ContinuationRootZk proof
const t3 = performance.now();
const d4 = verifier.verifyContinuationRootZk(
  contLeafRomD,
  contLeafRamD,
  cromHdrBytes,
  ramBytes,
  appRomD,
  appRamD,
  contStmt,
  contProof,
);
const dtCont = performance.now() - t3;
assert.deepEqual(d4, contExpectedIo, "ContinuationRootZk pub_io_digest mismatch");

// 5. Adversarial tamper rejections across all 4 modes
const badInline = inlineProof.slice();
badInline[Math.floor(badInline.length / 2)] ^= 0x01;
assert.throws(
  () => verifier.verifyZk(romBytes, ramBytes, badInline),
  (err) => err instanceof MagnetarVerifyError && err.code !== 0,
);

const badHdr = cromHdrBytes.slice();
badHdr[badHdr.length - 1] ^= 0x01;
assert.throws(
  () => verifier.verifyZkCommittedRom(badHdr, ramBytes, cromProof),
  (err) => err instanceof MagnetarVerifyError && err.code !== 0,
);

const badRecStmt = recStmt.slice();
badRecStmt[badRecStmt.length - 1] ^= 0x01;
assert.throws(
  () =>
    verifier.verifyRecursiveRootZk(
      cromHdrBytes,
      ramBytes,
      appRomD,
      appRamD,
      badRecStmt,
      cromProof,
    ),
  (err) => err instanceof MagnetarVerifyError && err.code !== 0,
);

const wrongAppRom = appRomD.slice();
wrongAppRom[0] ^= 0x01;
assert.throws(
  () =>
    verifier.verifyRecursiveRootZk(
      cromHdrBytes,
      ramBytes,
      wrongAppRom,
      appRamD,
      recStmt,
      cromProof,
    ),
  (err) => err instanceof MagnetarVerifyError && err.code === STATUS_VERIFY_FAILED,
);

const badLeafRom = contLeafRomD.slice();
badLeafRom[0] ^= 0x01;
assert.throws(
  () =>
    verifier.verifyContinuationRootZk(
      badLeafRom,
      contLeafRamD,
      cromHdrBytes,
      ramBytes,
      appRomD,
      appRamD,
      contStmt,
      contProof,
    ),
  (err) => err instanceof MagnetarVerifyError && err.code === STATUS_VERIFY_FAILED,
);

assert.throws(
  () =>
    verifier.verifyContinuationRootZk(
      contLeafRomD,
      contLeafRamD,
      cromHdrBytes,
      ramBytes,
      wrongAppRom,
      appRamD,
      contStmt,
      contProof,
    ),
  (err) => err instanceof MagnetarVerifyError && err.code === STATUS_VERIFY_FAILED,
);

console.log(
  JSON.stringify(
    {
      wasm_bytes: wasmBytes.byteLength,
      inline_zk_verify_ms: Number(dtInline.toFixed(2)),
      committed_rom_zk_verify_ms: Number(dtCrom.toFixed(2)),
      recursive_root_zk_verify_ms: Number(dtRec.toFixed(2)),
      continuation_root_zk_verify_ms: Number(dtCont.toFixed(2)),
      status: "ALL_PASSED",
    },
    null,
    2,
  ),
);
