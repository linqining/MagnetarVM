//! `cargo-magnetar` — CLI for scaffolding, building, profiling, proving, and verifying
//! RISC-V (`RV64IM`) guest programs on MagnetarVM.
//!
//! Can be invoked either directly (`cargo-magnetar <subcommand> ...`) or as a Cargo
//! subcommand (`cargo magnetar <subcommand> ...`).

use magnetar_sdk::{
    ProofBundle, ProverClient, StdinBuilder, VerifyingKey, DEFAULT_MAX_CYCLES,
    DEFAULT_RAM_ADDR_BITS,
};
use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

const USAGE: &str = "\
cargo-magnetar — MagnetarVM zkVM CLI

USAGE:
    cargo magnetar <COMMAND> [OPTIONS]

COMMANDS:
    new <DIR> [--name <PKG>]
        Scaffold a ready-to-run host + guest starter project in <DIR>.

    build [--manifest-path <PATH>] [--offline] [--reproducible] [--docker] [--locked]
        Build a guest crate for RV64IMAC (uses -Z build-std=core,alloc).
        --reproducible  Strip absolute paths/timestamps, set SOURCE_DATE_EPOCH=0,
                        disable build-id, and print the SHA-256 of the output ELF.
        --docker        Run the reproducible build inside Dockerfile.reproducible.

    prove --elf <PATH> [OPTIONS]
        Execute and prove an RV64IM ELF binary.
        Options:
          --stdin-hex <HEX>       Private input bytes (hex-encoded, length-prefixed)
          --stdin-file <PATH>     Private input bytes from file (length-prefixed)
          --zk                    Enable 120-bit Zero-Knowledge proving
          --segment-log <N>       Enable multi-segment continuations with 2^N cycle windows
          --ram-bits <N>          Sparse RAM address bits (multiple of 4 in 4..=28, default 20)
          --max-cycles <N>        Max virtual cycles for single-shot proving (default 4194304)
          --out <PATH>            Output path for ProofBundle (default: proof.bin)
          --vk-out <PATH>         Optional output path for VerifyingKey (e.g. vk.bin)

    verify --proof <PATH> --vk <PATH>
        Verify a serialized ProofBundle against a serialized VerifyingKey.

    profile --elf <PATH> [--ram-bits <N>] [--max-cycles <N>]
        Profile virtual cycles by opcode category and ELF .symtab function symbols.

    help
        Show this help message.
";

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    if let Err(err) = run(&raw_args) {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn run(raw_args: &[String]) -> Result<(), String> {
    let mut args = raw_args.iter().skip(1).map(String::as_str).collect::<Vec<_>>();
    // When invoked as `cargo magnetar ...`, Cargo passes `"magnetar"` as argv[1].
    if args.first().copied() == Some("magnetar") {
        args.remove(0);
    }

    let Some(&cmd) = args.first() else {
        print!("{USAGE}");
        return Ok(());
    };

    match cmd {
        "help" | "-h" | "--help" => {
            print!("{USAGE}");
            Ok(())
        }
        "new" => cmd_new(&args[1..]),
        "build" => cmd_build(&args[1..]),
        "prove" => cmd_prove(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "profile" => cmd_profile(&args[1..]),
        other => Err(format!(
            "unknown subcommand `{other}`\n\nRun `cargo magnetar help` for usage."
        )),
    }
}

fn cmd_new(args: &[&str]) -> Result<(), String> {
    if args.is_empty() || matches!(args[0], "-h" | "--help") {
        return Err("usage: cargo magnetar new <DIR> [--name <PKG>]".into());
    }
    let dir = PathBuf::from(args[0]);
    let mut pkg_name: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i] {
            "--name" => {
                i += 1;
                let val = args.get(i).ok_or("--name requires a value")?;
                pkg_name = Some((*val).to_string());
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let name = pkg_name.unwrap_or_else(|| {
        dir.file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("magnetar-app")
            .to_string()
    });

    scaffold_project(&dir, &name)?;
    println!("Created MagnetarVM project `{name}` at {}", dir.display());
    println!("Next steps:");
    println!("  cd {}", dir.display());
    println!("  rustup component add rust-src");
    println!("  cargo magnetar build --manifest-path guest/Cargo.toml");
    println!("  cargo run --release --manifest-path host/Cargo.toml");
    Ok(())
}

pub fn scaffold_project(root: &Path, name: &str) -> Result<(), String> {
    let guest_dir = root.join("guest");
    let guest_src = guest_dir.join("src");
    let guest_cargo_cfg = guest_dir.join(".cargo");
    let host_dir = root.join("host");
    let host_src = host_dir.join("src");

    for d in [&guest_src, &guest_cargo_cfg, &host_src] {
        fs::create_dir_all(d).map_err(|e| format!("failed to create {}: {e}", d.display()))?;
    }

    let guest_pkg = format!("{name}-guest");
    let host_pkg = format!("{name}-host");

    write_file(
        &guest_dir.join("Cargo.toml"),
        &format!(
            r#"[package]
name = "{guest_pkg}"
version = "0.1.0"
edition = "2021"

[dependencies]
# Update path or version to point to your magnetar-guest crate
magnetar-guest = {{ path = "../../crates/magnetar-guest" }}

[profile.release]
opt-level = 3
lto = true
codegen-units = 1
panic = "abort"
"#
        ),
    )?;

    write_file(
        &guest_dir.join("riscv64im-unknown-none-elf.json"),
        r#"{
  "arch": "riscv64",
  "atomic-cas": false,
  "code-model": "medium",
  "cpu": "generic-rv64",
  "crt-objects-fallback": "false",
  "data-layout": "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
  "eh-frame-header": false,
  "emit-debug-gdb-scripts": false,
  "features": "+m",
  "linker": "rust-lld",
  "linker-flavor": "gnu-lld",
  "llvm-abiname": "lp64",
  "llvm-target": "riscv64",
  "max-atomic-width": 0,
  "panic-strategy": "abort",
  "relocation-model": "static",
  "target-pointer-width": 64
}
"#,
    )?;

    write_file(
        &guest_cargo_cfg.join("config.toml"),
        r#"[build]
target = "riscv64im-unknown-none-elf.json"

[target.'cfg(target_arch = "riscv64")']
rustflags = [
    "-C", "code-model=medium",
    "-C", "relocation-model=static",
    "-C", "link-arg=-Tmemory.x",
]
"#,
    )?;

    write_file(
        &guest_dir.join("memory.x"),
        r#"OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
    ROM (rx)  : ORIGIN = 0x00020000, LENGTH = 4M
    RAM (rw)  : ORIGIN = 0x10000000, LENGTH = 8M
}

PHDRS
{
    text PT_LOAD FLAGS(5); /* PF_R | PF_X */
    data PT_LOAD FLAGS(6); /* PF_R | PF_W */
}

SECTIONS
{
    .text : ALIGN(4)
    {
        *(.text._start .text._start.*)
        *(.text .text.*)
        . = ALIGN(4);
    } > ROM :text

    .rodata : ALIGN(16)
    {
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
        . = ALIGN(16);
    } > RAM :data

    .data : ALIGN(16)
    {
        PROVIDE(__global_pointer$ = . + 0x800);
        *(.sdata .sdata.*)
        *(.data .data.*)
        . = ALIGN(16);
    } > RAM :data

    .tdata : ALIGN(16)
    {
        PROVIDE(__tls_base = .);
        *(.tdata .tdata.*)
        . = ALIGN(16);
    } > RAM :data

    .tbss (NOLOAD) : ALIGN(16)
    {
        *(.tbss .tbss.*)
        . = ALIGN(16);
    } > RAM :data

    .bss (NOLOAD) : ALIGN(16)
    {
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(16);
        PROVIDE(_heap_start = .);
    } > RAM :data

    PROVIDE(_heap_end = ORIGIN(RAM) + LENGTH(RAM) - 256K);
    PROVIDE(_stack_top = ORIGIN(RAM) + LENGTH(RAM) - 16);

    /DISCARD/ :
    {
        *(.eh_frame*)
        *(.riscv.attributes)
        *(.comment)
    }
}
"#,
    )?;

    write_file(
        &guest_src.join("main.rs"),
        r#"#![no_std]
#![no_main]

extern crate alloc;

use magnetar_guest::{entrypoint, io, precompile};

entrypoint!(main);

fn main() {
    // Read private input bytes from the host hint tape.
    let preimage = io::read_bytes();

    // Compute SHA-256 using MagnetarVM's accelerated SHA-256 precompile.
    let digest = precompile::sha256(&preimage);

    // Commit the 32-byte digest as the public output (x36..x39).
    io::commit_digest(&digest);
}
"#,
    )?;

    write_file(
        &host_dir.join("Cargo.toml"),
        &format!(
            r#"[package]
name = "{host_pkg}"
version = "0.1.0"
edition = "2021"

[dependencies]
# Update path or version to point to your magnetar-sdk crate
magnetar-sdk = {{ path = "../../crates/magnetar-sdk" }}
"#
        ),
    )?;

    write_file(
        &host_src.join("main.rs"),
        &format!(
            r#"use magnetar_sdk::{{ProverClient, StdinBuilder}};
use std::path::Path;

fn main() {{
    let elf_path = Path::new("../guest/target/riscv64im-unknown-none-elf/release/{guest_pkg}");
    let elf_bytes = std::fs::read(elf_path).unwrap_or_else(|e| {{
        panic!(
            "failed to read guest ELF at {{}}: {{e}}\nBuild it first with: cargo magnetar build --manifest-path guest/Cargo.toml",
            elf_path.display()
        );
    }});

    let client = ProverClient::new();
    let (pk, vk) = client.setup_elf(&elf_bytes).expect("setup_elf");

    let secret = b"magnetar-zkvm-hello-world";
    let mut stdin = StdinBuilder::new();
    stdin.write_bytes(secret);

    // 1. Fast dry-run execution
    let exec = client.execute(&pk, &stdin).expect("execute");
    println!(
        "Executed {{}} virtual cycles (padded 2^{{}})",
        exec.executed_cycles, exec.log_cycles
    );
    assert!(exec.public_outputs.matches_sha256_of(secret));

    // 2. Generate 120-bit Zero-Knowledge proof & verify
    let bundle = client.prove(&pk, &stdin).zk().run().expect("prove");
    client.verify(&vk, &bundle).expect("verify");
    println!("120-bit ZK proof verified! digest={{:02x?}}", bundle.public_outputs.as_bytes());
}}
"#
        ),
    )?;

    write_file(
        &root.join("README.md"),
        &format!(
            r#"# {name}

A MagnetarVM starter project with a `no_std` RISC-V guest (`guest/`) and a host prover/verifier (`host/`).

## Build & Run

```bash
# 1. Install rust-src once (for pure uncompressed RV64IM core/alloc)
rustup component add rust-src

# 2. Build the guest ELF
cargo magnetar build --manifest-path guest/Cargo.toml

# 3. Run the host (executes, proves in 120-bit ZK, and verifies)
RUSTFLAGS="-C target-cpu=native" cargo run --release --manifest-path host/Cargo.toml
```
"#
        ),
    )?;

    Ok(())
}

/// Deterministic build flags and environment variables for `cargo magnetar build`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReproBuildSpec {
    pub env_vars: Vec<(String, String)>,
    pub rustflags: Vec<String>,
    pub cargo_args: Vec<String>,
}

/// Construct deterministic Cargo arguments and environment variables for guest ELF builds.
pub fn build_command_spec(
    guest_dir: &Path,
    sysroot: Option<&str>,
    cargo_home: Option<&str>,
    reproducible: bool,
    locked: bool,
    offline: bool,
) -> ReproBuildSpec {
    let mut env_vars = vec![("RUSTC_BOOTSTRAP".to_string(), "1".to_string())];
    let mut rustflags = Vec::new();
    let mut cargo_args = vec![
        "build".to_string(),
        "-Z".to_string(),
        "build-std=core,alloc".to_string(),
        "-Z".to_string(),
        "json-target-spec".to_string(),
        "--release".to_string(),
    ];

    if reproducible {
        env_vars.push(("SOURCE_DATE_EPOCH".into(), "0".into()));
        env_vars.push(("TZ".into(), "UTC".into()));
        env_vars.push(("LC_ALL".into(), "C".into()));
        env_vars.push(("CARGO_INCREMENTAL".into(), "0".into()));

        let canonical_guest = guest_dir
            .canonicalize()
            .unwrap_or_else(|_| guest_dir.to_path_buf());
        rustflags.push(format!(
            "--remap-path-prefix={}=/magnetar-src",
            canonical_guest.display()
        ));
        if let Some(sr) = sysroot {
            rustflags.push(format!("--remap-path-prefix={sr}=/rustc-sysroot"));
        }
        if let Some(ch) = cargo_home {
            rustflags.push(format!("--remap-path-prefix={ch}=/cargo-home"));
        }
        rustflags.push("-C".into());
        rustflags.push("symbol-mangling-version=v0".into());
        rustflags.push("-C".into());
        rustflags.push("link-arg=--build-id=none".into());
    }

    if locked || (reproducible && guest_dir.join("Cargo.lock").exists()) {
        cargo_args.push("--locked".into());
    }

    if offline {
        if let Some(sr) = sysroot {
            let vendor_dir = PathBuf::from(sr).join("lib/rustlib/src/rust/library/vendor");
            if vendor_dir.exists() {
                cargo_args.push("--config".into());
                cargo_args.push("source.crates-io.replace-with=\"vendored-sources\"".into());
                cargo_args.push("--config".into());
                cargo_args.push(format!(
                    "source.vendored-sources.directory=\"{}\"",
                    vendor_dir.display()
                ));
            }
        }
        cargo_args.push("--offline".into());
    }

    ReproBuildSpec {
        env_vars,
        rustflags,
        cargo_args,
    }
}

fn sha256_file(path: &Path) -> Result<[u8; 32], String> {
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    Ok(Sha256::digest(&bytes).into())
}

fn find_built_elfs(guest_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let target_dir = guest_dir.join("target");
    let Ok(entries) = fs::read_dir(&target_dir) else {
        return out;
    };
    for ent in entries.flatten() {
        let rel_dir = ent.path().join("release");
        let Ok(bins) = fs::read_dir(&rel_dir) else {
            continue;
        };
        for bin in bins.flatten() {
            let p = bin.path();
            if !p.is_file() {
                continue;
            }
            if let Ok(head) = fs::read(&p) {
                if head.len() >= 4 && &head[0..4] == b"\x7fELF" {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

fn cmd_build(args: &[&str]) -> Result<(), String> {
    let mut manifest_path: Option<PathBuf> = None;
    let mut offline = false;
    let mut reproducible = false;
    let mut docker = false;
    let mut locked = false;
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--manifest-path" => {
                i += 1;
                manifest_path = Some(PathBuf::from(
                    args.get(i).ok_or("--manifest-path requires a path")?,
                ));
            }
            "--offline" => offline = true,
            "--reproducible" => reproducible = true,
            "--docker" => {
                docker = true;
                reproducible = true;
            }
            "--locked" => locked = true,
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let guest_dir = match manifest_path {
        Some(ref mp) => mp
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
        None => PathBuf::from("."),
    };

    if docker {
        let cwd = env::current_dir().map_err(|e| format!("failed to read cwd: {e}"))?;
        let rel_manifest = manifest_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Cargo.toml".to_string());
        let mut dcmd = Command::new("docker");
        dcmd.args([
            "run",
            "--rm",
            "-v",
            &format!("{}:/workspace", cwd.display()),
            "-w",
            "/workspace",
            "magnetar-reproducible-builder",
            "cargo",
            "magnetar",
            "build",
            "--manifest-path",
            &rel_manifest,
            "--reproducible",
        ]);
        if locked {
            dcmd.arg("--locked");
        }
        if offline {
            dcmd.arg("--offline");
        }
        let status = dcmd
            .status()
            .map_err(|e| format!("failed to invoke docker (build image first with `docker build -f Dockerfile.reproducible -t magnetar-reproducible-builder .`): {e}"))?;
        if !status.success() {
            return Err(format!("reproducible Docker guest build failed (exit {status})"));
        }
        return Ok(());
    }

    let sysroot = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
            } else {
                None
            }
        });
    let cargo_home = env::var("CARGO_HOME").ok().or_else(|| {
        env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".cargo").display().to_string())
    });

    let spec = build_command_spec(
        &guest_dir,
        sysroot.as_deref(),
        cargo_home.as_deref(),
        reproducible,
        locked,
        offline,
    );

    let mut cmd = Command::new("cargo");
    cmd.current_dir(&guest_dir)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS");
    for (k, v) in &spec.env_vars {
        cmd.env(k, v);
    }
    if !spec.rustflags.is_empty() {
        cmd.env("CARGO_ENCODED_RUSTFLAGS", spec.rustflags.join("\x1f"));
    }
    for a in &spec.cargo_args {
        cmd.arg(a);
    }

    let status = cmd
        .status()
        .map_err(|e| format!("failed to invoke cargo: {e}"))?;
    if !status.success() {
        return Err(format!(
            "guest build failed (exit {status}). Ensure `rust-src` is installed via `rustup component add rust-src`."
        ));
    }

    if reproducible {
        for elf in find_built_elfs(&guest_dir) {
            let digest = sha256_file(&elf)?;
            println!(
                "Reproducible ELF: {}  sha256={}",
                elf.display(),
                encode_hex(&digest)
            );
        }
    }
    Ok(())
}

fn cmd_prove(args: &[&str]) -> Result<(), String> {
    let mut elf_path: Option<PathBuf> = None;
    let mut stdin_hex: Option<String> = None;
    let mut stdin_file: Option<PathBuf> = None;
    let mut zk = false;
    let mut segment_log: Option<usize> = None;
    let mut ram_bits = DEFAULT_RAM_ADDR_BITS;
    let mut max_cycles = DEFAULT_MAX_CYCLES;
    let mut out_path = PathBuf::from("proof.bin");
    let mut vk_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--elf" => {
                i += 1;
                elf_path = Some(PathBuf::from(args.get(i).ok_or("--elf requires a path")?));
            }
            "--stdin-hex" => {
                i += 1;
                stdin_hex = Some((*args.get(i).ok_or("--stdin-hex requires hex")?).to_string());
            }
            "--stdin-file" => {
                i += 1;
                stdin_file = Some(PathBuf::from(
                    args.get(i).ok_or("--stdin-file requires a path")?,
                ));
            }
            "--zk" => zk = true,
            "--segment-log" => {
                i += 1;
                let v = args.get(i).ok_or("--segment-log requires a number")?;
                segment_log = Some(v.parse().map_err(|_| format!("invalid --segment-log `{v}`"))?);
            }
            "--ram-bits" => {
                i += 1;
                let v = args.get(i).ok_or("--ram-bits requires a number")?;
                ram_bits = v.parse().map_err(|_| format!("invalid --ram-bits `{v}`"))?;
            }
            "--max-cycles" => {
                i += 1;
                let v = args.get(i).ok_or("--max-cycles requires a number")?;
                max_cycles = v.parse().map_err(|_| format!("invalid --max-cycles `{v}`"))?;
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(args.get(i).ok_or("--out requires a path")?);
            }
            "--vk-out" => {
                i += 1;
                vk_out = Some(PathBuf::from(
                    args.get(i).ok_or("--vk-out requires a path")?,
                ));
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let elf_path = elf_path.ok_or("--elf <PATH> is required")?;
    let elf_bytes =
        fs::read(&elf_path).map_err(|e| format!("failed to read {}: {e}", elf_path.display()))?;

    let mut stdin = StdinBuilder::new();
    if let Some(hex) = stdin_hex {
        let bytes = decode_hex(&hex)?;
        stdin.write_bytes(&bytes);
    } else if let Some(path) = stdin_file {
        let bytes =
            fs::read(&path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        stdin.write_bytes(&bytes);
    }

    let client = ProverClient::new();
    let t0 = Instant::now();
    let (pk, vk) = client
        .setup_elf_with_ram_bits(&elf_bytes, ram_bits)
        .map_err(|e| e.to_string())?;

    let mut builder = client.prove(&pk, &stdin).max_cycles(max_cycles);
    if zk {
        builder = builder.zk();
    }
    if let Some(seg_log) = segment_log {
        builder = builder.segment_log_cycles(seg_log);
    }

    let bundle = builder.run().map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed();

    let proof_bytes = bundle.to_bytes().map_err(|e| e.to_string())?;
    fs::write(&out_path, &proof_bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    if let Some(vk_path) = vk_out {
        let vk_bytes = vk.to_bytes().map_err(|e| e.to_string())?;
        fs::write(&vk_path, &vk_bytes)
            .map_err(|e| format!("failed to write {}: {e}", vk_path.display()))?;
    }

    println!(
        "Proved {} cycles ({} segment(s), zk={}) in {:.2?} -> {} ({} bytes)",
        bundle.executed_cycles,
        bundle.num_segments(),
        bundle.is_zk(),
        elapsed,
        out_path.display(),
        proof_bytes.len()
    );
    println!("Public output digest: {}", encode_hex(bundle.public_outputs.as_bytes()));
    Ok(())
}

fn cmd_verify(args: &[&str]) -> Result<(), String> {
    let mut proof_path: Option<PathBuf> = None;
    let mut vk_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--proof" => {
                i += 1;
                proof_path = Some(PathBuf::from(args.get(i).ok_or("--proof requires a path")?));
            }
            "--vk" => {
                i += 1;
                vk_path = Some(PathBuf::from(args.get(i).ok_or("--vk requires a path")?));
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let proof_path = proof_path.ok_or("--proof <PATH> is required")?;
    let vk_path = vk_path.ok_or("--vk <PATH> is required")?;

    let proof_bytes = fs::read(&proof_path)
        .map_err(|e| format!("failed to read {}: {e}", proof_path.display()))?;
    let vk_bytes =
        fs::read(&vk_path).map_err(|e| format!("failed to read {}: {e}", vk_path.display()))?;

    let bundle = ProofBundle::from_bytes(&proof_bytes).map_err(|e| e.to_string())?;
    let vk = VerifyingKey::from_bytes(&vk_bytes).map_err(|e| e.to_string())?;

    let client = ProverClient::new();
    let t0 = Instant::now();
    client.verify(&vk, &bundle).map_err(|e| e.to_string())?;
    println!(
        "VERIFIED OK in {:.2?} (zk={}, segments={}, digest={})",
        t0.elapsed(),
        bundle.is_zk(),
        bundle.num_segments(),
        encode_hex(bundle.public_outputs.as_bytes())
    );
    Ok(())
}

fn cmd_profile(args: &[&str]) -> Result<(), String> {
    let mut elf_path: Option<PathBuf> = None;
    let mut ram_bits = DEFAULT_RAM_ADDR_BITS;
    let mut max_cycles = DEFAULT_MAX_CYCLES;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--elf" => {
                i += 1;
                elf_path = Some(PathBuf::from(args.get(i).ok_or("--elf requires a path")?));
            }
            "--ram-bits" => {
                i += 1;
                let v = args.get(i).ok_or("--ram-bits requires a number")?;
                ram_bits = v.parse().map_err(|_| format!("invalid --ram-bits `{v}`"))?;
            }
            "--max-cycles" => {
                i += 1;
                let v = args.get(i).ok_or("--max-cycles requires a number")?;
                max_cycles = v.parse().map_err(|_| format!("invalid --max-cycles `{v}`"))?;
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
        i += 1;
    }

    let elf_path = elf_path.ok_or("--elf <PATH> is required")?;
    let elf_bytes =
        fs::read(&elf_path).map_err(|e| format!("failed to read {}: {e}", elf_path.display()))?;

    let client = ProverClient::new();
    let (pk, _) = client
        .setup_elf_with_ram_bits(&elf_bytes, ram_bits)
        .map_err(|e| e.to_string())?;
    let report = client.profile(&pk, max_cycles).map_err(|e| e.to_string())?;
    print!("{}", report.render_table());
    Ok(())
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.strip_prefix("0x").unwrap_or(s);
    if s.len() % 2 != 0 {
        return Err("hex string must have even length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let bytes = s.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, String> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(format!("invalid hex digit `{}`", b as char)),
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_roundtrip() {
        let raw = decode_hex("0xdeadbeef01").unwrap();
        assert_eq!(raw, vec![0xde, 0xad, 0xbe, 0xef, 0x01]);
        assert_eq!(encode_hex(&raw), "deadbeef01");
        assert!(decode_hex("abc").is_err());
    }

    #[test]
    fn scaffold_creates_expected_files() {
        let tmp = env::temp_dir().join(format!("magnetar-cli-test-{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        scaffold_project(&tmp, "demo").expect("scaffold_project");
        assert!(tmp.join("guest/Cargo.toml").exists());
        assert!(tmp.join("guest/memory.x").exists());
        assert!(tmp.join("guest/riscv64im-unknown-none-elf.json").exists());
        assert!(tmp.join("guest/.cargo/config.toml").exists());
        assert!(tmp.join("guest/src/main.rs").exists());
        assert!(tmp.join("host/Cargo.toml").exists());
        assert!(tmp.join("host/src/main.rs").exists());
        assert!(tmp.join("README.md").exists());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_help_accepts_cargo_subcommand_prefix() {
        let args = vec![
            "cargo-magnetar".to_string(),
            "magnetar".to_string(),
            "help".to_string(),
        ];
        run(&args).expect("help");
    }

    #[test]
    fn reproducible_build_spec_sets_deterministic_env_and_remap_flags() {
        let spec = build_command_spec(
            Path::new("/tmp/my-guest"),
            Some("/opt/rust/sysroot"),
            Some("/home/user/.cargo"),
            true,
            true,
            true,
        );
        assert!(spec
            .env_vars
            .iter()
            .any(|(k, v)| k == "SOURCE_DATE_EPOCH" && v == "0"));
        assert!(spec
            .env_vars
            .iter()
            .any(|(k, v)| k == "CARGO_INCREMENTAL" && v == "0"));
        assert!(spec
            .rustflags
            .iter()
            .any(|f| f.starts_with("--remap-path-prefix=") && f.ends_with("=/magnetar-src")));
        assert!(spec
            .rustflags
            .iter()
            .any(|f| f == "--remap-path-prefix=/opt/rust/sysroot=/rustc-sysroot"));
        assert!(spec
            .rustflags
            .iter()
            .any(|f| f == "--remap-path-prefix=/home/user/.cargo=/cargo-home"));
        assert!(spec.rustflags.iter().any(|f| f == "link-arg=--build-id=none"));
        assert!(spec.cargo_args.iter().any(|a| a == "--locked"));
        assert!(spec.cargo_args.iter().any(|a| a == "--offline"));
    }
}
