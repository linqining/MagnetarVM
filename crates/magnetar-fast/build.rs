use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(windows)]
fn parse_numeric_version(name: &str) -> Vec<u64> {
    name.trim_start_matches(['v', 'V'])
        .split('.')
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

fn find_nvcc() -> PathBuf {
    if let Ok(explicit) = env::var("NVCC") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return p;
        }
    }
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let candidate =
            Path::new(&cuda_path)
                .join("bin")
                .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
        if candidate.exists() {
            return candidate;
        }
    }
    #[cfg(windows)]
    {
        let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("bin").join("nvcc.exe"))
                .filter(|p| p.exists())
                .collect();
            versions.sort_by_key(|p| {
                let ver = p
                    .parent()
                    .and_then(|b| b.parent())
                    .and_then(|v| v.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                parse_numeric_version(ver)
            });
            if let Some(latest) = versions.pop() {
                return latest;
            }
        }
    }
    #[cfg(not(windows))]
    {
        for p in ["/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
            let path = PathBuf::from(p);
            if path.exists() {
                return path;
            }
        }
    }
    PathBuf::from(if cfg!(windows) { "nvcc.exe" } else { "nvcc" })
}

#[cfg(windows)]
fn find_msvc_bin() -> Option<PathBuf> {
    for vs_root in [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Tools\MSVC",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Tools\MSVC",
    ] {
        let root = Path::new(vs_root);
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("bin").join("Hostx64").join("x64"))
                .filter(|p| p.join("cl.exe").exists())
                .collect();
            versions.sort_by_key(|p| {
                let ver = p
                    .parent()
                    .and_then(|b| b.parent())
                    .and_then(|h| h.parent())
                    .and_then(|v| v.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                parse_numeric_version(ver)
            });
            if let Some(latest) = versions.pop() {
                return Some(latest);
            }
        }
    }
    None
}

fn detect_gpu_sm_pair() -> Option<(String, String)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?.trim();
    let (maj_s, min_s) = first.split_once('.')?;
    let maj: u32 = maj_s.parse().ok()?;
    let min: u32 = min_s.parse().ok()?;
    if (maj, min) >= (7, 5) {
        Some((format!("compute_{maj}{min}"), format!("sm_{maj}{min}")))
    } else {
        None
    }
}

fn parse_arch_pair(raw: &str) -> (String, String) {
    let s = raw.trim();
    if let Some(digits) = s.strip_prefix("compute_") {
        (format!("compute_{digits}"), format!("sm_{digits}"))
    } else if let Some(digits) = s.strip_prefix("sm_") {
        (format!("compute_{digits}"), format!("sm_{digits}"))
    } else {
        ("compute_75".to_string(), "sm_75".to_string())
    }
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/magnetar_kernels.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=MAGNETAR_CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let nvcc = find_nvcc();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cu_path = PathBuf::from("cuda/magnetar_kernels.cu");
    let fatbin_path = out_dir.join("magnetar_kernels.fatbin");

    let (virt_arch, real_sm) = env::var("MAGNETAR_CUDA_ARCH")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| parse_arch_pair(&s))
        .or_else(detect_gpu_sm_pair)
        .unwrap_or_else(|| ("compute_75".to_string(), "sm_75".to_string()));

    // Emit a fatbin containing BOTH native SASS (`sm_XY`) for zero-latency module load
    // (~0 ms vs ~3.5 s PTX JIT!) AND virtual PTX (`compute_XY`) for forward compatibility.
    let mut cmd = Command::new(&nvcc);
    cmd.arg("-O3")
        .arg("--fatbin")
        .arg("-gencode")
        .arg(format!("arch={virt_arch},code={real_sm}"))
        .arg("-gencode")
        .arg(format!("arch={virt_arch},code={virt_arch}"))
        .arg(&cu_path)
        .arg("-o")
        .arg(&fatbin_path);

    // Allow MSVC 2022 Build Tools compatibility and auto-locate cl.exe if not in PATH.
    #[cfg(windows)]
    {
        cmd.arg("-allow-unsupported-compiler");
        cmd.arg("-Xcompiler").arg("/utf-8");
        if let Some(msvc_bin) = find_msvc_bin() {
            cmd.arg("-ccbin").arg(&msvc_bin);
            let old_path = env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![msvc_bin];
            paths.extend(env::split_paths(&old_path));
            if let Ok(joined) = env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
    }

    let output = cmd.output().unwrap_or_else(|e| {
        panic!(
            "failed to invoke nvcc at `{}`: {e}. Install CUDA Toolkit or disable `--features cuda`.",
            nvcc.display()
        )
    });

    if !output.status.success() {
        panic!(
            "nvcc failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
