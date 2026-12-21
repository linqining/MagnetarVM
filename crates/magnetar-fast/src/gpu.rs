//! Optional CUDA GPU backend for MagnetarVM (`--features cuda`).
//!
//! Dynamically loads `nvcuda.dll` (Windows) / `libcuda.so` (Linux) with zero
//! external Rust crate dependencies and seamlessly falls back to CPU if no GPU
//! is available or `MAGNETAR_NO_GPU=1` is set.
//!
//! Accelerates:
//! - `GF(2^128)` additive NTT + transpose/replicate (`BinaryRsCode`)
//! - Davies-Meyer SHA-256 streaming leaf hashing & internal Merkle tree build
//! - Degree-2 product sum-check reduction & LSB folding

use crate::field::Gf128;
#[cfg(feature = "cuda")]
use crate::merkle::{Hash, PrunedMerkleProof};
use crate::merkle::MerkleTree;
use crate::ntt::BinaryRsCode;
use crate::sumcheck::{RoundPoly, SumcheckProof};
use crate::transcript::Transcript;

#[cfg(feature = "cuda")]
mod cuda_impl {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::ptr;
    use std::sync::{Mutex, OnceLock};

    const PTX_SOURCE: &str = include_str!(concat!(env!("OUT_DIR"), "/magnetar_kernels.ptx"));

    type CUresult = i32;
    type CUdevice = i32;
    type CUcontext = *mut c_void;
    type CUmodule = *mut c_void;
    type CUfunction = *mut c_void;
    type CUdeviceptr = u64;
    type CUstream = *mut c_void;

    const CUDA_SUCCESS: CUresult = 0;

    #[cfg(windows)]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    unsafe fn open_cuda_lib() -> *mut c_void {
        #[cfg(windows)]
        {
            let name = CString::new("nvcuda.dll").unwrap();
            LoadLibraryA(name.as_ptr())
        }
        #[cfg(unix)]
        {
            let name = CString::new("libcuda.so.1").unwrap();
            let h = dlopen(name.as_ptr(), 2 /* RTLD_NOW */);
            if !h.is_null() {
                h
            } else {
                let fallback = CString::new("libcuda.so").unwrap();
                dlopen(fallback.as_ptr(), 2)
            }
        }
    }

    unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
        let c = CString::new(name).ok()?;
        #[cfg(windows)]
        let ptr = GetProcAddress(lib, c.as_ptr());
        #[cfg(unix)]
        let ptr = dlsym(lib, c.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&ptr))
        }
    }

    #[allow(non_snake_case)]
    struct CudaApi {
        cuInit: unsafe extern "system" fn(u32) -> CUresult,
        cuDeviceGetCount: unsafe extern "system" fn(*mut i32) -> CUresult,
        cuDeviceGet: unsafe extern "system" fn(*mut CUdevice, i32) -> CUresult,
        cuDeviceGetName: unsafe extern "system" fn(*mut c_char, i32, CUdevice) -> CUresult,
        cuDevicePrimaryCtxRetain: unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
        cuCtxSetCurrent: unsafe extern "system" fn(CUcontext) -> CUresult,
        cuModuleLoadData: unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult,
        cuModuleGetFunction:
            unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
        cuModuleGetGlobal_v2: unsafe extern "system" fn(
            *mut CUdeviceptr,
            *mut usize,
            CUmodule,
            *const c_char,
        ) -> CUresult,
        cuMemAlloc_v2: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
        cuMemFree_v2: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
        cuMemcpyHtoD_v2:
            unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
        cuMemcpyDtoH_v2:
            unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
        cuLaunchKernel: unsafe extern "system" fn(
            CUfunction,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            CUstream,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> CUresult,
        cuCtxSynchronize: unsafe extern "system" fn() -> CUresult,
    }

    unsafe impl Send for CudaApi {}
    unsafe impl Sync for CudaApi {}

    struct DeviceState {
        api: CudaApi,
        ctx: CUcontext,
        #[allow(dead_code)]
        module: CUmodule,
        c_basis_lo: CUdeviceptr,
        c_basis_hi: CUdeviceptr,
        fn_transpose_replicate: CUfunction,
        fn_transpose_replicate_group: CUfunction,
        fn_ntt_layer: CUfunction,
        fn_ntt_fused_low: CUfunction,
        fn_sha_init: CUfunction,
        fn_sha_update4: CUfunction,
        fn_sha_finalize: CUfunction,
        fn_sha_nodes: CUfunction,
        fn_sc_prod2: CUfunction,
        fn_sc_prod2_final: CUfunction,
        fn_eq_r1cs: CUfunction,
        fn_eq_r1cs_final: CUfunction,
        fn_fold_lsb: CUfunction,
        fn_fold_lsb_pair: CUfunction,
        fn_fold_lsb_triple: CUfunction,
        fn_gf128_mul_batch: CUfunction,
        fn_gather_rows: CUfunction,
        fn_gather_hashes: CUfunction,
        cached_basis_sig: Option<(usize, usize)>,
        // Persistent scratch buffers to eliminate per-call WDDM cuMemAlloc/cuMemFree overhead.
        ws_poly: (CUdeviceptr, usize),
        ws_group_cols: (CUdeviceptr, usize),
        ws_nodes: (CUdeviceptr, usize),
        ws_sc: (CUdeviceptr, usize),
    }

    impl DeviceState {
        unsafe fn ensure_ws(
            api: &CudaApi,
            slot: &mut (CUdeviceptr, usize),
            needed: usize,
        ) -> Option<CUdeviceptr> {
            let need = needed.max(16);
            if slot.1 >= need && slot.0 != 0 {
                return Some(slot.0);
            }
            if slot.0 != 0 {
                let _ = (api.cuMemFree_v2)(slot.0);
                *slot = (0, 0);
            }
            let mut ptr: CUdeviceptr = 0;
            if (api.cuMemAlloc_v2)(&mut ptr, need) != CUDA_SUCCESS {
                return None;
            }
            *slot = (ptr, need);
            Some(ptr)
        }
    }

    unsafe impl Send for DeviceState {}
    unsafe impl Sync for DeviceState {}

    pub struct CudaEngine {
        state: Mutex<DeviceState>,
        pub device_name: String,
    }

    static ENGINE: OnceLock<Option<CudaEngine>> = OnceLock::new();

    impl CudaEngine {
        pub fn get() -> Option<&'static Self> {
            if std::env::var_os("MAGNETAR_NO_GPU").is_some() {
                return None;
            }
            ENGINE.get_or_init(Self::try_init).as_ref()
        }

        fn try_init() -> Option<Self> {
            unsafe {
                let lib = open_cuda_lib();
                if lib.is_null() {
                    return None;
                }
                let api = CudaApi {
                    cuInit: load_sym(lib, "cuInit")?,
                    cuDeviceGetCount: load_sym(lib, "cuDeviceGetCount")?,
                    cuDeviceGet: load_sym(lib, "cuDeviceGet")?,
                    cuDeviceGetName: load_sym(lib, "cuDeviceGetName")?,
                    cuDevicePrimaryCtxRetain: load_sym(lib, "cuDevicePrimaryCtxRetain")?,
                    cuCtxSetCurrent: load_sym(lib, "cuCtxSetCurrent")?,
                    cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
                    cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
                    cuModuleGetGlobal_v2: load_sym(lib, "cuModuleGetGlobal_v2")?,
                    cuMemAlloc_v2: load_sym(lib, "cuMemAlloc_v2")?,
                    cuMemFree_v2: load_sym(lib, "cuMemFree_v2")?,
                    cuMemcpyHtoD_v2: load_sym(lib, "cuMemcpyHtoD_v2")?,
                    cuMemcpyDtoH_v2: load_sym(lib, "cuMemcpyDtoH_v2")?,
                    cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
                    cuCtxSynchronize: load_sym(lib, "cuCtxSynchronize")?,
                };

                if (api.cuInit)(0) != CUDA_SUCCESS {
                    return None;
                }
                let mut count = 0i32;
                if (api.cuDeviceGetCount)(&mut count) != CUDA_SUCCESS || count <= 0 {
                    return None;
                }
                let mut dev = 0i32;
                if (api.cuDeviceGet)(&mut dev, 0) != CUDA_SUCCESS {
                    return None;
                }
                let mut name_buf = [0u8; 256];
                let _ = (api.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, dev);
                let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(256);
                let device_name = String::from_utf8_lossy(&name_buf[..nul]).trim().to_string();

                let mut ctx: CUcontext = ptr::null_mut();
                if (api.cuDevicePrimaryCtxRetain)(&mut ctx, dev) != CUDA_SUCCESS {
                    return None;
                }
                if (api.cuCtxSetCurrent)(ctx) != CUDA_SUCCESS {
                    return None;
                }

                let ptx_c = CString::new(PTX_SOURCE).ok()?;
                let mut module: CUmodule = ptr::null_mut();
                let rc = (api.cuModuleLoadData)(&mut module, ptx_c.as_ptr() as *const c_void);
                if rc != CUDA_SUCCESS {
                    eprintln!("magnetar-fast cuda: cuModuleLoadData failed with code {rc}");
                    return None;
                }

                let get_fn = |name: &str| -> Option<CUfunction> {
                    let c = CString::new(name).ok()?;
                    let mut f: CUfunction = ptr::null_mut();
                    if (api.cuModuleGetFunction)(&mut f, module, c.as_ptr()) == CUDA_SUCCESS {
                        Some(f)
                    } else {
                        eprintln!("magnetar-fast cuda: missing kernel `{name}`");
                        None
                    }
                };
                let get_global = |name: &str| -> Option<CUdeviceptr> {
                    let c = CString::new(name).ok()?;
                    let mut p: CUdeviceptr = 0;
                    let mut sz: usize = 0;
                    if (api.cuModuleGetGlobal_v2)(&mut p, &mut sz, module, c.as_ptr())
                        == CUDA_SUCCESS
                    {
                        Some(p)
                    } else {
                        eprintln!("magnetar-fast cuda: missing global `{name}`");
                        None
                    }
                };

                let state = DeviceState {
                    c_basis_lo: get_global("c_basis_lo")?,
                    c_basis_hi: get_global("c_basis_hi")?,
                    fn_transpose_replicate: get_fn("transpose_replicate_kernel")?,
                    fn_transpose_replicate_group: get_fn("transpose_replicate_group_kernel")?,
                    fn_ntt_layer: get_fn("ntt_layer_kernel")?,
                    fn_ntt_fused_low: get_fn("ntt_fused_low_kernel")?,
                    fn_sha_init: get_fn("sha256_leaves_init_kernel")?,
                    fn_sha_update4: get_fn("sha256_leaves_update4_kernel")?,
                    fn_sha_finalize: get_fn("sha256_leaves_finalize_kernel")?,
                    fn_sha_nodes: get_fn("sha256_nodes_level_kernel")?,
                    fn_sc_prod2: get_fn("sumcheck_product2_reduce_kernel")?,
                    fn_sc_prod2_final: get_fn("sumcheck_product2_final_kernel")?,
                    fn_eq_r1cs: get_fn("eq_r1cs_gruen_reduce_kernel")?,
                    fn_eq_r1cs_final: get_fn("eq_r1cs_gruen_final_kernel")?,
                    fn_fold_lsb: get_fn("fold_lsb_kernel")?,
                    fn_fold_lsb_pair: get_fn("fold_lsb_pair_kernel")?,
                    fn_fold_lsb_triple: get_fn("fold_lsb_triple_kernel")?,
                    fn_gf128_mul_batch: get_fn("gf128_mul_batch_kernel")?,
                    fn_gather_rows: get_fn("gather_rows_kernel")?,
                    fn_gather_hashes: get_fn("gather_hashes_kernel")?,
                    cached_basis_sig: None,
                    ws_poly: (0, 0),
                    ws_group_cols: (0, 0),
                    ws_nodes: (0, 0),
                    ws_sc: (0, 0),
                    api,
                    ctx,
                    module,
                };

                Some(Self {
                    state: Mutex::new(state),
                    device_name,
                })
            }
        }
    }

    struct DevBuf<'a> {
        api: &'a CudaApi,
        ptr: CUdeviceptr,
    }

    impl<'a> DevBuf<'a> {
        unsafe fn alloc(api: &'a CudaApi, bytes: usize) -> Option<Self> {
            let mut ptr: CUdeviceptr = 0;
            if (api.cuMemAlloc_v2)(&mut ptr, bytes.max(16)) != CUDA_SUCCESS {
                return None;
            }
            Some(Self { api, ptr })
        }

        unsafe fn upload<T>(&self, data: &[T]) -> bool {
            let bytes = std::mem::size_of_val(data);
            if bytes == 0 {
                return true;
            }
            (self.api.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr() as *const c_void, bytes)
                == CUDA_SUCCESS
        }

        unsafe fn download<T>(&self, out: &mut [T]) -> bool {
            let bytes = std::mem::size_of_val(out);
            if bytes == 0 {
                return true;
            }
            (self.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, bytes)
                == CUDA_SUCCESS
        }
    }

    impl<'a> Drop for DevBuf<'a> {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = (self.api.cuMemFree_v2)(self.ptr);
                }
            }
        }
    }

    unsafe fn ensure_ctx(st: &DeviceState) -> bool {
        (st.api.cuCtxSetCurrent)(st.ctx) == CUDA_SUCCESS
    }

    unsafe fn upload_rs_basis(st: &mut DeviceState, rs: &BinaryRsCode) -> bool {
        let sig = (rs.log_msg, rs.log_block);
        if st.cached_basis_sig == Some(sig) {
            return true;
        }
        let (lo, hi) = rs.basis_eval_split_u64();
        let bytes = lo.len() * std::mem::size_of::<u64>();
        if (st.api.cuMemcpyHtoD_v2)(st.c_basis_lo, lo.as_ptr() as *const c_void, bytes)
            != CUDA_SUCCESS
        {
            return false;
        }
        if (st.api.cuMemcpyHtoD_v2)(st.c_basis_hi, hi.as_ptr() as *const c_void, bytes)
            != CUDA_SUCCESS
        {
            return false;
        }
        st.cached_basis_sig = Some(sig);
        true
    }

    unsafe fn launch_ntt_inplace(
        st: &DeviceState,
        d_cols: CUdeviceptr,
        log_msg: usize,
        n_cols: u32,
        num_cosets: u32,
    ) -> bool {
        if log_msg == 0 {
            return true;
        }
        let m = 1u64 << log_msg;
        let half_m = m >> 1;
        let total_bfly = (n_cols as u64) * (num_cosets as u64) * half_m;

        // Fuse bottom layers (up to 9 layers = 512 elements = 8 KiB shared mem)
        let fused_top_k: i32 = (log_msg.min(9) - 1) as i32;
        let block_dim = 256u32;

        // Run outer layers k = log_msg-1 down to fused_top_k + 1
        for k in ((fused_top_k + 1) as usize..log_msg).rev() {
            let grid = ((total_bfly + block_dim as u64 - 1) / block_dim as u64) as u32;
            let mut k_arg = k as i32;
            let mut lm_arg = log_msg as i32;
            let mut nc_arg = n_cols;
            let mut cs_arg = num_cosets;
            let mut ptr_arg = d_cols;
            let mut params: [*mut c_void; 5] = [
                &mut ptr_arg as *mut _ as *mut c_void,
                &mut k_arg as *mut _ as *mut c_void,
                &mut lm_arg as *mut _ as *mut c_void,
                &mut nc_arg as *mut _ as *mut c_void,
                &mut cs_arg as *mut _ as *mut c_void,
            ];
            if (st.api.cuLaunchKernel)(
                st.fn_ntt_layer,
                grid,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return false;
            }
        }

        // Launch fused shared-memory kernel for layers fused_top_k ..= 0
        let sub_size = 1u32 << (fused_top_k + 1);
        let half_sub = sub_size >> 1;
        let subs_per_coset = (m as u32) >> (fused_top_k + 1);
        let total_subs = n_cols * num_cosets * subs_per_coset;
        let smem_bytes = sub_size * 16;
        let mut tk_arg = fused_top_k;
        let mut lm_arg = log_msg as i32;
        let mut nc_arg = n_cols;
        let mut cs_arg = num_cosets;
        let mut ptr_arg = d_cols;
        let mut params: [*mut c_void; 5] = [
            &mut ptr_arg as *mut _ as *mut c_void,
            &mut tk_arg as *mut _ as *mut c_void,
            &mut lm_arg as *mut _ as *mut c_void,
            &mut nc_arg as *mut _ as *mut c_void,
            &mut cs_arg as *mut _ as *mut c_void,
        ];
        (st.api.cuLaunchKernel)(
            st.fn_ntt_fused_low,
            total_subs,
            1,
            1,
            half_sub,
            1,
            1,
            smem_bytes,
            ptr::null_mut(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ) == CUDA_SUCCESS
    }

    unsafe fn launch_merkle_internal_nodes(
        st: &DeviceState,
        d_nodes: CUdeviceptr,
        num_leaves: u32,
    ) -> bool {
        let mut level_size = num_leaves >> 1;
        let block_dim = 256u32;
        while level_size >= 1 {
            let parents_ptr = d_nodes + (level_size as u64) * 32;
            let children_ptr = d_nodes + (level_size as u64) * 64;
            let grid = (level_size + block_dim - 1) / block_dim;
            let mut p_arg = parents_ptr;
            let mut c_arg = children_ptr;
            let mut l_arg = level_size;
            let mut params: [*mut c_void; 3] = [
                &mut p_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut l_arg as *mut _ as *mut c_void,
            ];
            if (st.api.cuLaunchKernel)(
                st.fn_sha_nodes,
                grid,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return false;
            }
            level_size >>= 1;
        }
        true
    }

    pub fn device_name() -> Option<String> {
        CudaEngine::get().map(|e| e.device_name.clone())
    }

    /// Resident GPU commitment holding the encoded codeword (`d_cols`) and full
    /// binary Merkle tree (`d_nodes`) in VRAM across `commit` -> `open`.
    /// Eliminates the massive D2H PCIe transfer (e.g. 768 MiB -> 32 bytes at `2^22`!).
    pub struct GpuCommit {
        d_cols: CUdeviceptr,
        d_nodes: CUdeviceptr,
        num_leaves: usize,
        log_leaves: usize,
        num_cols: usize,
        root: Hash,
    }

    impl Drop for GpuCommit {
        fn drop(&mut self) {
            // Bypass `MAGNETAR_NO_GPU` env check so VRAM is always freed even if the env var
            // was toggled after commit.
            if let Some(engine) = ENGINE.get().and_then(|o| o.as_ref()) {
                if let Ok(st) = engine.state.lock() {
                    unsafe {
                        let _ = (st.api.cuCtxSetCurrent)(st.ctx);
                        if self.d_cols != 0 {
                            let _ = (st.api.cuMemFree_v2)(self.d_cols);
                        }
                        if self.d_nodes != 0 {
                            let _ = (st.api.cuMemFree_v2)(self.d_nodes);
                        }
                    }
                }
            }
        }
    }

    impl GpuCommit {
        #[inline]
        pub fn root(&self) -> Hash {
            self.root
        }

        pub fn extract_rows(&self, queries: &[usize]) -> Vec<Vec<Gf128>> {
            if queries.is_empty() {
                return Vec::new();
            }
            for &q in queries {
                assert!(
                    q < self.num_leaves,
                    "GpuCommit::extract_rows query {q} out of bounds (num_leaves = {})",
                    self.num_leaves
                );
            }
            let nq = queries.len();
            let total = nq * self.num_cols;
            let mut flat = vec![Gf128::ZERO; total];
            let q_u32: Vec<u32> = queries.iter().map(|&q| q as u32).collect();

            let engine = ENGINE
                .get()
                .and_then(|o| o.as_ref())
                .expect("GpuCommit::extract_rows: CUDA engine unavailable");
            let st = engine
                .state
                .lock()
                .expect("GpuCommit::extract_rows: CUDA state mutex poisoned");
            unsafe {
                assert!(
                    ensure_ctx(&st),
                    "GpuCommit::extract_rows: cuCtxSetCurrent failed"
                );
                let d_q = DevBuf::alloc(&st.api, nq * 4)
                    .expect("GpuCommit::extract_rows: failed to allocate query buffer");
                let d_out = DevBuf::alloc(&st.api, total * 16)
                    .expect("GpuCommit::extract_rows: failed to allocate output buffer");
                assert!(
                    d_q.upload(&q_u32),
                    "GpuCommit::extract_rows: failed to upload query indices"
                );
                let block_dim = 256u32;
                let grid = ((total as u32) + block_dim - 1) / block_dim;
                let mut pc = self.d_cols;
                let mut pq = d_q.ptr;
                let mut po = d_out.ptr;
                let mut nq_a = nq as u32;
                let mut nc_a = self.num_cols as u32;
                let mut nl_a = self.num_leaves as u32;
                let mut params: [*mut c_void; 6] = [
                    &mut pc as *mut _ as *mut c_void,
                    &mut pq as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut nq_a as *mut _ as *mut c_void,
                    &mut nc_a as *mut _ as *mut c_void,
                    &mut nl_a as *mut _ as *mut c_void,
                ];
                let launch = (st.api.cuLaunchKernel)(
                    st.fn_gather_rows,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                );
                assert!(
                    launch == CUDA_SUCCESS,
                    "GpuCommit::extract_rows: cuLaunchKernel failed ({launch})"
                );
                let sync = (st.api.cuCtxSynchronize)();
                assert!(
                    sync == CUDA_SUCCESS,
                    "GpuCommit::extract_rows: cuCtxSynchronize failed ({sync})"
                );
                assert!(
                    d_out.download(&mut flat),
                    "GpuCommit::extract_rows: D2H download failed"
                );
            }
            flat.chunks_exact(self.num_cols)
                .map(|c| c.to_vec())
                .collect()
        }

        pub fn prove_merkle(&self, queries: &[usize]) -> PrunedMerkleProof {
            if queries.is_empty() || self.num_leaves == 1 {
                return PrunedMerkleProof {
                    siblings: Vec::new(),
                };
            }
            assert!(
                queries.windows(2).all(|w| w[0] < w[1]),
                "GpuCommit::prove_merkle: queries must be strictly sorted"
            );
            assert!(
                *queries.last().unwrap() < self.num_leaves,
                "GpuCommit::prove_merkle: query {} out of bounds (num_leaves = {})",
                *queries.last().unwrap(),
                self.num_leaves
            );

            let mut sibling_indices: Vec<u32> = Vec::new();
            let mut current: Vec<usize> = queries.iter().map(|&q| q + self.num_leaves).collect();
            let mut next = Vec::with_capacity(current.len());

            for _level in 0..self.log_leaves {
                next.clear();
                let mut i = 0;
                while i < current.len() {
                    let idx = current[i];
                    let sibling = idx ^ 1;
                    if i + 1 < current.len() && current[i + 1] == sibling {
                        i += 2;
                    } else {
                        sibling_indices.push(sibling as u32);
                        i += 1;
                    }
                    next.push(idx >> 1);
                }
                std::mem::swap(&mut current, &mut next);
            }

            let count = sibling_indices.len();
            let mut siblings = vec![[0u8; 32]; count];
            if count == 0 {
                return PrunedMerkleProof { siblings };
            }
            let engine = ENGINE
                .get()
                .and_then(|o| o.as_ref())
                .expect("GpuCommit::prove_merkle: CUDA engine unavailable");
            let st = engine
                .state
                .lock()
                .expect("GpuCommit::prove_merkle: CUDA state mutex poisoned");
            unsafe {
                assert!(
                    ensure_ctx(&st),
                    "GpuCommit::prove_merkle: cuCtxSetCurrent failed"
                );
                let d_idx = DevBuf::alloc(&st.api, count * 4)
                    .expect("GpuCommit::prove_merkle: failed to allocate index buffer");
                let d_out = DevBuf::alloc(&st.api, count * 32)
                    .expect("GpuCommit::prove_merkle: failed to allocate output buffer");
                assert!(
                    d_idx.upload(&sibling_indices),
                    "GpuCommit::prove_merkle: failed to upload sibling indices"
                );
                let block_dim = 256u32;
                let grid = ((count as u32) + block_dim - 1) / block_dim;
                let mut pn = self.d_nodes;
                let mut pi = d_idx.ptr;
                let mut po = d_out.ptr;
                let mut cnt = count as u32;
                let mut params: [*mut c_void; 4] = [
                    &mut pn as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut cnt as *mut _ as *mut c_void,
                ];
                let launch = (st.api.cuLaunchKernel)(
                    st.fn_gather_hashes,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                );
                assert!(
                    launch == CUDA_SUCCESS,
                    "GpuCommit::prove_merkle: cuLaunchKernel failed ({launch})"
                );
                let sync = (st.api.cuCtxSynchronize)();
                assert!(
                    sync == CUDA_SUCCESS,
                    "GpuCommit::prove_merkle: cuCtxSynchronize failed ({sync})"
                );
                assert!(
                    d_out.download(&mut siblings),
                    "GpuCommit::prove_merkle: D2H download failed"
                );
            }
            PrunedMerkleProof { siblings }
        }
    }

    /// Encode & Merkle-commit a matrix on GPU, keeping `d_cols` and `d_nodes`
    /// resident in VRAM and downloading only the 32-byte Merkle root!
    pub fn commit_matrix_resident_cuda(
        poly: &[Gf128],
        m: usize,
        n: usize,
        rs: &BinaryRsCode,
        flip_rows: bool,
    ) -> Option<GpuCommit> {
        let block = rs.block_len();
        let num_cosets = block / m;
        if n < 4 || n % 4 != 0 || m < 1024 || rs.log_block > 30 {
            return None;
        }
        let cols_bytes = n.checked_mul(block)?.checked_mul(16)?;
        let nodes_bytes = 2usize.checked_mul(block)?.checked_mul(32)?;
        let poly_bytes = poly.len().checked_mul(16)?;
        let total_vram = cols_bytes.checked_add(nodes_bytes)?.checked_add(poly_bytes)?;
        if total_vram > 4usize * 1024 * 1024 * 1024 {
            return None;
        }
        let m_u32 = u32::try_from(m).ok()?;
        let n_u32 = u32::try_from(n).ok()?;
        let block_u32 = u32::try_from(block).ok()?;
        let num_cosets_u32 = u32::try_from(num_cosets).ok()?;

        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) || !upload_rs_basis(&mut st, rs) {
                return None;
            }
            let profile = std::env::var_os("MAGNETAR_PROFILE_GPU").is_some();
            let t0 = std::time::Instant::now();
            let row_mask: u32 = if flip_rows { (m - 1) as u32 } else { 0 };
            let total_row_bytes = (n * 16) as u64;
            let poly_bytes = poly.len() * 16;

            let s = &mut *st;
            let d_poly_ptr = DeviceState::ensure_ws(&s.api, &mut s.ws_poly, poly_bytes)?;
            let mut d_cols_ptr: CUdeviceptr = 0;
            if (st.api.cuMemAlloc_v2)(&mut d_cols_ptr, cols_bytes) != CUDA_SUCCESS {
                return None;
            }
            let mut d_nodes_ptr: CUdeviceptr = 0;
            if (st.api.cuMemAlloc_v2)(&mut d_nodes_ptr, nodes_bytes) != CUDA_SUCCESS {
                let _ = (st.api.cuMemFree_v2)(d_cols_ptr);
                return None;
            }
            let cleanup = |api: &CudaApi, c: CUdeviceptr, nd: CUdeviceptr| {
                let _ = (api.cuMemFree_v2)(c);
                let _ = (api.cuMemFree_v2)(nd);
            };
            let d_leaves_ptr = d_nodes_ptr + (block as u64) * 32;

            if (st.api.cuMemcpyHtoD_v2)(d_poly_ptr, poly.as_ptr() as *const c_void, poly_bytes)
                != CUDA_SUCCESS
            {
                cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_h2d = t0.elapsed().as_secs_f64() * 1000.0;

            let block_dim = 256u32;

            // 1. Transpose + replicate all columns
            {
                let total = (m * n) as u64;
                let grid = ((total + block_dim as u64 - 1) / block_dim as u64) as u32;
                let mut p_in = d_poly_ptr;
                let mut p_out = d_cols_ptr;
                let mut m_arg = m_u32;
                let mut n_arg = n_u32;
                let mut b_arg = block_u32;
                let mut cs_arg = num_cosets_u32;
                let mut rm_arg = row_mask;
                let mut params: [*mut c_void; 7] = [
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut m_arg as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                    &mut b_arg as *mut _ as *mut c_void,
                    &mut cs_arg as *mut _ as *mut c_void,
                    &mut rm_arg as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_transpose_replicate,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_tr = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Additive NTT on all `n * num_cosets` cosets simultaneously
            if !launch_ntt_inplace(&st, d_cols_ptr, rs.log_msg, n as u32, num_cosets as u32) {
                cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_ntt = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Leaf SHA-256 hashes (init + 4-col updates + finalize)
            let grid_leaves = (block as u32 + block_dim - 1) / block_dim;
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut params: [*mut c_void; 2] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_init,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                    return None;
                }
            }
            for c0 in (0..n).step_by(4) {
                let mut lp = d_leaves_ptr;
                let mut cp = d_cols_ptr + (c0 as u64) * (block as u64) * 16;
                let mut bl = block as u32;
                let mut params: [*mut c_void; 3] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_update4,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                    return None;
                }
            }
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut tb = total_row_bytes;
                let mut params: [*mut c_void; 3] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_finalize,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_leaves = t0.elapsed().as_secs_f64() * 1000.0;

            // 4. Merkle internal nodes
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block as u32) {
                cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                return None;
            }
            let t_merkle = t0.elapsed().as_secs_f64() * 1000.0;

            // 5. Download ONLY the 32-byte Merkle root!
            let mut root: Hash = [0u8; 32];
            if (st.api.cuMemcpyDtoH_v2)(
                root.as_mut_ptr() as *mut c_void,
                d_nodes_ptr + 32, // nodes[1]
                32,
            ) != CUDA_SUCCESS
            {
                cleanup(&st.api, d_cols_ptr, d_nodes_ptr);
                return None;
            }
            if profile {
                let t_end = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "  [cuda RESIDENT {m}x{n} blk={block}] h2d={t_h2d:.1}ms tr={:.1}ms ntt={:.1}ms leaves={:.1}ms merkle={:.1}ms root_d2h={:.2}ms total={t_end:.1}ms",
                    t_tr - t_h2d,
                    t_ntt - t_tr,
                    t_leaves - t_ntt,
                    t_merkle - t_leaves,
                    t_end - t_merkle
                );
            }
            Some(GpuCommit {
                d_cols: d_cols_ptr,
                d_nodes: d_nodes_ptr,
                num_leaves: block,
                log_leaves: block.trailing_zeros() as usize,
                num_cols: n,
                root,
            })
        }
    }

    pub fn gf128_mul_batch_cuda(a: &[Gf128], b: &[Gf128]) -> Option<Vec<Gf128>> {
        if a.len() != b.len() || a.is_empty() {
            return None;
        }
        let engine = CudaEngine::get()?;
        let st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = a.len() * 16;
            let d_a = DevBuf::alloc(&st.api, bytes)?;
            let d_b = DevBuf::alloc(&st.api, bytes)?;
            let d_out = DevBuf::alloc(&st.api, bytes)?;
            if !d_a.upload(a) || !d_b.upload(b) {
                return None;
            }
            let block_dim = 256u32;
            let count = a.len() as u32;
            let grid = (count + block_dim - 1) / block_dim;
            let mut pa = d_a.ptr;
            let mut pb = d_b.ptr;
            let mut po = d_out.ptr;
            let mut cnt = count;
            let mut params: [*mut c_void; 4] = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void,
                &mut cnt as *mut _ as *mut c_void,
            ];
            if (st.api.cuLaunchKernel)(
                st.fn_gf128_mul_batch,
                grid,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let mut out = vec![Gf128::ZERO; a.len()];
            if !d_out.download(&mut out) {
                return None;
            }
            Some(out)
        }
    }

    pub fn commit_matrix_streaming_cuda(
        poly: &[Gf128],
        m: usize,
        n: usize,
        rs: &BinaryRsCode,
        flip_rows: bool,
    ) -> Option<MerkleTree> {
        let block = rs.block_len();
        let num_cosets = block / m;
        if n < 4 || n % 4 != 0 || m < 1024 || rs.log_block > 30 {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) || !upload_rs_basis(&mut st, rs) {
                return None;
            }
            const GROUP_COLS: usize = 4;
            let row_mask: u32 = if flip_rows { (m - 1) as u32 } else { 0 };
            let total_row_bytes = (n * 16) as u64;

            let profile = std::env::var_os("MAGNETAR_PROFILE_GPU").is_some();
            let t0 = std::time::Instant::now();
            let poly_bytes = poly.len() * 16;
            let group_bytes = GROUP_COLS * block * 16;
            let nodes_bytes = 2 * block * 32;
            if poly_bytes
                .saturating_add(group_bytes)
                .saturating_add(nodes_bytes)
                > 4usize * 1024 * 1024 * 1024
            {
                return None;
            }

            let s = &mut *st;
            let d_poly_ptr = DeviceState::ensure_ws(&s.api, &mut s.ws_poly, poly_bytes)?;
            let d_group_cols_ptr =
                DeviceState::ensure_ws(&s.api, &mut s.ws_group_cols, group_bytes)?;
            let d_nodes_ptr = DeviceState::ensure_ws(&s.api, &mut s.ws_nodes, nodes_bytes)?;
            if (st.api.cuMemcpyHtoD_v2)(d_poly_ptr, poly.as_ptr() as *const c_void, poly_bytes)
                != CUDA_SUCCESS
            {
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_h2d = t0.elapsed().as_secs_f64() * 1000.0;
            let d_leaves_ptr = d_nodes_ptr + (block as u64) * 32;

            let block_dim = 256u32;
            let grid_leaves = (block as u32 + block_dim - 1) / block_dim;
            let grid_rows = (m as u32 + block_dim - 1) / block_dim;

            // Init leaf SHA-256 states
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut params: [*mut c_void; 2] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_init,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }

            for c0 in (0..n).step_by(GROUP_COLS) {
                // Transpose + replicate 4 columns directly from resident `d_poly`!
                {
                    let mut p_in = d_poly_ptr;
                    let mut p_out = d_group_cols_ptr;
                    let mut m_arg = m as u32;
                    let mut stride_arg = n as u32;
                    let mut c0_arg = c0 as u32;
                    let mut b_arg = block as u32;
                    let mut cs_arg = num_cosets as u32;
                    let mut rm_arg = row_mask;
                    let mut params: [*mut c_void; 8] = [
                        &mut p_in as *mut _ as *mut c_void,
                        &mut p_out as *mut _ as *mut c_void,
                        &mut m_arg as *mut _ as *mut c_void,
                        &mut stride_arg as *mut _ as *mut c_void,
                        &mut c0_arg as *mut _ as *mut c_void,
                        &mut b_arg as *mut _ as *mut c_void,
                        &mut cs_arg as *mut _ as *mut c_void,
                        &mut rm_arg as *mut _ as *mut c_void,
                    ];
                    if (st.api.cuLaunchKernel)(
                        st.fn_transpose_replicate_group,
                        grid_rows,
                        1,
                        1,
                        block_dim,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return None;
                    }
                }

                // Additive NTT on all 4 columns x num_cosets in parallel!
                if !launch_ntt_inplace(
                    &st,
                    d_group_cols_ptr,
                    rs.log_msg,
                    GROUP_COLS as u32,
                    num_cosets as u32,
                ) {
                    return None;
                }

                // Stream-compress 64 bytes per leaf directly from column-major GPU buffer!
                {
                    let mut lp = d_leaves_ptr;
                    let mut cp = d_group_cols_ptr;
                    let mut bl = block as u32;
                    let mut params: [*mut c_void; 3] = [
                        &mut lp as *mut _ as *mut c_void,
                        &mut cp as *mut _ as *mut c_void,
                        &mut bl as *mut _ as *mut c_void,
                    ];
                    if (st.api.cuLaunchKernel)(
                        st.fn_sha_update4,
                        grid_leaves,
                        1,
                        1,
                        block_dim,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return None;
                    }
                }
            }

            // Finalize leaves
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut tb = total_row_bytes;
                let mut params: [*mut c_void; 3] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_finalize,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }

            // Build all Merkle internal nodes on GPU
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_ntt_leaves = t0.elapsed().as_secs_f64() * 1000.0;
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block as u32) {
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let t_merkle = t0.elapsed().as_secs_f64() * 1000.0;

            let mut nodes: Vec<Hash> = vec![[0u8; 32]; 2 * block];
            if (st.api.cuMemcpyDtoH_v2)(
                nodes.as_mut_ptr() as *mut c_void,
                d_nodes_ptr,
                nodes_bytes,
            ) != CUDA_SUCCESS
            {
                return None;
            }
            if profile {
                let t_d2h = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "  [cuda stream {m}x{n} blk={block}] h2d={t_h2d:.1}ms ntt+leaves={:.1}ms merkle={:.1}ms d2h={:.1}ms total={t_d2h:.1}ms",
                    t_ntt_leaves - t_h2d,
                    t_merkle - t_ntt_leaves,
                    t_d2h - t_merkle
                );
            }
            Some(MerkleTree::from_raw_nodes(block, nodes))
        }
    }

    pub fn commit_matrix_opt_cuda(
        poly: &[Gf128],
        m: usize,
        n: usize,
        rs: &BinaryRsCode,
        flip_rows: bool,
    ) -> Option<(Vec<Gf128>, usize, MerkleTree)> {
        let block = rs.block_len();
        let num_cosets = block / m;
        if n < 4 || n % 4 != 0 || m < 1024 || rs.log_block > 30 {
            return None;
        }
        // Keep VRAM safe on 8 GiB cards (limit to ~4 GiB for cols + nodes)
        let cols_bytes = n.checked_mul(block)?.checked_mul(16)?;
        let nodes_bytes = 2usize.checked_mul(block)?.checked_mul(32)?;
        let poly_bytes = poly.len().checked_mul(16)?;
        let total_vram = cols_bytes.checked_add(nodes_bytes)?.checked_add(poly_bytes)?;
        if total_vram > 4usize * 1024 * 1024 * 1024 {
            return None;
        }
        let m_u32 = u32::try_from(m).ok()?;
        let n_u32 = u32::try_from(n).ok()?;
        let block_u32 = u32::try_from(block).ok()?;
        let num_cosets_u32 = u32::try_from(num_cosets).ok()?;

        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) || !upload_rs_basis(&mut st, rs) {
                return None;
            }
            let profile = std::env::var_os("MAGNETAR_PROFILE_GPU").is_some();
            let t0 = std::time::Instant::now();
            let row_mask: u32 = if flip_rows { (m - 1) as u32 } else { 0 };
            let total_row_bytes = (n * 16) as u64;
            let poly_bytes = poly.len() * 16;

            const MAX_PERSISTENT_COLS_BYTES: usize = 256 * 1024 * 1024;
            let (d_poly_ptr, d_cols_ws_ptr, d_nodes_ptr) = {
                let s = &mut *st;
                let dp = DeviceState::ensure_ws(&s.api, &mut s.ws_poly, poly_bytes)?;
                let dc = if cols_bytes > MAX_PERSISTENT_COLS_BYTES {
                    0
                } else {
                    DeviceState::ensure_ws(&s.api, &mut s.ws_group_cols, cols_bytes)?
                };
                let dn = DeviceState::ensure_ws(&s.api, &mut s.ws_nodes, nodes_bytes)?;
                (dp, dc, dn)
            };
            let tmp_cols = if cols_bytes > MAX_PERSISTENT_COLS_BYTES {
                Some(DevBuf::alloc(&st.api, cols_bytes)?)
            } else {
                None
            };
            let d_cols_ptr = match &tmp_cols {
                Some(b) => b.ptr,
                None => d_cols_ws_ptr,
            };
            let d_leaves_ptr = d_nodes_ptr + (block as u64) * 32;

            if (st.api.cuMemcpyHtoD_v2)(d_poly_ptr, poly.as_ptr() as *const c_void, poly_bytes)
                != CUDA_SUCCESS
            {
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_h2d = t0.elapsed().as_secs_f64() * 1000.0;

            let block_dim = 256u32;

            // 1. Transpose + replicate all columns
            {
                let total = (m * n) as u64;
                let grid = ((total + block_dim as u64 - 1) / block_dim as u64) as u32;
                let mut p_in = d_poly_ptr;
                let mut p_out = d_cols_ptr;
                let mut m_arg = m_u32;
                let mut n_arg = n_u32;
                let mut b_arg = block_u32;
                let mut cs_arg = num_cosets_u32;
                let mut rm_arg = row_mask;
                let mut params: [*mut c_void; 7] = [
                    &mut p_in as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut m_arg as *mut _ as *mut c_void,
                    &mut n_arg as *mut _ as *mut c_void,
                    &mut b_arg as *mut _ as *mut c_void,
                    &mut cs_arg as *mut _ as *mut c_void,
                    &mut rm_arg as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_transpose_replicate,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_tr = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Additive NTT on all `n * num_cosets` cosets simultaneously!
            if !launch_ntt_inplace(&st, d_cols_ptr, rs.log_msg, n as u32, num_cosets as u32) {
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_ntt = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Init + stream update (4 cols per launch) + finalize leaves
            let grid_leaves = (block as u32 + block_dim - 1) / block_dim;
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut params: [*mut c_void; 2] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_init,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }
            for c0 in (0..n).step_by(4) {
                let mut lp = d_leaves_ptr;
                let mut cp = d_cols_ptr + (c0 as u64) * (block as u64) * 16;
                let mut bl = block as u32;
                let mut params: [*mut c_void; 3] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_update4,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }
            {
                let mut lp = d_leaves_ptr;
                let mut bl = block as u32;
                let mut tb = total_row_bytes;
                let mut params: [*mut c_void; 3] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                    &mut tb as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_finalize,
                    grid_leaves,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_leaves = t0.elapsed().as_secs_f64() * 1000.0;

            // 4. Build Merkle internal nodes
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block as u32) {
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let t_merkle = t0.elapsed().as_secs_f64() * 1000.0;

            let mut cols: Vec<Gf128> = vec![Gf128::ZERO; n * block];
            let mut nodes: Vec<Hash> = vec![[0u8; 32]; 2 * block];
            if (st.api.cuMemcpyDtoH_v2)(cols.as_mut_ptr() as *mut c_void, d_cols_ptr, cols_bytes)
                != CUDA_SUCCESS
                || (st.api.cuMemcpyDtoH_v2)(
                    nodes.as_mut_ptr() as *mut c_void,
                    d_nodes_ptr,
                    nodes_bytes,
                ) != CUDA_SUCCESS
            {
                return None;
            }
            if profile {
                let t_d2h = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "  [cuda opt {m}x{n} blk={block}] h2d={t_h2d:.1}ms tr={:.1}ms ntt={:.1}ms leaves={:.1}ms merkle={:.1}ms d2h={:.1}ms total={t_d2h:.1}ms",
                    t_tr - t_h2d,
                    t_ntt - t_tr,
                    t_leaves - t_ntt,
                    t_merkle - t_leaves,
                    t_d2h - t_merkle
                );
            }
            Some((cols, block, MerkleTree::from_raw_nodes(block, nodes)))
        }
    }

    pub fn sumcheck_product2_sum_cuda(f: &[Gf128], g: &[Gf128]) -> Option<(Gf128, Gf128)> {
        let half = f.len() / 2;
        if f.len() != g.len() || half < (1 << 16) {
            return None;
        }
        let engine = CudaEngine::get()?;
        let st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = f.len() * 16;
            let block_dim = 256u32;
            let grid = ((half + block_dim as usize - 1) / block_dim as usize).min(1024) as u32;
            let d_f = DevBuf::alloc(&st.api, bytes)?;
            let d_g = DevBuf::alloc(&st.api, bytes)?;
            let d_c0 = DevBuf::alloc(&st.api, grid as usize * 16)?;
            let d_c2 = DevBuf::alloc(&st.api, grid as usize * 16)?;
            if !d_f.upload(f) || !d_g.upload(g) {
                return None;
            }
            let mut pf = d_f.ptr;
            let mut pg = d_g.ptr;
            let mut pc0 = d_c0.ptr;
            let mut pc2 = d_c2.ptr;
            let mut h = half as u64;
            let mut params: [*mut c_void; 5] = [
                &mut pf as *mut _ as *mut c_void,
                &mut pg as *mut _ as *mut c_void,
                &mut pc0 as *mut _ as *mut c_void,
                &mut pc2 as *mut _ as *mut c_void,
                &mut h as *mut _ as *mut c_void,
            ];
            if (st.api.cuLaunchKernel)(
                st.fn_sc_prod2,
                grid,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let mut c0s = vec![Gf128::ZERO; grid as usize];
            let mut c2s = vec![Gf128::ZERO; grid as usize];
            if !d_c0.download(&mut c0s) || !d_c2.download(&mut c2s) {
                return None;
            }
            let mut c0 = Gf128::ZERO;
            let mut c2 = Gf128::ZERO;
            for i in 0..grid as usize {
                c0 += c0s[i];
                c2 += c2s[i];
            }
            Some((c0, c2))
        }
    }

    pub fn fold_lsb_cuda(values: &[Gf128], r: Gf128) -> Option<Vec<Gf128>> {
        let half = values.len() / 2;
        if half < (1 << 16) {
            return None;
        }
        let engine = CudaEngine::get()?;
        let st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let d_src = DevBuf::alloc(&st.api, values.len() * 16)?;
            let d_dst = DevBuf::alloc(&st.api, half * 16)?;
            if !d_src.upload(values) {
                return None;
            }
            let block_dim = 256u32;
            let grid = ((half + block_dim as usize - 1) / block_dim as usize) as u32;
            let mut ps = d_src.ptr;
            let mut pd = d_dst.ptr;
            let mut r_arg = [r.0 as u64, (r.0 >> 64) as u64];
            let mut h = half as u64;
            let mut params: [*mut c_void; 4] = [
                &mut ps as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void,
                &mut r_arg as *mut _ as *mut c_void,
                &mut h as *mut _ as *mut c_void,
            ];
            if (st.api.cuLaunchKernel)(
                st.fn_fold_lsb,
                grid,
                1,
                1,
                block_dim,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ) != CUDA_SUCCESS
            {
                return None;
            }
            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let mut out = vec![Gf128::ZERO; half];
            if !d_dst.download(&mut out) {
                return None;
            }
            Some(out)
        }
    }

    /// 100% GPU-resident multi-round degree-2 product sum-check (`sum_x f[x] * g[x]`).
    /// Uploads `f` and `g` ONCE, keeps all ping-pong folds in VRAM, and downloads only
    /// 32 bytes (`c0, c2`) per round!
    /// Returns `(rounds, challenges, folded_f, folded_g)` when `f.len() >= 1 << 16`.
    pub fn prove_product2_rounds_cuda(
        f: &[Gf128],
        g: &[Gf128],
        num_rounds: usize,
        transcript: &mut Transcript,
    ) -> Option<(Vec<RoundPoly>, Vec<Gf128>, Vec<Gf128>, Vec<Gf128>)> {
        let n = f.len();
        if n != g.len()
            || !n.is_power_of_two()
            || n < (1 << 16)
            || num_rounds == 0
            || num_rounds > n.trailing_zeros() as usize
        {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        let mut local_transcript = transcript.clone();
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = n * 16;
            let half_bytes = bytes / 2;
            let max_grid = 1024usize;
            let block_dim = 256u32;

            // Carve all buffers from one persistent grow-only VRAM workspace (0 cuMemAlloc per call!).
            let off_f0 = 0usize;
            let off_g0 = off_f0 + bytes;
            let off_f1 = off_g0 + bytes;
            let off_g1 = off_f1 + half_bytes;
            let off_c0 = off_g1 + half_bytes;
            let off_c2 = off_c0 + max_grid * 16;
            let off_pair = off_c2 + max_grid * 16;
            let total_ws = off_pair + 32;
            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, total_ws)?
            };
            let d_f0_ptr = base_ptr + off_f0 as u64;
            let d_g0_ptr = base_ptr + off_g0 as u64;
            let d_f1_ptr = base_ptr + off_f1 as u64;
            let d_g1_ptr = base_ptr + off_g1 as u64;
            let d_c0_ptr = base_ptr + off_c0 as u64;
            let d_c2_ptr = base_ptr + off_c2 as u64;
            let d_pair_ptr = base_ptr + off_pair as u64;

            if (st.api.cuMemcpyHtoD_v2)(d_f0_ptr, f.as_ptr() as *const c_void, bytes)
                != CUDA_SUCCESS
                || (st.api.cuMemcpyHtoD_v2)(d_g0_ptr, g.as_ptr() as *const c_void, bytes)
                    != CUDA_SUCCESS
            {
                return None;
            }

            let mut cur_len = n;
            let mut src_is_0 = true;
            let mut rounds = Vec::with_capacity(num_rounds);
            let mut challenges = Vec::with_capacity(num_rounds);
            let mut pair_host = [Gf128::ZERO; 2];
            let mut rounds_done = 0usize;
            const GPU_SUMCHECK_MIN_LEN: usize = 1 << 12;

            for _ in 0..num_rounds {
                if cur_len <= GPU_SUMCHECK_MIN_LEN {
                    break;
                }
                let half = cur_len / 2;
                let grid = ((half + block_dim as usize - 1) / block_dim as usize).min(max_grid) as u32;
                let (mut pf_src, mut pg_src, mut pf_dst, mut pg_dst) = if src_is_0 {
                    (d_f0_ptr, d_g0_ptr, d_f1_ptr, d_g1_ptr)
                } else {
                    (d_f1_ptr, d_g1_ptr, d_f0_ptr, d_g0_ptr)
                };
                let mut pc0 = d_c0_ptr;
                let mut pc2 = d_c2_ptr;
                let mut h = half as u64;
                let mut params: [*mut c_void; 5] = [
                    &mut pf_src as *mut _ as *mut c_void,
                    &mut pg_src as *mut _ as *mut c_void,
                    &mut pc0 as *mut _ as *mut c_void,
                    &mut pc2 as *mut _ as *mut c_void,
                    &mut h as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sc_prod2,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                let mut p_out = d_pair_ptr;
                let mut cnt = grid;
                let mut fparams: [*mut c_void; 4] = [
                    &mut pc0 as *mut _ as *mut c_void,
                    &mut pc2 as *mut _ as *mut c_void,
                    &mut p_out as *mut _ as *mut c_void,
                    &mut cnt as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sc_prod2_final,
                    1,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    fparams.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                if (st.api.cuMemcpyDtoH_v2)(
                    pair_host.as_mut_ptr() as *mut c_void,
                    d_pair_ptr,
                    32,
                ) != CUDA_SUCCESS
                {
                    return None;
                }

                let rp = RoundPoly {
                    coeffs: vec![pair_host[0], pair_host[1]],
                };
                local_transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                let r = local_transcript.challenge_gf128();
                rounds.push(rp);
                challenges.push(r);

                let fgrid = ((half + block_dim as usize - 1) / block_dim as usize) as u32;
                let mut r_arg = [r.0 as u64, (r.0 >> 64) as u64];
                let mut fh = half as u64;
                let mut fp: [*mut c_void; 6] = [
                    &mut pf_src as *mut _ as *mut c_void,
                    &mut pg_src as *mut _ as *mut c_void,
                    &mut pf_dst as *mut _ as *mut c_void,
                    &mut pg_dst as *mut _ as *mut c_void,
                    &mut r_arg as *mut _ as *mut c_void,
                    &mut fh as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_fold_lsb_pair,
                    fgrid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    fp.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                cur_len = half;
                src_is_0 = !src_is_0;
                rounds_done += 1;
            }

            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let (f_ptr, g_ptr) = if src_is_0 {
                (d_f0_ptr, d_g0_ptr)
            } else {
                (d_f1_ptr, d_g1_ptr)
            };
            let mut f_out = vec![Gf128::ZERO; cur_len];
            let mut g_out = vec![Gf128::ZERO; cur_len];
            if (st.api.cuMemcpyDtoH_v2)(
                f_out.as_mut_ptr() as *mut c_void,
                f_ptr,
                cur_len * 16,
            ) != CUDA_SUCCESS
                || (st.api.cuMemcpyDtoH_v2)(
                    g_out.as_mut_ptr() as *mut c_void,
                    g_ptr,
                    cur_len * 16,
                ) != CUDA_SUCCESS
            {
                return None;
            }
            drop(st);
            // Commit transcript only after all GPU rounds and D2H succeeded.
            *transcript = local_transcript;
            // Finish tail rounds (`<= 4096` elems) on CPU with zero GPU sync overhead!
            if rounds_done < num_rounds {
                let (tail_rounds, tail_chals) =
                    crate::sumcheck::prove_product2_rounds(
                        &mut f_out,
                        &mut g_out,
                        num_rounds - rounds_done,
                        transcript,
                    );
                rounds.extend(tail_rounds);
                challenges.extend(tail_chals);
            }
            Some((rounds, challenges, f_out, g_out))
        }
    }

    /// 100% GPU-resident multi-round Gruen split-eq degree-3 R1CS sum-check:
    /// `sum_x eq(tau, x) * (a[x] * b[x] + c[x]) = initial_claim`.
    /// Uploads `(a, b, c)` ONCE, folds in VRAM via ping-pong, and downloads only
    /// 48 bytes (`q0, q1, q2`) per round!
    pub fn prove_eq_r1cs_gruen_cuda(
        a: &[Gf128],
        b: &[Gf128],
        c: &[Gf128],
        tau: &[Gf128],
        initial_claim: Gf128,
        transcript: &mut Transcript,
    ) -> Option<(SumcheckProof, Vec<Gf128>, Gf128, Gf128, Gf128)> {
        let num_rounds = tau.len();
        let n = a.len();
        if n != (1usize << num_rounds) || b.len() != n || c.len() != n || n < (1 << 16) {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        let mut local_transcript = transcript.clone();
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = n * 16;
            let half_bytes = bytes / 2;
            let max_grid = 1024usize;
            let block_dim = 256u32;
            let max_eq_len = 1usize << ((num_rounds + 1) / 2);
            let max_eq_bytes = max_eq_len * 16;

            // Carve all buffers from one persistent grow-only VRAM workspace (0 cuMemAlloc per call!).
            let off_a0 = 0usize;
            let off_b0 = off_a0 + bytes;
            let off_c0 = off_b0 + bytes;
            let off_a1 = off_c0 + bytes;
            let off_b1 = off_a1 + half_bytes;
            let off_c1 = off_b1 + half_bytes;
            let off_eq_lo = off_c1 + half_bytes;
            let off_eq_hi = off_eq_lo + max_eq_bytes;
            let off_q0 = off_eq_hi + max_eq_bytes;
            let off_q1 = off_q0 + max_grid * 16;
            let off_q2 = off_q1 + max_grid * 16;
            let off_triple = off_q2 + max_grid * 16;
            let total_ws = off_triple + 48;
            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, total_ws)?
            };
            let d_a0_ptr = base_ptr + off_a0 as u64;
            let d_b0_ptr = base_ptr + off_b0 as u64;
            let d_c0_ptr = base_ptr + off_c0 as u64;
            let d_a1_ptr = base_ptr + off_a1 as u64;
            let d_b1_ptr = base_ptr + off_b1 as u64;
            let d_c1_ptr = base_ptr + off_c1 as u64;
            let d_eq_lo_ptr = base_ptr + off_eq_lo as u64;
            let d_eq_hi_ptr = base_ptr + off_eq_hi as u64;
            let d_q0_ptr = base_ptr + off_q0 as u64;
            let d_q1_ptr = base_ptr + off_q1 as u64;
            let d_q2_ptr = base_ptr + off_q2 as u64;
            let d_triple_ptr = base_ptr + off_triple as u64;

            if (st.api.cuMemcpyHtoD_v2)(d_a0_ptr, a.as_ptr() as *const c_void, bytes)
                != CUDA_SUCCESS
                || (st.api.cuMemcpyHtoD_v2)(d_b0_ptr, b.as_ptr() as *const c_void, bytes)
                    != CUDA_SUCCESS
                || (st.api.cuMemcpyHtoD_v2)(d_c0_ptr, c.as_ptr() as *const c_void, bytes)
                    != CUDA_SUCCESS
            {
                return None;
            }

            let mut cur_len = n;
            let mut src_is_0 = true;
            let mut claim = initial_claim;
            let mut eq_prefix = Gf128::ONE;
            let mut rounds = Vec::with_capacity(num_rounds);
            let mut challenges = Vec::with_capacity(num_rounds);
            let mut triple_host = [Gf128::ZERO; 3];
            let mut rounds_done = 0usize;
            const GPU_GRUEN_MIN_LEN: usize = 1 << 15;

            for round in 0..num_rounds {
                if cur_len <= GPU_GRUEN_MIN_LEN {
                    break;
                }
                let half = cur_len / 2;
                let tau_i = tau[round];
                let rem = &tau[round + 1..];
                let lo_bits = rem.len() / 2;
                let eq_lo = crate::field::eq_table(&rem[..lo_bits]);
                let eq_hi = crate::field::eq_table(&rem[lo_bits..]);
                if (st.api.cuMemcpyHtoD_v2)(
                    d_eq_lo_ptr,
                    eq_lo.as_ptr() as *const c_void,
                    eq_lo.len() * 16,
                ) != CUDA_SUCCESS
                    || (st.api.cuMemcpyHtoD_v2)(
                        d_eq_hi_ptr,
                        eq_hi.as_ptr() as *const c_void,
                        eq_hi.len() * 16,
                    ) != CUDA_SUCCESS
                {
                    return None;
                }

                let need_q1: u32 = if tau_i.is_zero() { 1 } else { 0 };
                let grid = ((half + block_dim as usize - 1) / block_dim as usize).min(max_grid) as u32;
                let (mut pa_s, mut pb_s, mut pc_s, mut pa_d, mut pb_d, mut pc_d) = if src_is_0 {
                    (d_a0_ptr, d_b0_ptr, d_c0_ptr, d_a1_ptr, d_b1_ptr, d_c1_ptr)
                } else {
                    (d_a1_ptr, d_b1_ptr, d_c1_ptr, d_a0_ptr, d_b0_ptr, d_c0_ptr)
                };
                let mut pe_lo = d_eq_lo_ptr;
                let mut pe_hi = d_eq_hi_ptr;
                let mut pq0 = d_q0_ptr;
                let mut pq1 = d_q1_ptr;
                let mut pq2 = d_q2_ptr;
                let mut h = half as u64;
                let mut lb = lo_bits as u32;
                let mut nq1 = need_q1;
                let mut params: [*mut c_void; 11] = [
                    &mut pa_s as *mut _ as *mut c_void,
                    &mut pb_s as *mut _ as *mut c_void,
                    &mut pc_s as *mut _ as *mut c_void,
                    &mut pe_lo as *mut _ as *mut c_void,
                    &mut pe_hi as *mut _ as *mut c_void,
                    &mut pq0 as *mut _ as *mut c_void,
                    &mut pq1 as *mut _ as *mut c_void,
                    &mut pq2 as *mut _ as *mut c_void,
                    &mut h as *mut _ as *mut c_void,
                    &mut lb as *mut _ as *mut c_void,
                    &mut nq1 as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_eq_r1cs,
                    grid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                let mut pt = d_triple_ptr;
                let mut cnt = grid;
                let mut fparams: [*mut c_void; 5] = [
                    &mut pq0 as *mut _ as *mut c_void,
                    &mut pq1 as *mut _ as *mut c_void,
                    &mut pq2 as *mut _ as *mut c_void,
                    &mut pt as *mut _ as *mut c_void,
                    &mut cnt as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_eq_r1cs_final,
                    1,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    fparams.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                if (st.api.cuMemcpyDtoH_v2)(
                    triple_host.as_mut_ptr() as *mut c_void,
                    d_triple_ptr,
                    48,
                ) != CUDA_SUCCESS
                {
                    return None;
                }

                let q0 = triple_host[0] * eq_prefix;
                let q2 = triple_host[2] * eq_prefix;
                let q1 = if need_q1 != 0 {
                    triple_host[1] * eq_prefix
                } else {
                    (claim + q0) * tau_i.inv().unwrap() + q2
                };
                let one_plus_t = Gf128::ONE + tau_i;
                let c0 = one_plus_t * q0;
                let c2 = one_plus_t * q2 + q1;
                let c3 = q2;
                let rp = RoundPoly {
                    coeffs: vec![c0, c2, c3],
                };
                local_transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                let r = local_transcript.challenge_gf128();
                claim = rp.eval_at(claim, r);
                eq_prefix *= Gf128::ONE + tau_i + r;
                rounds.push(rp);
                challenges.push(r);

                let fgrid = ((half + block_dim as usize - 1) / block_dim as usize) as u32;
                let mut r_arg = [r.0 as u64, (r.0 >> 64) as u64];
                let mut fh = half as u64;
                let mut fp: [*mut c_void; 8] = [
                    &mut pa_s as *mut _ as *mut c_void,
                    &mut pb_s as *mut _ as *mut c_void,
                    &mut pc_s as *mut _ as *mut c_void,
                    &mut pa_d as *mut _ as *mut c_void,
                    &mut pb_d as *mut _ as *mut c_void,
                    &mut pc_d as *mut _ as *mut c_void,
                    &mut r_arg as *mut _ as *mut c_void,
                    &mut fh as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_fold_lsb_triple,
                    fgrid,
                    1,
                    1,
                    block_dim,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    fp.as_mut_ptr(),
                    ptr::null_mut(),
                ) != CUDA_SUCCESS
                {
                    return None;
                }
                cur_len = half;
                src_is_0 = !src_is_0;
                rounds_done += 1;
            }

            if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return None;
            }
            let (ap, bp, cp) = if src_is_0 {
                (d_a0_ptr, d_b0_ptr, d_c0_ptr)
            } else {
                (d_a1_ptr, d_b1_ptr, d_c1_ptr)
            };
            let mut a_rem = vec![Gf128::ZERO; cur_len];
            let mut b_rem = vec![Gf128::ZERO; cur_len];
            let mut c_rem = vec![Gf128::ZERO; cur_len];
            if (st.api.cuMemcpyDtoH_v2)(a_rem.as_mut_ptr() as *mut c_void, ap, cur_len * 16)
                != CUDA_SUCCESS
                || (st.api.cuMemcpyDtoH_v2)(b_rem.as_mut_ptr() as *mut c_void, bp, cur_len * 16)
                    != CUDA_SUCCESS
                || (st.api.cuMemcpyDtoH_v2)(c_rem.as_mut_ptr() as *mut c_void, cp, cur_len * 16)
                    != CUDA_SUCCESS
            {
                return None;
            }
            drop(st);
            // Commit transcript only after all GPU rounds and D2H succeeded.
            *transcript = local_transcript;
            // Finish tail rounds (`<= 32768` elems) on CPU with exact `eq_prefix` and transcript!
            for round in rounds_done..num_rounds {
                let half = a_rem.len() / 2;
                let tau_i = tau[round];
                let rem = &tau[round + 1..];
                let lo_bits = rem.len() / 2;
                let eq_lo = crate::field::eq_table(&rem[..lo_bits]);
                let eq_hi = crate::field::eq_table(&rem[lo_bits..]);
                let lo_mask = (1usize << lo_bits) - 1;
                let need_q1 = tau_i.is_zero();
                let eval_range = |start: usize, end: usize| {
                    let mut q0 = Gf128::ZERO;
                    let mut q1_dir = Gf128::ZERO;
                    let mut q2 = Gf128::ZERO;
                    for i in start..end {
                        let w = eq_lo[i & lo_mask] * eq_hi[i >> lo_bits];
                        let av0 = a_rem[2 * i];
                        let av1 = a_rem[2 * i + 1];
                        let bv0 = b_rem[2 * i];
                        let bv1 = b_rem[2 * i + 1];
                        let cv0 = c_rem[2 * i];
                        let da = av0 + av1;
                        let db = bv0 + bv1;
                        q0 += w * (av0 * bv0 + cv0);
                        q2 += w * (da * db);
                        if need_q1 {
                            let cv1 = c_rem[2 * i + 1];
                            q1_dir += w * (av0 * db + da * bv0 + cv0 + cv1);
                        }
                    }
                    (q0, q1_dir, q2)
                };
                let (q0, q1_dir, q2) = if half >= 4096 {
                    use rayon::prelude::*;
                    let nc = half.div_ceil(1024);
                    (0..nc)
                        .into_par_iter()
                        .map(|ci| eval_range(ci * 1024, ((ci + 1) * 1024).min(half)))
                        .reduce(
                            || (Gf128::ZERO, Gf128::ZERO, Gf128::ZERO),
                            |(a0, a1, a2), (b0, b1, b2)| (a0 + b0, a1 + b1, a2 + b2),
                        )
                } else {
                    eval_range(0, half)
                };
                let q0 = q0 * eq_prefix;
                let q2 = q2 * eq_prefix;
                let q1 = if need_q1 {
                    q1_dir * eq_prefix
                } else {
                    (claim + q0) * tau_i.inv().unwrap() + q2
                };
                let one_plus_t = Gf128::ONE + tau_i;
                let c0 = one_plus_t * q0;
                let c2 = one_plus_t * q2 + q1;
                let c3 = q2;
                let rp = RoundPoly {
                    coeffs: vec![c0, c2, c3],
                };
                transcript.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                let r = transcript.challenge_gf128();
                claim = rp.eval_at(claim, r);
                eq_prefix *= Gf128::ONE + tau_i + r;
                rounds.push(rp);
                challenges.push(r);
                crate::field::fold_lsb_in_place(&mut a_rem, r);
                crate::field::fold_lsb_in_place(&mut b_rem, r);
                crate::field::fold_lsb_in_place(&mut c_rem, r);
            }
            Some((SumcheckProof { rounds }, challenges, a_rem[0], b_rem[0], c_rem[0]))
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    commit_matrix_opt_cuda, commit_matrix_resident_cuda, commit_matrix_streaming_cuda,
    device_name, fold_lsb_cuda, gf128_mul_batch_cuda, prove_eq_r1cs_gruen_cuda,
    prove_product2_rounds_cuda, sumcheck_product2_sum_cuda, GpuCommit,
};

#[cfg(not(feature = "cuda"))]
pub fn device_name() -> Option<String> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn gf128_mul_batch_cuda(_a: &[Gf128], _b: &[Gf128]) -> Option<Vec<Gf128>> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn commit_matrix_streaming_cuda(
    _poly: &[Gf128],
    _m: usize,
    _n: usize,
    _rs: &BinaryRsCode,
    _flip_rows: bool,
) -> Option<MerkleTree> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn commit_matrix_opt_cuda(
    _poly: &[Gf128],
    _m: usize,
    _n: usize,
    _rs: &BinaryRsCode,
    _flip_rows: bool,
) -> Option<(Vec<Gf128>, usize, MerkleTree)> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn sumcheck_product2_sum_cuda(_f: &[Gf128], _g: &[Gf128]) -> Option<(Gf128, Gf128)> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn fold_lsb_cuda(_values: &[Gf128], _r: Gf128) -> Option<Vec<Gf128>> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn prove_product2_rounds_cuda(
    _f: &[Gf128],
    _g: &[Gf128],
    _num_rounds: usize,
    _transcript: &mut Transcript,
) -> Option<(Vec<RoundPoly>, Vec<Gf128>, Vec<Gf128>, Vec<Gf128>)> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn prove_eq_r1cs_gruen_cuda(
    _a: &[Gf128],
    _b: &[Gf128],
    _c: &[Gf128],
    _tau: &[Gf128],
    _initial_claim: Gf128,
    _transcript: &mut Transcript,
) -> Option<(SumcheckProof, Vec<Gf128>, Gf128, Gf128, Gf128)> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_gf128_mul_matches_cpu() {
        if device_name().is_none() {
            return;
        }
        let n = 4096usize;
        let a: Vec<Gf128> = (0..n)
            .map(|i| Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0xdead_beef_cafe_babe))
            .collect();
        let b: Vec<Gf128> = (0..n)
            .map(|i| Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x0123_4567_89ab_cdef))
            .collect();
        let gpu = gf128_mul_batch_cuda(&a, &b).expect("cuda mul failed");
        for i in 0..n {
            assert_eq!(gpu[i], a[i] * b[i], "mismatch at index {i}");
        }
    }
}
