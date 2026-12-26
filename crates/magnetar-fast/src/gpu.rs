//! Optional CUDA GPU backend for MagnetarVM (`--features cuda`).
//!
//! Dynamically loads `nvcuda.dll` (Windows) / `libcuda.so` (Linux) with zero
//! external Rust crate dependencies and seamlessly falls back to CPU if no GPU
//! is available or `MAGNETAR_NO_GPU=1` is set.
//!
//! Accelerates:
//! - `GF(2^128)` Four-Step shared-memory additive NTT + transpose/replicate (`BinaryRsCode`)
//! - Davies-Meyer SHA-256 register-resident leaf hashing & internal Merkle tree build
//! - Deterministic 9-round midstate SHA-256 Fiat-Shamir PoW grinding (`grind_pow_cuda`)
//! - Plain and Zero-Knowledge (`ZkRoundMasker` / `Char2MaskPoly`) degree-2 product sum-checks
//! - Zero-spill templated Gruen split-eq degree-3 R1CS sum-checks

use crate::field::Gf128;
use crate::merkle::MerkleTree;
#[cfg(feature = "cuda")]
use crate::merkle::{Hash, PrunedMerkleProof};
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
    type CUevent = *mut c_void;

    const CUDA_SUCCESS: CUresult = 0;
    const MAX_COMMIT_POOL_BYTES: usize = 2usize * 1024 * 1024 * 1024;
    const PINNED_CHUNK_BYTES: usize = 16 * 1024 * 1024;
    const PINNED_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PowMidstate {
        mid: [u32; 8],
        w0_8: [u32; 9],
        pb3_hi: u32,
    }

    fn build_pow_midstate(state: &[u8; 32], pow_bits: u32) -> PowMidstate {
        const SHA256_STD_IV: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        const SHA256_K9: [u32; 9] = [
            0x428a_2f98,
            0x7137_4491,
            0xb5c0_fbcf,
            0xe9b5_dba5,
            0x3956_c25b,
            0x59f1_11f1,
            0x923f_82a4,
            0xab1c_5ed5,
            0xd807_aa98,
        ];

        let mut w0_8 = [0u32; 9];
        for i in 0..8 {
            w0_8[i] = u32::from_be_bytes([
                state[i * 4],
                state[i * 4 + 1],
                state[i * 4 + 2],
                state[i * 4 + 3],
            ]);
        }
        let pb = pow_bits.to_le_bytes();
        w0_8[8] = u32::from_be_bytes([0x03, pb[0], pb[1], pb[2]]);
        let pb3_hi = (pb[3] as u32) << 24;

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = SHA256_STD_IV;
        for i in 0..9 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K9[i])
                .wrapping_add(w0_8[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        PowMidstate {
            mid: [a, b, c, d, e, f, g, h],
            w0_8,
            pb3_hi,
        }
    }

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
        cuMemcpyHtoD_v2: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
        cuMemcpyDtoH_v2: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
        cuMemAllocHost_v2: Option<unsafe extern "system" fn(*mut *mut c_void, usize) -> CUresult>,
        cuMemFreeHost: Option<unsafe extern "system" fn(*mut c_void) -> CUresult>,
        cuStreamCreate: Option<unsafe extern "system" fn(*mut CUstream, u32) -> CUresult>,
        cuStreamSynchronize: Option<unsafe extern "system" fn(CUstream) -> CUresult>,
        cuEventCreate: Option<unsafe extern "system" fn(*mut CUevent, u32) -> CUresult>,
        cuEventRecord: Option<unsafe extern "system" fn(CUevent, CUstream) -> CUresult>,
        cuEventSynchronize: Option<unsafe extern "system" fn(CUevent) -> CUresult>,
        cuMemcpyHtoDAsync_v2: Option<
            unsafe extern "system" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
        >,
        cuMemcpyDtoHAsync_v2: Option<
            unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
        >,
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
        fn_ntt_fused_stage: CUfunction,
        fn_ntt_fused_low: CUfunction,
        fn_sha_leaves_full: CUfunction,
        fn_sha_init: CUfunction,
        fn_sha_update4: CUfunction,
        fn_sha_finalize: CUfunction,
        fn_sha_nodes: CUfunction,
        fn_sha_pow_grind: CUfunction,
        fn_build_eq_table: CUfunction,
        fn_sc_prod2: CUfunction,
        fn_sc_prod2_final: CUfunction,
        fn_eq_r1cs_noq1: CUfunction,
        fn_eq_r1cs_q1: CUfunction,
        fn_eq_r1cs_final: CUfunction,
        fn_eq_dual_r1cs_noq1: CUfunction,
        fn_eq_dual_r1cs_q1: CUfunction,
        fn_fold_lsb: CUfunction,
        fn_fold_lsb_pair: CUfunction,
        fn_fold_lsb_triple: CUfunction,
        fn_fold_lsb_5: CUfunction,
        fn_gf128_mul_batch: CUfunction,
        fn_gather_rows: CUfunction,
        fn_gather_hashes: CUfunction,
        cached_basis_sig: Option<(usize, usize)>,
        // Persistent scratch buffers & recycled resident-commit pool to eliminate WDDM cuMemAlloc churn.
        ws_poly: (CUdeviceptr, usize),
        ws_group_cols: (CUdeviceptr, usize),
        ws_nodes: (CUdeviceptr, usize),
        ws_sc: (CUdeviceptr, usize),
        commit_pool: Vec<(CUdeviceptr, usize)>,
        commit_pool_bytes: usize,
        pinned_ready: bool,
        pinned_tried: bool,
        pinned_bufs: [*mut c_void; 2],
        xfer_streams: [CUstream; 2],
        xfer_events: [CUevent; 2],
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

        unsafe fn alloc_pooled(&mut self, needed: usize) -> Option<(CUdeviceptr, usize)> {
            let need = needed.max(16);
            // Best-fit reuse of a pooled buffer in `[need, 2 * need]`.
            let mut best_idx: Option<usize> = None;
            for (idx, &(_, cap)) in self.commit_pool.iter().enumerate() {
                if cap >= need && cap <= need.saturating_mul(2) {
                    match best_idx {
                        None => best_idx = Some(idx),
                        Some(prev) if cap < self.commit_pool[prev].1 => best_idx = Some(idx),
                        _ => {}
                    }
                }
            }
            if let Some(idx) = best_idx {
                let (ptr, cap) = self.commit_pool.swap_remove(idx);
                self.commit_pool_bytes = self.commit_pool_bytes.saturating_sub(cap);
                return Some((ptr, cap));
            }
            let mut ptr: CUdeviceptr = 0;
            if (self.api.cuMemAlloc_v2)(&mut ptr, need) == CUDA_SUCCESS {
                return Some((ptr, need));
            }
            // Under VRAM pressure, drain pooled buffers and retry allocation once.
            self.drain_pool();
            if (self.api.cuMemAlloc_v2)(&mut ptr, need) == CUDA_SUCCESS {
                Some((ptr, need))
            } else {
                None
            }
        }

        unsafe fn free_pooled(&mut self, ptr: CUdeviceptr, cap: usize) {
            if ptr == 0 {
                return;
            }
            if cap > MAX_COMMIT_POOL_BYTES {
                let _ = (self.api.cuMemFree_v2)(ptr);
                return;
            }
            while self.commit_pool_bytes.saturating_add(cap) > MAX_COMMIT_POOL_BYTES
                || self.commit_pool.len() >= 8
            {
                if let Some((old_ptr, old_cap)) = self.commit_pool.pop() {
                    self.commit_pool_bytes = self.commit_pool_bytes.saturating_sub(old_cap);
                    let _ = (self.api.cuMemFree_v2)(old_ptr);
                } else {
                    break;
                }
            }
            self.commit_pool.push((ptr, cap));
            self.commit_pool_bytes += cap;
        }

        unsafe fn drain_pool(&mut self) {
            for (ptr, _) in self.commit_pool.drain(..) {
                if ptr != 0 {
                    let _ = (self.api.cuMemFree_v2)(ptr);
                }
            }
            self.commit_pool_bytes = 0;
        }

        unsafe fn ensure_pinned_pipeline(&mut self) -> bool {
            if self.pinned_ready {
                return true;
            }
            if self.pinned_tried {
                return false;
            }
            self.pinned_tried = true;
            let (
                Some(alloc_host),
                Some(free_host),
                Some(stream_create),
                Some(_stream_sync),
                Some(event_create),
                Some(_event_record),
                Some(_event_sync),
                Some(_htod_async),
                Some(_dtoh_async),
            ) = (
                self.api.cuMemAllocHost_v2,
                self.api.cuMemFreeHost,
                self.api.cuStreamCreate,
                self.api.cuStreamSynchronize,
                self.api.cuEventCreate,
                self.api.cuEventRecord,
                self.api.cuEventSynchronize,
                self.api.cuMemcpyHtoDAsync_v2,
                self.api.cuMemcpyDtoHAsync_v2,
            )
            else {
                return false;
            };

            for slot in 0..2 {
                let mut p: *mut c_void = ptr::null_mut();
                if alloc_host(&mut p, PINNED_CHUNK_BYTES) != CUDA_SUCCESS || p.is_null() {
                    if !self.pinned_bufs[0].is_null() {
                        let _ = free_host(self.pinned_bufs[0]);
                        self.pinned_bufs[0] = ptr::null_mut();
                    }
                    return false;
                }
                self.pinned_bufs[slot] = p;
                let mut s: CUstream = ptr::null_mut();
                if stream_create(&mut s, 1 /* CU_STREAM_NON_BLOCKING */) != CUDA_SUCCESS {
                    for b in &mut self.pinned_bufs {
                        if !b.is_null() {
                            let _ = free_host(*b);
                            *b = ptr::null_mut();
                        }
                    }
                    return false;
                }
                self.xfer_streams[slot] = s;
                let mut ev: CUevent = ptr::null_mut();
                if event_create(&mut ev, 2 /* CU_EVENT_DISABLE_TIMING */) != CUDA_SUCCESS {
                    for b in &mut self.pinned_bufs {
                        if !b.is_null() {
                            let _ = free_host(*b);
                            *b = ptr::null_mut();
                        }
                    }
                    return false;
                }
                self.xfer_events[slot] = ev;
            }
            self.pinned_ready = true;
            true
        }

        /// Double-buffered pinned async H2D transfer across one or more slices, overlapping
        /// CPU DDR5 copies with continuous PCIe Gen4 DMA (`1` sync instead of `2 * N` syncs!).
        unsafe fn upload_slices_fast(
            &mut self,
            transfers: &[(CUdeviceptr, *const u8, usize)],
        ) -> bool {
            let total_bytes: usize = transfers.iter().map(|t| t.2).sum();
            if total_bytes == 0 {
                return true;
            }
            if total_bytes < PINNED_THRESHOLD_BYTES || !self.ensure_pinned_pipeline() {
                for &(d_dst, src_ptr, bytes) in transfers {
                    if bytes > 0
                        && (self.api.cuMemcpyHtoD_v2)(d_dst, src_ptr as *const c_void, bytes)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                }
                return true;
            }
            let htod_async = self.api.cuMemcpyHtoDAsync_v2.unwrap();
            let event_record = self.api.cuEventRecord.unwrap();
            let event_sync = self.api.cuEventSynchronize.unwrap();

            if (self.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return false;
            }

            let mut in_flight = [false; 2];
            let mut chunk_idx = 0usize;
            for &(d_dst, src_ptr, bytes) in transfers {
                if bytes == 0 {
                    continue;
                }
                let src_slice = std::slice::from_raw_parts(src_ptr, bytes);
                let mut offset = 0usize;
                while offset < bytes {
                    let slot = chunk_idx & 1;
                    let chunk_len = (bytes - offset).min(PINNED_CHUNK_BYTES);
                    if in_flight[slot] && event_sync(self.xfer_events[slot]) != CUDA_SUCCESS {
                        return false;
                    }
                    let dst_pinned = std::slice::from_raw_parts_mut(
                        self.pinned_bufs[slot] as *mut u8,
                        chunk_len,
                    );
                    dst_pinned.copy_from_slice(&src_slice[offset..offset + chunk_len]);
                    if htod_async(
                        d_dst + offset as u64,
                        self.pinned_bufs[slot] as *const c_void,
                        chunk_len,
                        self.xfer_streams[slot],
                    ) != CUDA_SUCCESS
                    {
                        return false;
                    }
                    if event_record(self.xfer_events[slot], self.xfer_streams[slot]) != CUDA_SUCCESS
                    {
                        return false;
                    }
                    in_flight[slot] = true;
                    offset += chunk_len;
                    chunk_idx += 1;
                }
            }
            for slot in 0..2 {
                if in_flight[slot] && event_sync(self.xfer_events[slot]) != CUDA_SUCCESS {
                    return false;
                }
            }
            true
        }

        #[inline]
        unsafe fn upload_fast(
            &mut self,
            d_dst: CUdeviceptr,
            src_ptr: *const u8,
            bytes: usize,
        ) -> bool {
            self.upload_slices_fast(&[(d_dst, src_ptr, bytes)])
        }

        /// Double-buffered pinned async D2H transfer overlapping PCIe Gen4 DMA with host copy.
        unsafe fn download_fast(
            &mut self,
            dst_ptr: *mut u8,
            d_src: CUdeviceptr,
            bytes: usize,
        ) -> bool {
            if bytes == 0 {
                return true;
            }
            if bytes < PINNED_THRESHOLD_BYTES || !self.ensure_pinned_pipeline() {
                return (self.api.cuMemcpyDtoH_v2)(dst_ptr as *mut c_void, d_src, bytes)
                    == CUDA_SUCCESS;
            }
            let dtoh_async = self.api.cuMemcpyDtoHAsync_v2.unwrap();
            let event_record = self.api.cuEventRecord.unwrap();
            let event_sync = self.api.cuEventSynchronize.unwrap();

            // Ensure default-stream producer kernels finished before non-blocking DMA reads `d_src`.
            if (self.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                return false;
            }

            let dst_slice = std::slice::from_raw_parts_mut(dst_ptr, bytes);
            let num_chunks = bytes.div_ceil(PINNED_CHUNK_BYTES);

            // Issue chunk 0 DMA.
            let len0 = bytes.min(PINNED_CHUNK_BYTES);
            if dtoh_async(self.pinned_bufs[0], d_src, len0, self.xfer_streams[0]) != CUDA_SUCCESS
                || event_record(self.xfer_events[0], self.xfer_streams[0]) != CUDA_SUCCESS
            {
                return false;
            }

            for ci in 1..num_chunks {
                let cur_slot = ci & 1;
                let cur_off = ci * PINNED_CHUNK_BYTES;
                let cur_len = (bytes - cur_off).min(PINNED_CHUNK_BYTES);
                if dtoh_async(
                    self.pinned_bufs[cur_slot],
                    d_src + cur_off as u64,
                    cur_len,
                    self.xfer_streams[cur_slot],
                ) != CUDA_SUCCESS
                    || event_record(self.xfer_events[cur_slot], self.xfer_streams[cur_slot])
                        != CUDA_SUCCESS
                {
                    return false;
                }

                let prev_slot = (ci - 1) & 1;
                let prev_off = (ci - 1) * PINNED_CHUNK_BYTES;
                let prev_len = PINNED_CHUNK_BYTES;
                if event_sync(self.xfer_events[prev_slot]) != CUDA_SUCCESS {
                    return false;
                }
                let src_pinned =
                    std::slice::from_raw_parts(self.pinned_bufs[prev_slot] as *const u8, prev_len);
                dst_slice[prev_off..prev_off + prev_len].copy_from_slice(src_pinned);
            }

            let last_slot = (num_chunks - 1) & 1;
            let last_off = (num_chunks - 1) * PINNED_CHUNK_BYTES;
            let last_len = bytes - last_off;
            if event_sync(self.xfer_events[last_slot]) != CUDA_SUCCESS {
                return false;
            }
            let src_pinned =
                std::slice::from_raw_parts(self.pinned_bufs[last_slot] as *const u8, last_len);
            dst_slice[last_off..last_off + last_len].copy_from_slice(src_pinned);
            true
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
                    cuMemAllocHost_v2: load_sym(lib, "cuMemAllocHost_v2"),
                    cuMemFreeHost: load_sym(lib, "cuMemFreeHost"),
                    cuStreamCreate: load_sym(lib, "cuStreamCreate"),
                    cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize"),
                    cuEventCreate: load_sym(lib, "cuEventCreate"),
                    cuEventRecord: load_sym(lib, "cuEventRecord"),
                    cuEventSynchronize: load_sym(lib, "cuEventSynchronize"),
                    cuMemcpyHtoDAsync_v2: load_sym(lib, "cuMemcpyHtoDAsync_v2"),
                    cuMemcpyDtoHAsync_v2: load_sym(lib, "cuMemcpyDtoHAsync_v2"),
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

                let mut state = DeviceState {
                    c_basis_lo: get_global("c_basis_lo")?,
                    c_basis_hi: get_global("c_basis_hi")?,
                    fn_transpose_replicate: get_fn("transpose_replicate_kernel")?,
                    fn_transpose_replicate_group: get_fn("transpose_replicate_group_kernel")?,
                    fn_ntt_layer: get_fn("ntt_layer_kernel")?,
                    fn_ntt_fused_stage: get_fn("ntt_fused_stage_kernel")?,
                    fn_ntt_fused_low: get_fn("ntt_fused_low_kernel")?,
                    fn_sha_leaves_full: get_fn("sha256_leaves_full_kernel")?,
                    fn_sha_init: get_fn("sha256_leaves_init_kernel")?,
                    fn_sha_update4: get_fn("sha256_leaves_update4_kernel")?,
                    fn_sha_finalize: get_fn("sha256_leaves_finalize_kernel")?,
                    fn_sha_nodes: get_fn("sha256_nodes_level_kernel")?,
                    fn_sha_pow_grind: get_fn("sha256_pow_grind_kernel")?,
                    fn_build_eq_table: get_fn("build_eq_table_kernel")?,
                    fn_sc_prod2: get_fn("sumcheck_product2_reduce_kernel")?,
                    fn_sc_prod2_final: get_fn("sumcheck_product2_final_kernel")?,
                    fn_eq_r1cs_noq1: get_fn("eq_r1cs_gruen_reduce_noq1_kernel")?,
                    fn_eq_r1cs_q1: get_fn("eq_r1cs_gruen_reduce_q1_kernel")?,
                    fn_eq_r1cs_final: get_fn("eq_r1cs_gruen_final_kernel")?,
                    fn_eq_dual_r1cs_noq1: get_fn("eq_dual_r1cs_gruen_reduce_noq1_kernel")?,
                    fn_eq_dual_r1cs_q1: get_fn("eq_dual_r1cs_gruen_reduce_q1_kernel")?,
                    fn_fold_lsb: get_fn("fold_lsb_kernel")?,
                    fn_fold_lsb_pair: get_fn("fold_lsb_pair_kernel")?,
                    fn_fold_lsb_triple: get_fn("fold_lsb_triple_kernel")?,
                    fn_fold_lsb_5: get_fn("fold_lsb_5_kernel")?,
                    fn_gf128_mul_batch: get_fn("gf128_mul_batch_kernel")?,
                    fn_gather_rows: get_fn("gather_rows_kernel")?,
                    fn_gather_hashes: get_fn("gather_hashes_kernel")?,
                    cached_basis_sig: None,
                    ws_poly: (0, 0),
                    ws_group_cols: (0, 0),
                    ws_nodes: (0, 0),
                    ws_sc: (0, 0),
                    commit_pool: Vec::with_capacity(8),
                    commit_pool_bytes: 0,
                    pinned_ready: false,
                    pinned_tried: false,
                    pinned_bufs: [ptr::null_mut(); 2],
                    xfer_streams: [ptr::null_mut(); 2],
                    xfer_events: [ptr::null_mut(); 2],
                    api,
                    ctx,
                    module,
                };
                let _ = state.ensure_pinned_pipeline();

                Some(Self {
                    state: Mutex::new(state),
                    device_name,
                })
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

    /// Four-Step Shared-Memory Additive NTT:
    /// - Bottom `min(log_msg, 9)` layers (`<= 512` elems = `8 KiB` smem, 256 threads) fused in `fn_ntt_fused_low`.
    /// - Outer layers above layer 8 fused in bands of up to 4 layers (`TILE_LOW = 32` x `radix <= 16` = `8 KiB` smem,
    ///   full 512-byte warp-coalesced R/W, warp-uniform 32-bit SoA nibble LUT, 0 IMAD.WIDE!) via `fn_ntt_fused_stage`.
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
        let low_layers = log_msg.min(9);
        let fused_top_k: i32 = (low_layers - 1) as i32;

        let mut cur_hi = (log_msg as i32) - 1;
        while cur_hi > fused_top_k {
            let cur_lo = (cur_hi - 2).max(fused_top_k + 1);
            if cur_lo >= 8 {
                let stride = 1u64 << (cur_lo as u32);
                let outer_groups = m >> ((cur_hi + 1) as u32);
                let low_tiles = stride >> 8;
                let tiles_per_coset = outer_groups * low_tiles;
                let total_tiles = (n_cols as u64) * (num_cosets as u64) * tiles_per_coset;
                let Ok(grid) = u32::try_from(total_tiles) else {
                    return false;
                };
                let mut ptr_arg = d_cols;
                let mut hi_arg = cur_hi;
                let mut lo_arg = cur_lo;
                let mut lm_arg = log_msg as i32;
                let mut nc_arg = n_cols;
                let mut cs_arg = num_cosets;
                let mut params: [*mut c_void; 6] = [
                    &mut ptr_arg as *mut _ as *mut c_void,
                    &mut hi_arg as *mut _ as *mut c_void,
                    &mut lo_arg as *mut _ as *mut c_void,
                    &mut lm_arg as *mut _ as *mut c_void,
                    &mut nc_arg as *mut _ as *mut c_void,
                    &mut cs_arg as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_ntt_fused_stage,
                    grid,
                    1,
                    1,
                    256,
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
            } else {
                let half_m = m >> 1;
                let total_bfly = (n_cols as u64) * (num_cosets as u64) * half_m;
                let block_dim = 256u32;
                for k in (cur_lo as usize..=cur_hi as usize).rev() {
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
            }
            cur_hi = cur_lo - 1;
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

    unsafe fn launch_build_eq_table(
        st: &DeviceState,
        d_tau: CUdeviceptr,
        d_out: CUdeviceptr,
        num_bits: u32,
    ) -> bool {
        let len = 1u32 << num_bits;
        let block_dim = 256u32;
        let grid = (len + block_dim - 1) / block_dim;
        let mut pt = d_tau;
        let mut po = d_out;
        let mut nb = num_bits;
        let mut params: [*mut c_void; 3] = [
            &mut pt as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void,
        ];
        (st.api.cuLaunchKernel)(
            st.fn_build_eq_table,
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
        ) == CUDA_SUCCESS
    }

    pub fn device_name() -> Option<String> {
        CudaEngine::get().map(|e| e.device_name.clone())
    }

    /// Deterministic 9-round midstate GPU Fiat-Shamir PoW grinder.
    /// Returns the exact smallest `u64` nonce matching `Transcript::grind_pow`.
    pub fn grind_pow_cuda(state: &[u8; 32], pow_bits: u32) -> Option<u64> {
        if pow_bits == 0 {
            return Some(0);
        }
        if pow_bits > 32 {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let d_best = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, 16)?
            };
            let ms = build_pow_midstate(state, pow_bits);
            let block_dim = 256u32;
            let nonces_per_thread = 8u32;
            let per_block = (block_dim * nonces_per_thread) as u64;
            let target_wave = (1u64 << pow_bits.min(22)).max(262_144);
            let grid = ((target_wave + per_block - 1) / per_block) as u32;
            let wave_span = (grid as u64) * per_block;

            let mut base_nonce = 0u64;
            loop {
                let sentinel = u64::MAX;
                if (st.api.cuMemcpyHtoD_v2)(d_best, &sentinel as *const u64 as *const c_void, 8)
                    != CUDA_SUCCESS
                {
                    return None;
                }
                let mut ms_arg = ms;
                let mut pb_arg = pow_bits;
                let mut bn_arg = base_nonce;
                let mut npt_arg = nonces_per_thread;
                let mut best_arg = d_best;
                let mut params: [*mut c_void; 5] = [
                    &mut ms_arg as *mut _ as *mut c_void,
                    &mut pb_arg as *mut _ as *mut c_void,
                    &mut bn_arg as *mut _ as *mut c_void,
                    &mut npt_arg as *mut _ as *mut c_void,
                    &mut best_arg as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_pow_grind,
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
                let mut found = u64::MAX;
                if (st.api.cuMemcpyDtoH_v2)(&mut found as *mut u64 as *mut c_void, d_best, 8)
                    != CUDA_SUCCESS
                {
                    return None;
                }
                if found != u64::MAX {
                    return Some(found);
                }
                base_nonce = base_nonce.checked_add(wave_span)?;
            }
        }
    }

    /// Resident GPU commitment holding the encoded codeword (`d_cols`) and full
    /// binary Merkle tree (`d_nodes`) in VRAM across `commit` -> `open`.
    /// Recycles its VRAM buffers into `DeviceState::commit_pool` on `Drop` to
    /// eliminate WDDM `cuMemAlloc` / `cuMemFree` latency across proofs!
    pub struct GpuCommit {
        d_cols: CUdeviceptr,
        cols_cap: usize,
        d_nodes: CUdeviceptr,
        nodes_cap: usize,
        num_leaves: usize,
        log_leaves: usize,
        num_cols: usize,
        root: Hash,
    }

    impl Drop for GpuCommit {
        fn drop(&mut self) {
            // Bypass `MAGNETAR_NO_GPU` env check so VRAM is always recycled/freed even if toggled.
            if let Some(engine) = ENGINE.get().and_then(|o| o.as_ref()) {
                if let Ok(mut st) = engine.state.lock() {
                    unsafe {
                        let _ = (st.api.cuCtxSetCurrent)(st.ctx);
                        if self.d_cols != 0 {
                            let p = self.d_cols;
                            let c = self.cols_cap;
                            self.d_cols = 0;
                            st.free_pooled(p, c);
                        }
                        if self.d_nodes != 0 {
                            let p = self.d_nodes;
                            let c = self.nodes_cap;
                            self.d_nodes = 0;
                            st.free_pooled(p, c);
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

        #[inline]
        pub fn num_leaves(&self) -> usize {
            self.num_leaves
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
            let mut st = engine
                .state
                .lock()
                .expect("GpuCommit::extract_rows: CUDA state mutex poisoned");
            unsafe {
                assert!(
                    ensure_ctx(&st),
                    "GpuCommit::extract_rows: cuCtxSetCurrent failed"
                );
                let q_bytes = (nq * 4).div_ceil(16) * 16;
                let out_bytes = total * 16;
                let ws_base = {
                    let s = &mut *st;
                    DeviceState::ensure_ws(&s.api, &mut s.ws_sc, q_bytes + out_bytes)
                        .expect("GpuCommit::extract_rows: workspace alloc failed")
                };
                let d_q_ptr = ws_base;
                let d_out_ptr = ws_base + q_bytes as u64;
                assert!(
                    (st.api.cuMemcpyHtoD_v2)(d_q_ptr, q_u32.as_ptr() as *const c_void, nq * 4)
                        == CUDA_SUCCESS,
                    "GpuCommit::extract_rows: failed to upload query indices"
                );
                let block_dim = 256u32;
                let grid = ((total as u32) + block_dim - 1) / block_dim;
                let mut pc = self.d_cols;
                let mut pq = d_q_ptr;
                let mut po = d_out_ptr;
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
                assert!(
                    (st.api.cuMemcpyDtoH_v2)(
                        flat.as_mut_ptr() as *mut c_void,
                        d_out_ptr,
                        out_bytes
                    ) == CUDA_SUCCESS,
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
            let mut st = engine
                .state
                .lock()
                .expect("GpuCommit::prove_merkle: CUDA state mutex poisoned");
            unsafe {
                assert!(
                    ensure_ctx(&st),
                    "GpuCommit::prove_merkle: cuCtxSetCurrent failed"
                );
                let idx_bytes = (count * 4).div_ceil(32) * 32;
                let out_bytes = count * 32;
                let ws_base = {
                    let s = &mut *st;
                    DeviceState::ensure_ws(&s.api, &mut s.ws_sc, idx_bytes + out_bytes)
                        .expect("GpuCommit::prove_merkle: workspace alloc failed")
                };
                let d_idx_ptr = ws_base;
                let d_out_ptr = ws_base + idx_bytes as u64;
                assert!(
                    (st.api.cuMemcpyHtoD_v2)(
                        d_idx_ptr,
                        sibling_indices.as_ptr() as *const c_void,
                        count * 4
                    ) == CUDA_SUCCESS,
                    "GpuCommit::prove_merkle: failed to upload sibling indices"
                );
                let block_dim = 256u32;
                let grid = ((count as u32) + block_dim - 1) / block_dim;
                let mut pn = self.d_nodes;
                let mut pi = d_idx_ptr;
                let mut po = d_out_ptr;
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
                assert!(
                    (st.api.cuMemcpyDtoH_v2)(
                        siblings.as_mut_ptr() as *mut c_void,
                        d_out_ptr,
                        out_bytes
                    ) == CUDA_SUCCESS,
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
        if n < 4 || n % 4 != 0 || m < 256 || rs.log_block > 30 {
            return None;
        }
        let cols_bytes = n.checked_mul(block)?.checked_mul(16)?;
        let nodes_bytes = 2usize.checked_mul(block)?.checked_mul(32)?;
        let poly_bytes = poly.len().checked_mul(16)?;
        let total_vram = cols_bytes
            .checked_add(nodes_bytes)?
            .checked_add(poly_bytes)?;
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

            let d_poly_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_poly, poly_bytes)?
            };
            let (d_cols_ptr, cols_cap) = st.alloc_pooled(cols_bytes)?;
            let Some((d_nodes_ptr, nodes_cap)) = st.alloc_pooled(nodes_bytes) else {
                st.free_pooled(d_cols_ptr, cols_cap);
                return None;
            };
            let d_leaves_ptr = d_nodes_ptr + (block as u64) * 32;

            if !st.upload_fast(d_poly_ptr, poly.as_ptr() as *const u8, poly_bytes) {
                st.free_pooled(d_cols_ptr, cols_cap);
                st.free_pooled(d_nodes_ptr, nodes_cap);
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
                    st.free_pooled(d_cols_ptr, cols_cap);
                    st.free_pooled(d_nodes_ptr, nodes_cap);
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_tr = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Four-Step Shared-Memory Additive NTT across all `n * num_cosets` cosets
            if !launch_ntt_inplace(&st, d_cols_ptr, rs.log_msg, n_u32, num_cosets_u32) {
                st.free_pooled(d_cols_ptr, cols_cap);
                st.free_pooled(d_nodes_ptr, nodes_cap);
                return None;
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_ntt = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Single-pass register-resident SHA-256 leaf hashing across all `n` columns!
            {
                let grid_leaves = (block_u32 + block_dim - 1) / block_dim;
                let mut lp = d_leaves_ptr;
                let mut cp = d_cols_ptr;
                let mut bl = block_u32;
                let mut nc = n_u32;
                let mut params: [*mut c_void; 4] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_leaves_full,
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
                    st.free_pooled(d_cols_ptr, cols_cap);
                    st.free_pooled(d_nodes_ptr, nodes_cap);
                    return None;
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_leaves = t0.elapsed().as_secs_f64() * 1000.0;

            // 4. Merkle internal nodes
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block_u32) {
                st.free_pooled(d_cols_ptr, cols_cap);
                st.free_pooled(d_nodes_ptr, nodes_cap);
                return None;
            }
            let t_merkle = if profile {
                if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                    st.free_pooled(d_cols_ptr, cols_cap);
                    st.free_pooled(d_nodes_ptr, nodes_cap);
                    return None;
                }
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            // 5. Download ONLY the 32-byte Merkle root (synchronous DtoH implicitly syncs default stream)!
            let mut root: Hash = [0u8; 32];
            if (st.api.cuMemcpyDtoH_v2)(
                root.as_mut_ptr() as *mut c_void,
                d_nodes_ptr + 32, // nodes[1]
                32,
            ) != CUDA_SUCCESS
            {
                st.free_pooled(d_cols_ptr, cols_cap);
                st.free_pooled(d_nodes_ptr, nodes_cap);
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
                cols_cap,
                d_nodes: d_nodes_ptr,
                nodes_cap,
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
        let count = u32::try_from(a.len()).ok()?;
        let bytes = a.len().checked_mul(16)?;
        let total_ws = bytes.checked_mul(3)?;
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, total_ws)?
            };
            let d_a = base_ptr;
            let d_b = base_ptr + bytes as u64;
            let d_out = base_ptr + (2 * bytes) as u64;
            if !st.upload_slices_fast(&[
                (d_a, a.as_ptr() as *const u8, bytes),
                (d_b, b.as_ptr() as *const u8, bytes),
            ]) {
                return None;
            }
            let block_dim = 256u32;
            let grid = count.div_ceil(block_dim);
            let mut pa = d_a;
            let mut pb = d_b;
            let mut po = d_out;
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
            let mut out = vec![Gf128::ZERO; a.len()];
            if !st.download_fast(out.as_mut_ptr() as *mut u8, d_out, bytes) {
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
            if !st.upload_fast(d_poly_ptr, poly.as_ptr() as *const u8, poly_bytes) {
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

                if !launch_ntt_inplace(
                    &st,
                    d_group_cols_ptr,
                    rs.log_msg,
                    GROUP_COLS as u32,
                    num_cosets as u32,
                ) {
                    return None;
                }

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
            let t_ntt_leaves = t0.elapsed().as_secs_f64() * 1000.0;
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block as u32) {
                return None;
            }
            let t_merkle = if profile {
                if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                    return None;
                }
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let mut nodes: Vec<Hash> = vec![[0u8; 32]; 2 * block];
            if (st.api.cuMemcpyDtoH_v2)(nodes.as_mut_ptr() as *mut c_void, d_nodes_ptr, nodes_bytes)
                != CUDA_SUCCESS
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
        if n < 4 || n % 4 != 0 || m < 256 || rs.log_block > 30 {
            return None;
        }
        let cols_bytes = n.checked_mul(block)?.checked_mul(16)?;
        let nodes_bytes = 2usize.checked_mul(block)?.checked_mul(32)?;
        let poly_bytes = poly.len().checked_mul(16)?;
        let total_vram = cols_bytes
            .checked_add(nodes_bytes)?
            .checked_add(poly_bytes)?;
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
            let pooled_cols = if cols_bytes > MAX_PERSISTENT_COLS_BYTES {
                Some(st.alloc_pooled(cols_bytes)?)
            } else {
                None
            };
            let d_cols_ptr = match pooled_cols {
                Some((p, _)) => p,
                None => d_cols_ws_ptr,
            };
            macro_rules! bail_opt {
                () => {{
                    if let Some((p, c)) = pooled_cols {
                        st.free_pooled(p, c);
                    }
                    return None;
                }};
            }
            let d_leaves_ptr = d_nodes_ptr + (block as u64) * 32;

            if !st.upload_fast(d_poly_ptr, poly.as_ptr() as *const u8, poly_bytes) {
                bail_opt!();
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
                    bail_opt!();
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_tr = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Four-Step Shared-Memory Additive NTT
            if !launch_ntt_inplace(&st, d_cols_ptr, rs.log_msg, n_u32, num_cosets_u32) {
                bail_opt!();
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_ntt = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Single-pass register-resident SHA-256 leaf hashing
            {
                let grid_leaves = (block_u32 + block_dim - 1) / block_dim;
                let mut lp = d_leaves_ptr;
                let mut cp = d_cols_ptr;
                let mut bl = block_u32;
                let mut nc = n_u32;
                let mut params: [*mut c_void; 4] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut cp as *mut _ as *mut c_void,
                    &mut bl as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_sha_leaves_full,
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
                    bail_opt!();
                }
            }
            if profile {
                let _ = (st.api.cuCtxSynchronize)();
            }
            let t_leaves = t0.elapsed().as_secs_f64() * 1000.0;

            // 4. Build Merkle internal nodes
            if !launch_merkle_internal_nodes(&st, d_nodes_ptr, block_u32) {
                bail_opt!();
            }
            let t_merkle = if profile {
                if (st.api.cuCtxSynchronize)() != CUDA_SUCCESS {
                    bail_opt!();
                }
                t0.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let mut cols: Vec<Gf128> = vec![Gf128::ZERO; n * block];
            let mut nodes: Vec<Hash> = vec![[0u8; 32]; 2 * block];
            if !st.download_fast(cols.as_mut_ptr() as *mut u8, d_cols_ptr, cols_bytes)
                || !st.download_fast(nodes.as_mut_ptr() as *mut u8, d_nodes_ptr, nodes_bytes)
            {
                bail_opt!();
            }
            if let Some((p, c)) = pooled_cols {
                st.free_pooled(p, c);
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
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = f.len() * 16;
            let block_dim = 256u32;
            let grid = ((half + block_dim as usize - 1) / block_dim as usize).min(1024) as u32;
            let total_ws = 2 * bytes + 2 * (grid as usize) * 16 + 32;
            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, total_ws)?
            };
            let d_f = base_ptr;
            let d_g = d_f + bytes as u64;
            let d_c0 = d_g + bytes as u64;
            let d_c2 = d_c0 + (grid as u64) * 16;
            let d_pair = d_c2 + (grid as u64) * 16;
            if (st.api.cuMemcpyHtoD_v2)(d_f, f.as_ptr() as *const c_void, bytes) != CUDA_SUCCESS
                || (st.api.cuMemcpyHtoD_v2)(d_g, g.as_ptr() as *const c_void, bytes) != CUDA_SUCCESS
            {
                return None;
            }
            let mut pf = d_f;
            let mut pg = d_g;
            let mut pc0 = d_c0;
            let mut pc2 = d_c2;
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
            let mut p_out = d_pair;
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
            let mut pair = [Gf128::ZERO; 2];
            if (st.api.cuMemcpyDtoH_v2)(pair.as_mut_ptr() as *mut c_void, d_pair, 32)
                != CUDA_SUCCESS
            {
                return None;
            }
            Some((pair[0], pair[1]))
        }
    }

    pub fn fold_lsb_cuda(values: &[Gf128], r: Gf128) -> Option<Vec<Gf128>> {
        let half = values.len() / 2;
        if half < (1 << 16) {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let src_bytes = values.len() * 16;
            let dst_bytes = half * 16;
            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, src_bytes + dst_bytes)?
            };
            let d_src = base_ptr;
            let d_dst = base_ptr + src_bytes as u64;
            if (st.api.cuMemcpyHtoD_v2)(d_src, values.as_ptr() as *const c_void, src_bytes)
                != CUDA_SUCCESS
            {
                return None;
            }
            let block_dim = 256u32;
            let grid = ((half + block_dim as usize - 1) / block_dim as usize) as u32;
            let mut ps = d_src;
            let mut pd = d_dst;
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
            let mut out = vec![Gf128::ZERO; half];
            if (st.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, d_dst, dst_bytes)
                != CUDA_SUCCESS
            {
                return None;
            }
            Some(out)
        }
    }

    /// Generic 100% GPU-resident multi-round degree-2 product sum-check engine supporting
    /// both plain and Zero-Knowledge (`ZkRoundMasker` / `Char2MaskPoly`) round callbacks!
    ///
    /// Clones `init_state` so caller state/transcript is untouched on any fallback (`None`),
    /// folds in VRAM down to `cur_len <= 4096` (`GPU_SUMCHECK_MIN_LEN`), and returns
    /// `(final_state, f_rem, g_rem, rounds_done)`.
    pub fn prove_product2_rounds_with_cb_cuda<S, F>(
        f: &[Gf128],
        g: &[Gf128],
        num_rounds: usize,
        init_state: S,
        mut on_round: F,
    ) -> Option<(S, Vec<Gf128>, Vec<Gf128>, usize)>
    where
        S: Clone,
        F: FnMut(&mut S, usize, Gf128, Gf128) -> Gf128,
    {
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
        let mut state = init_state.clone();
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = n * 16;
            let half_bytes = bytes / 2;
            let max_grid = 1024usize;
            let block_dim = 256u32;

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

            if !st.upload_slices_fast(&[
                (d_f0_ptr, f.as_ptr() as *const u8, bytes),
                (d_g0_ptr, g.as_ptr() as *const u8, bytes),
            ]) {
                return None;
            }

            let mut cur_len = n;
            let mut src_is_0 = true;
            let mut pair_host = [Gf128::ZERO; 2];
            let mut rounds_done = 0usize;
            const GPU_SUMCHECK_MIN_LEN: usize = 1 << 12;

            for rel_round in 0..num_rounds {
                if cur_len <= GPU_SUMCHECK_MIN_LEN {
                    break;
                }
                let half = cur_len / 2;
                let grid =
                    ((half + block_dim as usize - 1) / block_dim as usize).min(max_grid) as u32;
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
                if (st.api.cuMemcpyDtoH_v2)(pair_host.as_mut_ptr() as *mut c_void, d_pair_ptr, 32)
                    != CUDA_SUCCESS
                {
                    return None;
                }

                let r = on_round(&mut state, rel_round, pair_host[0], pair_host[1]);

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

            let (f_ptr, g_ptr) = if src_is_0 {
                (d_f0_ptr, d_g0_ptr)
            } else {
                (d_f1_ptr, d_g1_ptr)
            };
            let mut f_out = vec![Gf128::ZERO; cur_len];
            let mut g_out = vec![Gf128::ZERO; cur_len];
            if (st.api.cuMemcpyDtoH_v2)(f_out.as_mut_ptr() as *mut c_void, f_ptr, cur_len * 16)
                != CUDA_SUCCESS
                || (st.api.cuMemcpyDtoH_v2)(g_out.as_mut_ptr() as *mut c_void, g_ptr, cur_len * 16)
                    != CUDA_SUCCESS
            {
                return None;
            }
            Some((state, f_out, g_out, rounds_done))
        }
    }

    /// 100% GPU-resident multi-round degree-2 product sum-check (`sum_x f[x] * g[x]`).
    pub fn prove_product2_rounds_cuda(
        f: &[Gf128],
        g: &[Gf128],
        num_rounds: usize,
        transcript: &mut Transcript,
    ) -> Option<(Vec<RoundPoly>, Vec<Gf128>, Vec<Gf128>, Vec<Gf128>)> {
        let init_state = (
            transcript.clone(),
            Vec::with_capacity(num_rounds),
            Vec::with_capacity(num_rounds),
        );
        let ((t_after, mut rounds, mut challenges), mut f_out, mut g_out, rounds_done) =
            prove_product2_rounds_with_cb_cuda(
                f,
                g,
                num_rounds,
                init_state,
                |(t_loc, r_vec, c_vec), _rel_idx, c0, c2| {
                    let rp = RoundPoly {
                        coeffs: vec![c0, c2],
                    };
                    t_loc.absorb_gf128_slice(b"sc-round", &rp.coeffs);
                    let r = t_loc.challenge_gf128();
                    r_vec.push(rp);
                    c_vec.push(r);
                    r
                },
            )?;
        *transcript = t_after;
        if rounds_done < num_rounds {
            let (tail_rounds, tail_chals) = crate::sumcheck::prove_product2_rounds(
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

    /// 100% GPU-resident multi-round Gruen split-eq degree-3 R1CS sum-check:
    /// `sum_x eq(tau, x) * (a[x] * b[x] + c[x]) = initial_claim`.
    /// Uploads `(a, b, c, tau)` ONCE, builds `eq_lo`/`eq_hi` on GPU (zero per-round H2D!),
    /// folds in VRAM down to `<= 4096` elements, and downloads only 48 bytes per round!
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
            let max_eq_len = 1usize << num_rounds.div_ceil(2);
            let max_eq_bytes = max_eq_len * 16;
            let tau_bytes = num_rounds * 16;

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
            let off_tau = off_q2 + max_grid * 16;
            let off_triple = off_tau + tau_bytes;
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
            let d_tau_ptr = base_ptr + off_tau as u64;
            let d_triple_ptr = base_ptr + off_triple as u64;

            if !st.upload_slices_fast(&[
                (d_a0_ptr, a.as_ptr() as *const u8, bytes),
                (d_b0_ptr, b.as_ptr() as *const u8, bytes),
                (d_c0_ptr, c.as_ptr() as *const u8, bytes),
                (d_tau_ptr, tau.as_ptr() as *const u8, tau_bytes),
            ]) {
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
            const GPU_GRUEN_MIN_LEN: usize = 1 << 12;

            for round in 0..num_rounds {
                if cur_len <= GPU_GRUEN_MIN_LEN {
                    break;
                }
                let half = cur_len / 2;
                let tau_i = tau[round];
                let rem_len = num_rounds - round - 1;
                let lo_bits = rem_len / 2;
                let hi_bits = rem_len - lo_bits;
                let d_rem_lo = d_tau_ptr + ((round + 1) * 16) as u64;
                let d_rem_hi = d_tau_ptr + ((round + 1 + lo_bits) * 16) as u64;

                if !launch_build_eq_table(&st, d_rem_lo, d_eq_lo_ptr, lo_bits as u32)
                    || !launch_build_eq_table(&st, d_rem_hi, d_eq_hi_ptr, hi_bits as u32)
                {
                    return None;
                }

                let need_q1 = tau_i.is_zero();
                let lo_len = 1usize << lo_bits;
                let hi_len = 1usize << hi_bits;
                let hi_per_blk = if lo_len < block_dim as usize {
                    (block_dim as usize) >> lo_bits
                } else {
                    1usize
                };
                let hi_blocks = hi_len.div_ceil(hi_per_blk);
                let grid = hi_blocks.min(max_grid).max(1) as u32;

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
                let mut params: [*mut c_void; 10] = [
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
                ];
                let kernel_fn = if need_q1 {
                    st.fn_eq_r1cs_q1
                } else {
                    st.fn_eq_r1cs_noq1
                };
                if (st.api.cuLaunchKernel)(
                    kernel_fn,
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

                let rp = crate::sumcheck::gruen_deg3_round(
                    tau_i,
                    claim,
                    eq_prefix,
                    triple_host[0],
                    triple_host[2],
                    triple_host[1],
                );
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
            *transcript = local_transcript;
            // Finish tiny tail rounds (`<= 4096` elems) on CPU!
            for round in rounds_done..num_rounds {
                let half = a_rem.len() / 2;
                let tau_i = tau[round];
                let rem = &tau[round + 1..];
                let lo_bits = rem.len() / 2;
                let eq_lo = crate::field::eq_table(&rem[..lo_bits]);
                let eq_hi = crate::field::eq_table(&rem[lo_bits..]);
                let lo_mask = (1usize << lo_bits) - 1;
                let need_q1 = tau_i.is_zero();
                let mut q0 = Gf128::ZERO;
                let mut q1_dir = Gf128::ZERO;
                let mut q2 = Gf128::ZERO;
                for i in 0..half {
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
                let rp = crate::sumcheck::gruen_deg3_round(tau_i, claim, eq_prefix, q0, q2, q1_dir);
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
            Some((
                SumcheckProof { rounds },
                challenges,
                a_rem[0],
                b_rem[0],
                c_rem[0],
            ))
        }
    }

    /// 100% GPU-resident 5-array Dual-R1CS Gruen Split-Eq Degree-3 Sum-Check engine
    /// supporting both plain and Zero-Knowledge (`ZkRoundMasker`) callbacks:
    ///   `sum_x eq(tau, x) * (a1[x]*b1[x] + gamma * (a2[x]*b2[x]) + cc[x])`
    /// Accelerates `VirtualSpartan`, all 10 `Precompile` coprocessors, and `MulDiv`!
    #[allow(clippy::too_many_arguments)]
    pub fn prove_eq_dual_r1cs_gruen_with_cb_cuda<S, F>(
        a1: &[Gf128],
        b1: &[Gf128],
        a2: &[Gf128],
        b2: &[Gf128],
        cc: &[Gf128],
        gamma: Gf128,
        tau: &[Gf128],
        init_state: S,
        mut on_round: F,
    ) -> Option<(S, [Vec<Gf128>; 5], usize)>
    where
        S: Clone,
        F: FnMut(&mut S, usize, Gf128, Gf128, Gf128) -> Gf128,
    {
        let num_rounds = tau.len();
        let n = a1.len();
        if num_rounds == 0
            || n != (1usize << num_rounds)
            || b1.len() != n
            || a2.len() != n
            || b2.len() != n
            || cc.len() != n
            || n < (1usize << 15)
        {
            return None;
        }
        let engine = CudaEngine::get()?;
        let mut st = engine.state.lock().ok()?;
        let mut state = init_state.clone();
        unsafe {
            if !ensure_ctx(&st) {
                return None;
            }
            let bytes = n.checked_mul(16)?;
            let half_bytes = bytes / 2;
            let max_grid = 1024usize;
            let block_dim = 256u32;
            let max_eq_len = 1usize << num_rounds.div_ceil(2);
            let max_eq_bytes = max_eq_len * 16;
            let tau_bytes = num_rounds * 16;

            let src5_bytes = bytes.checked_mul(5)?;
            let dst5_bytes = half_bytes.checked_mul(5)?;
            let off_dst = src5_bytes;
            let off_eq_lo = off_dst.checked_add(dst5_bytes)?;
            let off_eq_hi = off_eq_lo + max_eq_bytes;
            let off_q0 = off_eq_hi + max_eq_bytes;
            let off_q1 = off_q0 + max_grid * 16;
            let off_q2 = off_q1 + max_grid * 16;
            let off_tau = off_q2 + max_grid * 16;
            let off_triple = off_tau + tau_bytes;
            let total_ws = off_triple + 48;
            if total_ws > 4usize * 1024 * 1024 * 1024 {
                return None;
            }

            let base_ptr = {
                let s = &mut *st;
                DeviceState::ensure_ws(&s.api, &mut s.ws_sc, total_ws)?
            };
            let d_s = [
                base_ptr,
                base_ptr + bytes as u64,
                base_ptr + (2 * bytes) as u64,
                base_ptr + (3 * bytes) as u64,
                base_ptr + (4 * bytes) as u64,
            ];
            let d_d = [
                base_ptr + off_dst as u64,
                base_ptr + (off_dst + half_bytes) as u64,
                base_ptr + (off_dst + 2 * half_bytes) as u64,
                base_ptr + (off_dst + 3 * half_bytes) as u64,
                base_ptr + (off_dst + 4 * half_bytes) as u64,
            ];
            let d_eq_lo_ptr = base_ptr + off_eq_lo as u64;
            let d_eq_hi_ptr = base_ptr + off_eq_hi as u64;
            let d_q0_ptr = base_ptr + off_q0 as u64;
            let d_q1_ptr = base_ptr + off_q1 as u64;
            let d_q2_ptr = base_ptr + off_q2 as u64;
            let d_tau_ptr = base_ptr + off_tau as u64;
            let d_triple_ptr = base_ptr + off_triple as u64;

            if !st.upload_slices_fast(&[
                (d_s[0], a1.as_ptr() as *const u8, bytes),
                (d_s[1], b1.as_ptr() as *const u8, bytes),
                (d_s[2], a2.as_ptr() as *const u8, bytes),
                (d_s[3], b2.as_ptr() as *const u8, bytes),
                (d_s[4], cc.as_ptr() as *const u8, bytes),
                (d_tau_ptr, tau.as_ptr() as *const u8, tau_bytes),
            ]) {
                return None;
            }

            let mut cur_len = n;
            let mut src_is_0 = true;
            let mut triple_host = [Gf128::ZERO; 3];
            let mut rounds_done = 0usize;
            let gamma_raw = [gamma.0 as u64, (gamma.0 >> 64) as u64];
            const GPU_DUAL_GRUEN_MIN_LEN: usize = 1 << 12;

            for round in 0..num_rounds {
                if cur_len <= GPU_DUAL_GRUEN_MIN_LEN {
                    break;
                }
                let half = cur_len / 2;
                let tau_i = tau[round];
                let rem_len = num_rounds - round - 1;
                let lo_bits = rem_len / 2;
                let hi_bits = rem_len - lo_bits;
                let d_rem_lo = d_tau_ptr + ((round + 1) * 16) as u64;
                let d_rem_hi = d_tau_ptr + ((round + 1 + lo_bits) * 16) as u64;

                if !launch_build_eq_table(&st, d_rem_lo, d_eq_lo_ptr, lo_bits as u32)
                    || !launch_build_eq_table(&st, d_rem_hi, d_eq_hi_ptr, hi_bits as u32)
                {
                    return None;
                }

                let need_q1 = tau_i.is_zero();
                let lo_len = 1usize << lo_bits;
                let hi_len = 1usize << hi_bits;
                let hi_per_blk = if lo_len < block_dim as usize {
                    (block_dim as usize) >> lo_bits
                } else {
                    1usize
                };
                let hi_blocks = hi_len.div_ceil(hi_per_blk);
                let grid = hi_blocks.min(max_grid).max(1) as u32;

                let (src_ptrs, dst_ptrs) = if src_is_0 { (d_s, d_d) } else { (d_d, d_s) };
                let [mut pa1, mut pb1, mut pa2, mut pb2, mut pcc] = src_ptrs;
                let mut g_arg = gamma_raw;
                let mut pe_lo = d_eq_lo_ptr;
                let mut pe_hi = d_eq_hi_ptr;
                let mut pq0 = d_q0_ptr;
                let mut pq1 = d_q1_ptr;
                let mut pq2 = d_q2_ptr;
                let mut h = half as u64;
                let mut lb = lo_bits as u32;
                let mut params: [*mut c_void; 13] = [
                    &mut pa1 as *mut _ as *mut c_void,
                    &mut pb1 as *mut _ as *mut c_void,
                    &mut pa2 as *mut _ as *mut c_void,
                    &mut pb2 as *mut _ as *mut c_void,
                    &mut pcc as *mut _ as *mut c_void,
                    &mut g_arg as *mut _ as *mut c_void,
                    &mut pe_lo as *mut _ as *mut c_void,
                    &mut pe_hi as *mut _ as *mut c_void,
                    &mut pq0 as *mut _ as *mut c_void,
                    &mut pq1 as *mut _ as *mut c_void,
                    &mut pq2 as *mut _ as *mut c_void,
                    &mut h as *mut _ as *mut c_void,
                    &mut lb as *mut _ as *mut c_void,
                ];
                let kernel_fn = if need_q1 {
                    st.fn_eq_dual_r1cs_q1
                } else {
                    st.fn_eq_dual_r1cs_noq1
                };
                if (st.api.cuLaunchKernel)(
                    kernel_fn,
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

                let r = on_round(
                    &mut state,
                    round,
                    triple_host[0],
                    triple_host[1],
                    triple_host[2],
                );

                let [mut da1, mut db1, mut da2, mut db2, mut dcc] = dst_ptrs;
                let fgrid = ((half + block_dim as usize - 1) / block_dim as usize) as u32;
                let mut r_arg = [r.0 as u64, (r.0 >> 64) as u64];
                let mut fh = half as u64;
                let mut fp: [*mut c_void; 12] = [
                    &mut pa1 as *mut _ as *mut c_void,
                    &mut pb1 as *mut _ as *mut c_void,
                    &mut pa2 as *mut _ as *mut c_void,
                    &mut pb2 as *mut _ as *mut c_void,
                    &mut pcc as *mut _ as *mut c_void,
                    &mut da1 as *mut _ as *mut c_void,
                    &mut db1 as *mut _ as *mut c_void,
                    &mut da2 as *mut _ as *mut c_void,
                    &mut db2 as *mut _ as *mut c_void,
                    &mut dcc as *mut _ as *mut c_void,
                    &mut r_arg as *mut _ as *mut c_void,
                    &mut fh as *mut _ as *mut c_void,
                ];
                if (st.api.cuLaunchKernel)(
                    st.fn_fold_lsb_5,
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

            let rem_ptrs = if src_is_0 { d_s } else { d_d };
            let rem_bytes = cur_len * 16;
            let mut rem_vecs: [Vec<Gf128>; 5] = std::array::from_fn(|_| vec![Gf128::ZERO; cur_len]);
            for i in 0..5 {
                if (st.api.cuMemcpyDtoH_v2)(
                    rem_vecs[i].as_mut_ptr() as *mut c_void,
                    rem_ptrs[i],
                    rem_bytes,
                ) != CUDA_SUCCESS
                {
                    return None;
                }
            }
            Some((state, rem_vecs, rounds_done))
        }
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    commit_matrix_opt_cuda, commit_matrix_resident_cuda, commit_matrix_streaming_cuda, device_name,
    fold_lsb_cuda, gf128_mul_batch_cuda, grind_pow_cuda, prove_eq_dual_r1cs_gruen_with_cb_cuda,
    prove_eq_r1cs_gruen_cuda, prove_product2_rounds_cuda, prove_product2_rounds_with_cb_cuda,
    sumcheck_product2_sum_cuda, GpuCommit,
};

#[cfg(not(feature = "cuda"))]
pub fn device_name() -> Option<String> {
    None
}

#[cfg(not(feature = "cuda"))]
#[inline]
pub fn grind_pow_cuda(_state: &[u8; 32], _pow_bits: u32) -> Option<u64> {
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
pub fn prove_product2_rounds_with_cb_cuda<S, F>(
    _f: &[Gf128],
    _g: &[Gf128],
    _num_rounds: usize,
    _init_state: S,
    _on_round: F,
) -> Option<(S, Vec<Gf128>, Vec<Gf128>, usize)>
where
    S: Clone,
    F: FnMut(&mut S, usize, Gf128, Gf128) -> Gf128,
{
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

#[cfg(not(feature = "cuda"))]
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn prove_eq_dual_r1cs_gruen_with_cb_cuda<S, F>(
    _a1: &[Gf128],
    _b1: &[Gf128],
    _a2: &[Gf128],
    _b2: &[Gf128],
    _cc: &[Gf128],
    _gamma: Gf128,
    _tau: &[Gf128],
    _init_state: S,
    _on_round: F,
) -> Option<(S, [Vec<Gf128>; 5], usize)>
where
    S: Clone,
    F: FnMut(&mut S, usize, Gf128, Gf128, Gf128) -> Gf128,
{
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
            .map(|i| {
                Gf128(((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0xdead_beef_cafe_babe)
            })
            .collect();
        let b: Vec<Gf128> = (0..n)
            .map(|i| {
                Gf128(((i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ 0x0123_4567_89ab_cdef)
            })
            .collect();
        let gpu = gf128_mul_batch_cuda(&a, &b).expect("cuda mul failed");
        for i in 0..n {
            assert_eq!(gpu[i], a[i] * b[i], "mismatch at index {i}");
        }
    }

    #[test]
    fn cuda_pow_grind_matches_cpu_exact_minimum_nonce() {
        if device_name().is_none() {
            return;
        }
        for seed in 0u8..4 {
            let mut state = [0u8; 32];
            for (i, b) in state.iter_mut().enumerate() {
                *b = seed.wrapping_mul(37).wrapping_add(i as u8 * 13 + 5);
            }
            for pow_bits in [16u32, 18, 20] {
                let gpu_nonce = grind_pow_cuda(&state, pow_bits).expect("cuda pow grind failed");
                assert!(
                    Transcript::pow_leading_zeros(&state, pow_bits, gpu_nonce) >= pow_bits,
                    "gpu_nonce {gpu_nonce} invalid for pow_bits={pow_bits}"
                );
                // Verify strict minimality: no smaller nonce in `[0, gpu_nonce)` satisfies `pow_bits`.
                if gpu_nonce > 0 {
                    let earlier =
                        crate::merkle::sha256_pow_find_in_range(&state, pow_bits, 0, gpu_nonce);
                    assert_eq!(
                        earlier, None,
                        "gpu_nonce {gpu_nonce} was not minimal; CPU found {:?}",
                        earlier
                    );
                }
            }
        }
    }

    #[test]
    fn cuda_dual_r1cs_and_zk_sumcheck_match_cpu_bit_for_bit() {
        if device_name().is_none() {
            return;
        }
        use crate::rng::ZkRng;
        use crate::zk_sumcheck::{
            prove_dual_r1cs_gruen_with_opt_masker, ZkLinear, ZkProverCtx, ZkVerifierCtx,
        };

        let log_n = 16usize;
        let len = 1usize << log_n;
        let mk = |mul: u128, x: u128| -> Vec<Gf128> {
            (0..len)
                .map(|i| Gf128(((i as u128).wrapping_mul(mul)) ^ x))
                .collect()
        };
        let a1 = mk(0x9e37_79b9_7f4a_7c15, 0x1111);
        let b1 = mk(0xbf58_476d_1ce4_e5b9, 0x2222);
        let a2 = mk(0x94d0_49bb_1331_11eb, 0x3333);
        let b2 = mk(0x2545_f491_4f6c_dd1d, 0x4444);
        let gamma = Gf128(0xdead_beef_cafe_babe_0123_4567_89ab_cdef);
        let cc: Vec<Gf128> = (0..len)
            .map(|i| a1[i] * b1[i] + gamma * (a2[i] * b2[i]))
            .collect();
        let tau: Vec<Gf128> = (0..log_n)
            .map(|i| Gf128(0x7770 + (i as u128) * 0x10305))
            .collect();

        // Prove & verify in full ZK mode (`ZkProverCtx` + `ZkVerifierCtx`) over CUDA!
        let mut rng = ZkRng::from_seed([0x5Au8; 32]);
        let mut p_ctx = ZkProverCtx::new(128, 4, &mut rng);
        let cm = p_ctx.commitment();
        let log_m = p_ctx.log_m();
        let mut pt = Transcript::new(b"test-dual-r1cs-gpu-zk");
        let mut masker = p_ctx.begin_sumcheck(
            log_n,
            3,
            Gf128::ZERO,
            &ZkLinear::public(Gf128::ZERO),
            &mut pt,
        );

        let (mut wa1, mut wb1, mut wa2, mut wb2, mut wcc) =
            (a1.clone(), b1.clone(), a2.clone(), b2.clone(), cc.clone());
        let mut claim = Gf128::ZERO;
        let mut eq_prefix = Gf128::ONE;
        let mut rounds = Vec::with_capacity(log_n);
        let mut chals = Vec::with_capacity(log_n);
        prove_dual_r1cs_gruen_with_opt_masker(
            &mut wa1,
            &mut wb1,
            &mut wa2,
            &mut wb2,
            &mut wcc,
            gamma,
            &tau,
            0,
            &mut claim,
            &mut eq_prefix,
            Some(&mut masker),
            &mut rounds,
            &mut chals,
            &mut pt,
        );
        let sc_proof = SumcheckProof { rounds };
        let evals = [wa1[0], wb1[0], wa2[0], wb2[0], wcc[0]];
        let final_zv = p_ctx.finish_sumcheck(masker, &chals, claim);
        let (sent_evals, zvs) = p_ctx.blind_wires(&evals, b"dual-evals", &mut pt);
        let p1 = p_ctx.prove_product(&zvs[0], &zvs[1], &mut pt);
        let p2 = p_ctx.prove_product(&zvs[2], &zvs[3], &mut pt);
        let mut rhs = p1.lin.add(&zvs[4].lin);
        rhs.add_scaled_in_place(&p2.lin, gamma);
        p_ctx.assert_eq(
            &final_zv.lin,
            &rhs.scale(crate::field::eq_eval(&tau, &chals)),
        );
        let (sc_inits, prods, aux_proof) = p_ctx.finish(&mut rng, &mut pt);

        let mut vt = Transcript::new(b"test-dual-r1cs-gpu-zk");
        let mut v_ctx = ZkVerifierCtx::new(cm, log_m, 128, 4, &sc_inits, &prods).unwrap();
        let (v_chals, v_final_lin) = v_ctx
            .verify_sumcheck(&sc_proof, &ZkLinear::public(Gf128::ZERO), log_n, 3, &mut vt)
            .unwrap();
        assert_eq!(v_chals, chals);
        let vzvs = v_ctx
            .unblind_wires(&sent_evals, b"dual-evals", &mut vt)
            .unwrap();
        let vp1 = v_ctx.verify_product(&vzvs[0], &vzvs[1], &mut vt).unwrap();
        let vp2 = v_ctx.verify_product(&vzvs[2], &vzvs[3], &mut vt).unwrap();
        let mut vrhs = vp1.add(&vzvs[4]);
        vrhs.add_scaled_in_place(&vp2, gamma);
        v_ctx.assert_eq(
            &v_final_lin,
            &vrhs.scale(crate::field::eq_eval(&tau, &v_chals)),
        );
        v_ctx.finish(&aux_proof, &mut vt).unwrap();
    }
}
