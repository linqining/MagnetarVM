//! Bare-metal `riscv64` startup (`_start`), panic handler (`ebreak`), and O(1) allocator.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ptr::null_mut;

#[repr(C, align(16))]
struct AllocHeader {
    bucket: usize,
    next: *mut AllocHeader,
}

const NUM_BUCKETS: usize = 24;
const HDR_SIZE: usize = core::mem::size_of::<AllocHeader>();

struct BumpPoolAllocator {
    initialized: bool,
    bump: usize,
    end: usize,
    bins: [*mut AllocHeader; NUM_BUCKETS],
}

struct LockedAlloc(UnsafeCell<BumpPoolAllocator>);

// Single-core bare-metal zkVM guest.
unsafe impl Sync for LockedAlloc {}

#[global_allocator]
static ALLOCATOR: LockedAlloc = LockedAlloc(UnsafeCell::new(BumpPoolAllocator {
    initialized: false,
    bump: 0,
    end: 0,
    bins: [null_mut(); NUM_BUCKETS],
}));

extern "C" {
    static mut _heap_start: u8;
    static mut _heap_end: u8;
}

impl BumpPoolAllocator {
    #[inline]
    unsafe fn init_if_needed(&mut self) {
        if !self.initialized {
            self.bump = (&raw mut _heap_start as usize + 15) & !15;
            self.end = (&raw mut _heap_end as usize) & !15;
            self.initialized = true;
        }
    }

    #[inline(never)]
    unsafe fn alloc_inner(&mut self, layout: Layout) -> *mut u8 {
        self.init_if_needed();
        let align = layout.align().max(16);
        let size = layout.size().max(16);

        if align <= 16 {
            let mut bucket = 0usize;
            let mut class_bytes = 16usize;
            while class_bytes < size && bucket < NUM_BUCKETS {
                class_bytes <<= 1;
                bucket += 1;
            }
            if bucket < NUM_BUCKETS {
                let head = self.bins[bucket];
                if !head.is_null() {
                    self.bins[bucket] = (*head).next;
                    return (head as usize + HDR_SIZE) as *mut u8;
                }
                let total = HDR_SIZE + class_bytes;
                let ptr = self.bump;
                if ptr.saturating_add(total) > self.end {
                    return null_mut();
                }
                self.bump = ptr + total;
                let hdr = ptr as *mut AllocHeader;
                (*hdr).bucket = bucket;
                (*hdr).next = null_mut();
                return (ptr + HDR_SIZE) as *mut u8;
            }
        }

        let aligned_payload = (self.bump + HDR_SIZE + align - 1) & !(align - 1);
        let req_end = match aligned_payload.checked_add(size) {
            Some(e) => (e + 15) & !15,
            None => return null_mut(),
        };
        if req_end > self.end {
            return null_mut();
        }
        self.bump = req_end;
        let hdr = (aligned_payload - HDR_SIZE) as *mut AllocHeader;
        (*hdr).bucket = usize::MAX;
        (*hdr).next = null_mut();
        aligned_payload as *mut u8
    }

    #[inline(never)]
    unsafe fn dealloc_inner(&mut self, ptr: *mut u8) {
        if ptr.is_null() {
            return;
        }
        let hdr = (ptr as usize - HDR_SIZE) as *mut AllocHeader;
        let bucket = (*hdr).bucket;
        if bucket < NUM_BUCKETS {
            (*hdr).next = self.bins[bucket];
            self.bins[bucket] = hdr;
        }
    }
}

unsafe impl GlobalAlloc for LockedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        (*self.0.get()).alloc_inner(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        (*self.0.get()).dealloc_inner(ptr);
    }
}

core::arch::global_asm!(
    ".section .text._start",
    ".globl _start",
    ".weak __tls_base",
    "_start:",
    "    la sp, _stack_top",
    "    la tp, __tls_base",
    "    call rust_main",
    "1:",
    "    ebreak",
    "    j 1b",
);

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {
        unsafe {
            core::arch::asm!("ebreak", options(nostack));
        }
    }
}

// ============================================================================
// Strong C Memory Intrinsics Overriding Weak `compiler_builtins` Byte Loops
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    crate::memops::fast_memcpy(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    crate::memops::fast_memmove(dst, src, n)
}

#[no_mangle]
pub unsafe extern "C" fn memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
    crate::memops::fast_memset(dst, c, n)
}

#[no_mangle]
pub unsafe extern "C" fn memcmp(s1: *const u8, s2: *const u8, n: usize) -> i32 {
    crate::memops::fast_memcmp(s1, s2, n)
}

#[no_mangle]
pub unsafe extern "C" fn bcmp(s1: *const u8, s2: *const u8, n: usize) -> i32 {
    crate::memops::fast_memcmp(s1, s2, n)
}
