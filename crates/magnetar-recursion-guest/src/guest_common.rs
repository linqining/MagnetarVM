
extern crate alloc;

#[cfg(all(feature = "zk", feature = "nonzk"))]
compile_error!("features `zk` and `nonzk` in magnetar-recursion-guest are mutually exclusive; pass --no-default-features");

use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ptr::null_mut;

use magnetar_verifier_guest::proof_types::WireReader;
#[cfg(not(any(feature = "cont_lift", feature = "cont_join")))]
use magnetar_verifier_guest::vm_verify::execute_recursion_from_reader;
use magnetar_verifier_guest::{sys_commit, sys_exit, sys_hint_read};

// ============================================================================
// O(1) Segregated Size-Class + Bump Allocator
// ============================================================================

#[repr(C, align(16))]
struct AllocHeader {
    bucket: usize, // 0..24 for power-of-two total-size blocks (`32 << bucket` B), usize::MAX for oversized/high-align
    next: *mut AllocHeader,
}

const NUM_BUCKETS: usize = 24; // total block sizes: 32 B .. 256 MiB

struct FastAllocator {
    initialized: bool,
    bump: usize,
    end: usize,
    bins: [*mut AllocHeader; NUM_BUCKETS],
}

struct LockedAlloc(UnsafeCell<FastAllocator>);

// Single-core bare-metal RISC-V zkVM guest: no concurrent threads.
unsafe impl Sync for LockedAlloc {}

#[global_allocator]
static ALLOCATOR: LockedAlloc = LockedAlloc(UnsafeCell::new(FastAllocator {
    initialized: false,
    bump: 0,
    end: 0,
    bins: [null_mut(); NUM_BUCKETS],
}));

extern "C" {
    static mut _heap_start: u8;
    static mut _heap_end: u8;
}

const HDR_SIZE: usize = core::mem::size_of::<AllocHeader>();

impl FastAllocator {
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
            let total_needed = match size.checked_add(HDR_SIZE) {
                Some(t) => t,
                None => return null_mut(),
            };
            let mut bucket = 0usize;
            let mut total = 32usize;
            while total < total_needed && bucket < NUM_BUCKETS {
                total <<= 1;
                bucket += 1;
            }
            if bucket < NUM_BUCKETS {
                let head = self.bins[bucket];
                if !head.is_null() {
                    self.bins[bucket] = (*head).next;
                    return (head as usize + HDR_SIZE) as *mut u8;
                }
                let ptr = self.bump;
                if ptr.saturating_add(total) <= self.end {
                    self.bump = ptr + total;
                    let hdr = ptr as *mut AllocHeader;
                    (*hdr).bucket = bucket;
                    (*hdr).next = null_mut();
                    return (ptr + HDR_SIZE) as *mut u8;
                }
                // Buddy-split fallback: split a larger free block when bump space is full.
                let mut hi = bucket + 1;
                while hi < NUM_BUCKETS {
                    let big = self.bins[hi];
                    if !big.is_null() {
                        self.bins[hi] = (*big).next;
                        while hi > bucket {
                            hi -= 1;
                            let half = 32usize << hi;
                            let buddy = (big as usize + half) as *mut AllocHeader;
                            (*buddy).bucket = hi;
                            (*buddy).next = self.bins[hi];
                            self.bins[hi] = buddy;
                        }
                        (*big).bucket = bucket;
                        (*big).next = null_mut();
                        return (big as usize + HDR_SIZE) as *mut u8;
                    }
                    hi += 1;
                }
                return null_mut();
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
    unsafe fn dealloc_inner(&mut self, ptr: *mut u8, layout: Layout) {
        if ptr.is_null() {
            return;
        }
        let hdr = (ptr as usize - HDR_SIZE) as *mut AllocHeader;
        let bucket = (*hdr).bucket;
        if bucket < NUM_BUCKETS {
            let total = 32usize << bucket;
            if (hdr as usize) + total == self.bump {
                self.bump = hdr as usize;
            } else {
                (*hdr).next = self.bins[bucket];
                self.bins[bucket] = hdr;
            }
        } else {
            let req_end = (ptr as usize + layout.size().max(16) + 15) & !15;
            if req_end == self.bump {
                self.bump = hdr as usize;
            }
        }
    }
}

unsafe impl GlobalAlloc for LockedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        (*self.0.get()).alloc_inner(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        (*self.0.get()).dealloc_inner(ptr, layout);
    }
}

// ============================================================================
// Bare-Metal Entrypoint, Trap Panic Handler, & Main Verifier Routine
// ============================================================================

core::arch::global_asm!(
    ".option push",
    ".option norvc",
    ".section .text._start",
    ".globl _start",
    "_start:",
    "    .option push",
    "    .option norelax",
    "    la gp, __global_pointer$",
    "    .option pop",
    "    la sp, _stack_top",
    "    call rust_main",
    "    li a7, 93",
    "    li a0, 0",
    "    ecall",
    "1:  ebreak",
    "    j 1b",
    ".size _start, .-_start",
    ".section .text.memcpy",
    ".globl memcpy",
    ".type memcpy, @function",
    "memcpy:",
    "    mv t2, a0",
    "    beqz a2, 3f",
    "    or t0, a0, a1",
    "    andi t0, t0, 7",
    "    bnez t0, 10f",
    "    li t1, 32",
    "0:",
    "    bltu a2, t1, 5f",
    "    ld t0, 0(a1)",
    "    ld t3, 8(a1)",
    "    ld t4, 16(a1)",
    "    ld t5, 24(a1)",
    "    sd t0, 0(a0)",
    "    sd t3, 8(a0)",
    "    sd t4, 16(a0)",
    "    sd t5, 24(a0)",
    "    addi a0, a0, 32",
    "    addi a1, a1, 32",
    "    addi a2, a2, -32",
    "    j 0b",
    "5:",
    "    beqz a2, 3f",
    "    li t1, 8",
    "1:",
    "    bltu a2, t1, 2f",
    "    ld t0, 0(a1)",
    "    sd t0, 0(a0)",
    "    addi a0, a0, 8",
    "    addi a1, a1, 8",
    "    addi a2, a2, -8",
    "    bnez a2, 1b",
    "    mv a0, t2",
    "    ret",
    "10:",
    "    li t1, 16",
    "    bltu a2, t1, 2f",
    "11:",
    "    andi t0, a0, 7",
    "    beqz t0, 12f",
    "    lbu t0, 0(a1)",
    "    sb t0, 0(a0)",
    "    addi a0, a0, 1",
    "    addi a1, a1, 1",
    "    addi a2, a2, -1",
    "    j 11b",
    "12:",
    "    andi t3, a1, 7",
    "    beqz t3, 13f",
    "    andi t6, a1, -8",
    "    slli t4, t3, 3",
    "    li t5, 64",
    "    sub t5, t5, t4",
    "    ld t0, 0(t6)",
    "    li t1, 8",
    "14:",
    "    ld a4, 8(t6)",
    "    srl a3, t0, t4",
    "    sll a5, a4, t5",
    "    or a3, a3, a5",
    "    sd a3, 0(a0)",
    "    mv t0, a4",
    "    addi t6, t6, 8",
    "    addi a0, a0, 8",
    "    addi a2, a2, -8",
    "    bgeu a2, t1, 14b",
    "    add a1, t6, t3",
    "    beqz a2, 3f",
    "    j 2f",
    "13:",
    "    li t1, 32",
    "    j 0b",
    "2:",
    "    lbu t0, 0(a1)",
    "    sb t0, 0(a0)",
    "    addi a0, a0, 1",
    "    addi a1, a1, 1",
    "    addi a2, a2, -1",
    "    bnez a2, 2b",
    "3:",
    "    mv a0, t2",
    "    ret",
    ".size memcpy, .-memcpy",
    ".section .text.memset",
    ".globl memset",
    ".type memset, @function",
    "memset:",
    "    mv t2, a0",
    "    beqz a2, 4f",
    "    bnez a1, 3f",
    "    li t1, 8",
    "    bltu a2, t1, 3f",
    "0:",
    "    andi t0, a0, 7",
    "    beqz t0, 1f",
    "    sb zero, 0(a0)",
    "    addi a0, a0, 1",
    "    addi a2, a2, -1",
    "    j 0b",
    "1:",
    "    li t1, 32",
    "5:",
    "    bltu a2, t1, 6f",
    "    sd zero, 0(a0)",
    "    sd zero, 8(a0)",
    "    sd zero, 16(a0)",
    "    sd zero, 24(a0)",
    "    addi a0, a0, 32",
    "    addi a2, a2, -32",
    "    j 5b",
    "6:",
    "    beqz a2, 4f",
    "    li t1, 8",
    "7:",
    "    bltu a2, t1, 3f",
    "    sd zero, 0(a0)",
    "    addi a0, a0, 8",
    "    addi a2, a2, -8",
    "    bnez a2, 7b",
    "    mv a0, t2",
    "    ret",
    "3:",
    "    sb a1, 0(a0)",
    "    addi a0, a0, 1",
    "    addi a2, a2, -1",
    "    bnez a2, 3b",
    "4:",
    "    mv a0, t2",
    "    ret",
    ".size memset, .-memset",
    ".section .text.memmove",
    ".globl memmove",
    ".type memmove, @function",
    "memmove:",
    "    beqz a2, 3f",
    "    beq a0, a1, 3f",
    "    bltu a0, a1, 2f",
    "    add t0, a1, a2",
    "    bgeu a0, t0, 2f",
    "    add t1, a0, a2",
    "    or t3, a0, a1",
    "    or t3, t3, a2",
    "    andi t3, t3, 7",
    "    bnez t3, 1f",
    "0:",
    "    addi t0, t0, -8",
    "    addi t1, t1, -8",
    "    ld t3, 0(t0)",
    "    sd t3, 0(t1)",
    "    bne t1, a0, 0b",
    "    ret",
    "1:",
    "    addi t0, t0, -1",
    "    addi t1, t1, -1",
    "    lbu t3, 0(t0)",
    "    sb t3, 0(t1)",
    "    bne t1, a0, 1b",
    "    ret",
    "2:",
    "    j memcpy",
    "3:",
    "    ret",
    ".size memmove, .-memmove",
    ".section .text.memcmp",
    ".globl memcmp",
    ".globl bcmp",
    ".type memcmp, @function",
    "memcmp:",
    "bcmp:",
    "    beqz a2, 4f",
    "    xor t0, a0, a1",
    "    andi t0, t0, 7",
    "    bnez t0, 2f",
    "    li t1, 8",
    "    bltu a2, t1, 2f",
    "0:",
    "    andi t0, a0, 7",
    "    beqz t0, 1f",
    "    lbu t2, 0(a0)",
    "    lbu t3, 0(a1)",
    "    bne t2, t3, 3f",
    "    addi a0, a0, 1",
    "    addi a1, a1, 1",
    "    addi a2, a2, -1",
    "    j 0b",
    "1:",
    "    bltu a2, t1, 2f",
    "    ld t2, 0(a0)",
    "    ld t3, 0(a1)",
    "    bne t2, t3, 2f",
    "    addi a0, a0, 8",
    "    addi a1, a1, 8",
    "    addi a2, a2, -8",
    "    bnez a2, 1b",
    "    li a0, 0",
    "    ret",
    "2:",
    "    beqz a2, 4f",
    "    lbu t2, 0(a0)",
    "    lbu t3, 0(a1)",
    "    bne t2, t3, 3f",
    "    addi a0, a0, 1",
    "    addi a1, a1, 1",
    "    addi a2, a2, -1",
    "    bnez a2, 2b",
    "4:",
    "    li a0, 0",
    "    ret",
    "3:",
    "    subw a0, t2, t3",
    "    ret",
    ".size memcmp, .-memcmp",
    ".section .text.__muldi3",
    ".globl __muldi3",
    ".type __muldi3, @function",
    "__muldi3:",
    "    li t0, 24",
    "    bne a1, t0, 10f",
    "    slli t0, a0, 4",
    "    slli a0, a0, 3",
    "    add a0, a0, t0",
    "    ret",
    "10:",
    "    li t0, 40",
    "    bne a1, t0, 11f",
    "    slli t0, a0, 5",
    "    slli a0, a0, 3",
    "    add a0, a0, t0",
    "    ret",
    "11:",
    "    bgeu a0, a1, 1f",
    "    mv t0, a0",
    "    mv a0, a1",
    "    mv a1, t0",
    "1:",
    "    mv t0, a0",
    "    li a0, 0",
    "    beqz a1, 3f",
    "2:",
    "    andi t1, a1, 1",
    "    beqz t1, 4f",
    "    add a0, a0, t0",
    "4:",
    "    slli t0, t0, 1",
    "    srli a1, a1, 1",
    "    bnez a1, 2b",
    "3:",
    "    ret",
    ".size __muldi3, .-__muldi3",
    ".section .text.__multi3",
    ".globl __multi3",
    ".type __multi3, @function",
    "__multi3:",
    "    or t0, a1, a3",
    "    bnez t0, 5f",
    "    or t0, a0, a2",
    "    srli t0, t0, 32",
    "    bnez t0, 5f",
    "    bgeu a0, a2, 1f",
    "    mv t0, a0",
    "    mv a0, a2",
    "    mv a2, t0",
    "1:",
    "    mv t0, a0",
    "    li a0, 0",
    "    li a1, 0",
    "    beqz a2, 4f",
    "2:",
    "    andi t1, a2, 1",
    "    beqz t1, 3f",
    "    add a0, a0, t0",
    "3:",
    "    slli t0, t0, 1",
    "    srli a2, a2, 1",
    "    bnez a2, 2b",
    "4:",
    "    ret",
    "5:",
    "    mv t0, a0",
    "    mv t1, a1",
    "    li a0, 0",
    "    li a1, 0",
    "6:",
    "    or t2, a2, a3",
    "    beqz t2, 4b",
    "    andi t2, a2, 1",
    "    beqz t2, 7f",
    "    add t3, a0, t0",
    "    sltu t4, t3, a0",
    "    mv a0, t3",
    "    add a1, a1, t1",
    "    add a1, a1, t4",
    "7:",
    "    srli t2, t0, 63",
    "    slli t0, t0, 1",
    "    slli t1, t1, 1",
    "    or t1, t1, t2",
    "    slli t2, a3, 63",
    "    srli a2, a2, 1",
    "    srli a3, a3, 1",
    "    or a2, a2, t2",
    "    j 6b",
    ".size __multi3, .-__multi3",
    ".section .text.__riscv_save_restore",
    ".globl __riscv_save_12, __riscv_save_11, __riscv_save_10",
    ".globl __riscv_save_9, __riscv_save_8, __riscv_save_7",
    ".globl __riscv_save_6, __riscv_save_5, __riscv_save_4",
    ".globl __riscv_save_3, __riscv_save_2, __riscv_save_1, __riscv_save_0",
    "__riscv_save_12:",
    "    addi t1, zero, -112",
    "    j .Lsave_12_body",
    "__riscv_save_11:",
    "__riscv_save_10:",
    "    addi t1, zero, -96",
    "    j .Lsave_10_body",
    "__riscv_save_9:",
    "__riscv_save_8:",
    "    addi t1, zero, -80",
    "    j .Lsave_8_body",
    "__riscv_save_7:",
    "__riscv_save_6:",
    "    addi t1, zero, -64",
    "    j .Lsave_6_body",
    "__riscv_save_5:",
    "__riscv_save_4:",
    "    addi t1, zero, -48",
    "    j .Lsave_4_body",
    "__riscv_save_3:",
    "__riscv_save_2:",
    "    addi t1, zero, -32",
    "    j .Lsave_2_body",
    "__riscv_save_1:",
    "__riscv_save_0:",
    "    addi t1, zero, -16",
    "    j .Lsave_0_body",
    ".Lsave_12_body:",
    "    sd s11, -112(sp)",
    ".Lsave_10_body:",
    "    sd s10, -96(sp)",
    "    sd s9, -88(sp)",
    ".Lsave_8_body:",
    "    sd s8, -80(sp)",
    "    sd s7, -72(sp)",
    ".Lsave_6_body:",
    "    sd s6, -64(sp)",
    "    sd s5, -56(sp)",
    ".Lsave_4_body:",
    "    sd s4, -48(sp)",
    "    sd s3, -40(sp)",
    ".Lsave_2_body:",
    "    sd s2, -32(sp)",
    "    sd s1, -24(sp)",
    ".Lsave_0_body:",
    "    sd s0, -16(sp)",
    "    sd ra, -8(sp)",
    "    add sp, sp, t1",
    "    jr t0",
    ".globl __riscv_restore_12, __riscv_restore_11, __riscv_restore_10",
    ".globl __riscv_restore_9, __riscv_restore_8, __riscv_restore_7",
    ".globl __riscv_restore_6, __riscv_restore_5, __riscv_restore_4",
    ".globl __riscv_restore_3, __riscv_restore_2, __riscv_restore_1, __riscv_restore_0",
    "__riscv_restore_12:",
    "    ld s11, 0(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_11:",
    "__riscv_restore_10:",
    "    ld s10, 0(sp)",
    "    ld s9, 8(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_9:",
    "__riscv_restore_8:",
    "    ld s8, 0(sp)",
    "    ld s7, 8(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_7:",
    "__riscv_restore_6:",
    "    ld s6, 0(sp)",
    "    ld s5, 8(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_5:",
    "__riscv_restore_4:",
    "    ld s4, 0(sp)",
    "    ld s3, 8(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_3:",
    "__riscv_restore_2:",
    "    ld s2, 0(sp)",
    "    ld s1, 8(sp)",
    "    addi sp, sp, 16",
    "__riscv_restore_1:",
    "__riscv_restore_0:",
    "    ld s0, 0(sp)",
    "    ld ra, 8(sp)",
    "    addi sp, sp, 16",
    "    ret",
    ".option pop",
);

#[inline(never)]
fn trap() -> ! {
    loop {
        unsafe {
            core::arch::asm!("ebreak", options(nostack));
        }
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    trap()
}

#[no_mangle]
pub extern "C" fn rust_main() {
    let byte_len = sys_hint_read() as usize;
    if byte_len == 0 || byte_len > (64 << 20) {
        trap();
    }
    let mut reader = WireReader::from_hint(byte_len);
    #[cfg(not(any(feature = "cont_lift", feature = "cont_join")))]
    let digest = match execute_recursion_from_reader(&mut reader) {
        Ok(s) => s.digest(),
        Err(_) => trap(),
    };
    #[cfg(all(any(feature = "cont_lift", feature = "cont_join"), feature = "nonzk"))]
    let digest = match magnetar_verifier_guest::mem_cont::execute_cont_recursion_nonzk_from_reader(
        &mut reader,
    ) {
        Ok(s) => s.digest(),
        Err(_) => trap(),
    };
    #[cfg(all(any(feature = "cont_lift", feature = "cont_join"), feature = "zk", not(feature = "nonzk")))]
    let digest = match magnetar_verifier_guest::mem_cont::execute_cont_recursion_zk_from_reader(
        &mut reader,
    ) {
        Ok(s) => s.digest(),
        Err(_) => trap(),
    };
    sys_commit(&digest);
    sys_exit(0);
}
