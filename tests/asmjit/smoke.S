// Exercise AsmJit native helper calls, register widths, traps and FP rounding.
#include "pmp_test_common.h"
.section .text
.globl _start
_start:
    la t0, trap_handler
    csrw mtvec, t0
    li t0, 0x6000
    csrs mstatus, t0
    li s0, 0
    li t0, -21
    li t1, 3
    div t2, t0, t1
    li t3, -7
    bne t2, t3, fail
    mul t2, t2, t1
    bne t2, t0, fail
    la s1, scratch
    sw t0, 0(s1)
    lb t2, 0(s1)
    bne t2, t0, fail
    lbu t2, 0(s1)
    li t3, 235
    bne t2, t3, fail
#if __riscv_xlen == 64
    li t0, 0x1234567887654321
    sd t0, 0(s1)
    ld t1, 0(s1)
    bne t0, t1, fail
#endif
    // Softfloat helpers and VM-specific NaN-boxing / rounding-mode calls.
    li t0, 3
    fcvt.s.w ft0, t0
    fadd.s ft1, ft0, ft0
    fcvt.w.s t1, ft1, rtz
    li t2, 6
    bne t1, t2, fail
    fcvt.d.s ft2, ft1
    fadd.d ft3, ft2, ft2
    fcvt.w.d t1, ft3, rtz
    li t2, 12
    bne t1, t2, fail
    ecall
    li t0, 1
    bne s0, t0, fail
    li a0, 4 // semihosting SYS_WRITE0
    la a1, passed
    .option push
    .option norvc
    slli zero, zero, 0x1f
    ebreak
    srai zero, zero, 7
    // The simulator resumes beyond the semihosting marker sequence.
    nop
    nop
    j .
    .option pop
fail:
    semihosting_fail
trap_entry trap_handler
    csrr t0, mcause
    li t1, 11
    bne t0, t1, fail
    addi s0, s0, 1
    csrr t0, mepc
    addi t0, t0, 4
    csrw mepc, t0
    mret
.section .rodata
passed: .asciz "ASMJIT-SMOKE-PASS\n"
.section .data
.balign 8
scratch: .dword 0
