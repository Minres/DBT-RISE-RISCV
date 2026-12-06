/*******************************************************************************
 * Copyright (C) 2017 - 2025 MINRES Technologies GmbH
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 * Contributors:
 *       eyck@minres.com - initial implementation
 ******************************************************************************/

#ifndef _RISCV_HART_COMMON
#define _RISCV_HART_COMMON

#include "mstatus.h"
#include <array>
#include <cstdint>
#include <elfio/elf_types.hpp>
#include <elfio/elfio.hpp>
#include <fmt/format.h>
#include <iss/arch/traits.h>
#include <iss/arch_if.h>
#include <iss/log_categories.h>
#include <iss/mem/memory_if.h>
#include <iss/semihosting/semihosting.h>
#include <iss/vm_types.h>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <util/delegate.h>
#include <util/instance_logger.h>
#include <util/ities.h>
#include <util/logging.h>
#include <util/pool_allocator.h>
#include <util/sparse_array.h>

namespace iss {
namespace mem {
struct clic_if; // defined in iss/mem/clic.h
}
namespace arch {

enum features_e { FEAT_NONE, FEAT_EXT_N = 1, FEAT_DEBUG = 2, FEAT_AIA = 4 };
enum extension_encoding {
    A = 1UL << 0,
    B = 1UL << 1,
    C = 1UL << 2,
    D = 1UL << 3,
    E = 1UL << 4,
    F = 1UL << 5,
    G = 1UL << 6, // Reserved
    H = 1UL << 7,
    I = 1UL << 8,
    J = 1UL << 9,  // Reserved
    K = 1UL << 10, // Reserved
    L = 1UL << 11, // Reserved
    M = 1UL << 12,
    N = 1UL << 13, // Reserved
    O = 1UL << 14, // Reserved
    P = 1UL << 15, // Reserved
    Q = 1UL << 16,
    R = 1UL << 17, // Reserved
    S = 1UL << 18,
    T = 1UL << 19, // Reserved
    U = 1UL << 20,
    V = 1UL << 21,
    W = 1UL << 22, // Reserved
    X = 1UL << 23,
    Y = 1UL << 24, // Reserved
    Z = 1UL << 25, // Reserved
};

enum riscv_csr {
    /* user-level CSR */
    // User Trap Setup
    ustatus = 0x000,
    uie = 0x004,
    utvec = 0x005,
    utvt = 0x007, // CLIC
    // User Trap Handling
    uscratch = 0x040,
    uepc = 0x041,
    ucause = 0x042,
    utval = 0x043,
    uip = 0x044,
    uxnti = 0x045,        // CLIC
    uintstatus = 0xCB1,   // MRW Current interrupt levels (CLIC) - addr subject to change
    uintthresh = 0x047,   // MRW Interrupt-level threshold (CLIC) - addr subject to change
    uscratchcsw = 0x048,  // MRW Conditional scratch swap on priv mode change (CLIC)
    uscratchcswl = 0x049, // MRW Conditional scratch swap on level change (CLIC)
    // User Floating-Point CSRs
    fflags = 0x001,
    frm = 0x002,
    fcsr = 0x003,
    // User Counter/Timers
    cycle = 0xC00,
    time = 0xC01,
    instret = 0xC02,
    hpmcounter3 = 0xC03,
    hpmcounter4 = 0xC04,
    /*...*/
    hpmcounter31 = 0xC1F,
    cycleh = 0xC80,
    timeh = 0xC81,
    instreth = 0xC82,
    hpmcounter3h = 0xC83,
    hpmcounter4h = 0xC84,
    /*...*/
    hpmcounter31h = 0xC9F,
    /* supervisor-level CSR */
    // Supervisor Trap Setup
    sstatus = 0x100,
    sedeleg = 0x102,
    sideleg = 0x103,
    sie = 0x104,
    stvec = 0x105,
    scounteren = 0x106,
    sieh = 0x114,
    // Supervisor Trap Handling
    sscratch = 0x140,
    sepc = 0x141,
    scause = 0x142,
    stval = 0x143,
    sip = 0x144,
    siph = 0x154,
    // Supervisor Protection and Translation
    satp = 0x180,
    /* machine-level CSR */
    // Machine Information Registers
    mvendorid = 0xF11,
    marchid = 0xF12,
    mimpid = 0xF13,
    mhartid = 0xF14,
    // Machine Trap Setup
    mstatus = 0x300,
    misa = 0x301,
    medeleg = 0x302,
    mideleg = 0x303,
    midelegh = 0x313, // AIA defined
    mie = 0x304,
    mieh = 0x314, // AIA defined
    mtvec = 0x305,
    mcounteren = 0x306,
    mtvt = 0x307, // CLIC
    mstatush = 0x310,
    medelegh = 0x312,
    // AIA defined
    mvienh = 0x318,
    mviph = 0x319,
    // Machine Trap Handling
    mscratch = 0x340,
    mepc = 0x341,
    mcause = 0x342,
    mtval = 0x343,
    mip = 0x344,
    miph = 0x354,         // AIA defined
    mxnti = 0x345,        // CLIC
    mintstatus = 0xFB1,   // MRW Current interrupt levels (CLIC) - addr subject to change
    mintthresh = 0x347,   // MRW Interrupt-level threshold (CLIC) - addr subject to change
    mscratchcsw = 0x348,  // MRW Conditional scratch swap on priv mode change (CLIC)
    mscratchcswl = 0x349, // MRW Conditional scratch swap on level change (CLIC)
    // Physical Memory Protection
    pmpcfg0 = 0x3A0,
    pmpcfg1 = 0x3A1,
    pmpcfg2 = 0x3A2,
    pmpcfg3 = 0x3A3,
    pmpaddr0 = 0x3B0,
    pmpaddr1 = 0x3B1,
    pmpaddr2 = 0x3B2,
    pmpaddr3 = 0x3B3,
    pmpaddr4 = 0x3B4,
    pmpaddr5 = 0x3B5,
    pmpaddr6 = 0x3B6,
    pmpaddr7 = 0x3B7,
    pmpaddr8 = 0x3B8,
    pmpaddr9 = 0x3B9,
    pmpaddr10 = 0x3BA,
    pmpaddr11 = 0x3BB,
    pmpaddr12 = 0x3BC,
    pmpaddr13 = 0x3BD,
    pmpaddr14 = 0x3BE,
    pmpaddr15 = 0x3BF,
    // Machine Counter/Timers
    mcycle = 0xB00,
    minstret = 0xB02,
    mhpmcounter3 = 0xB03,
    mhpmcounter4 = 0xB04,
    /*...*/
    mhpmcounter31 = 0xB1F,
    mcycleh = 0xB80,
    minstreth = 0xB82,
    mhpmcounter3h = 0xB83,
    mhpmcounter4h = 0xB84,
    /*...*/
    mhpmcounter31h = 0xB9F,
    // Machine Counter Setup
    mhpmevent3 = 0x323,
    mhpmevent4 = 0x324,
    /*...*/
    mhpmevent31 = 0x33F,
    // Debug/Trace Registers (shared with Debug Mode)
    tselect = 0x7A0,
    tdata1 = 0x7A1,
    tdata2 = 0x7A2,
    tdata3 = 0x7A3,
    // Debug Mode Registers
    dcsr = 0x7B0,
    dpc = 0x7B1,
    dscratch0 = 0x7B2,
    dscratch1 = 0x7B3,
    // vector CSR
    //  URW
    vstart = 0x008,
    vxsat = 0x009,
    vxrm = 0x00A,
    vcsr = 0x00F,
    // URO
    vl = 0xC20,
    vtype = 0xC21,
    vlenb = 0xC22,
};

enum { PRIV_U = 0, PRIV_S = 1, PRIV_M = 3, PRIV_D = 4 };

enum {
    ISA_A = 1,
    ISA_B = 1 << 1,
    ISA_C = 1 << 2,
    ISA_D = 1 << 3,
    ISA_E = 1 << 4,
    ISA_F = 1 << 5,
    ISA_G = 1 << 6,
    ISA_I = 1 << 8,
    ISA_M = 1 << 12,
    ISA_N = 1 << 13,
    ISA_Q = 1 << 16,
    ISA_S = 1 << 18,
    ISA_U = 1 << 20
};

class trap_instruction_access_fault : public trap_access {
public:
    trap_instruction_access_fault(uint64_t badaddr)
    : trap_access(1 << 16, badaddr) {}
};
class trap_load_access_fault : public trap_access {
public:
    trap_load_access_fault(uint64_t badaddr)
    : trap_access(5 << 16, badaddr) {}
};
class trap_store_access_fault : public trap_access {
public:
    trap_store_access_fault(uint64_t badaddr)
    : trap_access(7 << 16, badaddr) {}
};
class trap_instruction_page_fault : public trap_access {
public:
    trap_instruction_page_fault(uint64_t badaddr)
    : trap_access(12 << 16, badaddr) {}
};
class trap_load_page_fault : public trap_access {
public:
    trap_load_page_fault(uint64_t badaddr)
    : trap_access(13 << 16, badaddr) {}
};
class trap_store_page_fault : public trap_access {
public:
    trap_store_page_fault(uint64_t badaddr)
    : trap_access(15 << 16, badaddr) {}
};

template <typename WORD_TYPE> struct priv_if {
    using rd_csr_f = std::function<iss::status(unsigned addr, WORD_TYPE&)>;
    using wr_csr_f = std::function<iss::status(unsigned addr, WORD_TYPE)>;

    std::function<iss::status(unsigned, WORD_TYPE&)> read_csr;
    std::function<iss::status(unsigned, WORD_TYPE)> write_csr;
    std::function<WORD_TYPE(unsigned)> get_csr;
    std::function<void(unsigned, WORD_TYPE)> set_csr;
    std::function<iss::status(uint8_t const*, unsigned)> exec_htif;
    std::function<void(uint16_t, uint16_t, WORD_TYPE)> raise_trap; // trap_id, cause, fault_data
    std::unordered_map<unsigned, rd_csr_f>& csr_rd_cb;
    std::unordered_map<unsigned, wr_csr_f>& csr_wr_cb;
    hart_state<WORD_TYPE>& state;
    uint8_t& PRIV;
    WORD_TYPE& PC;
    uint64_t& tohost;
    uint64_t& fromhost;
    unsigned& max_irq;
};

template <typename BASE> struct riscv_hart_common : public BASE, public mem::memory_elem {

    constexpr static unsigned MEM = traits<BASE>::MEM;

    using core = BASE;
    using this_class = riscv_hart_common<BASE>;
    using reg_t = typename core::reg_t;

    using rd_csr_f = std::function<iss::status(unsigned addr, reg_t&)>;
    using wr_csr_f = std::function<iss::status(unsigned addr, reg_t)>;

    // Extension status bits (SD needs to be set when any of  FS / VS / XS are dirty [0b11]):
    // TODO implement XS
    static constexpr uint32_t extension_status_mask =
        (traits<BASE>::FP_REGS_SIZE ? (0b11u << 13) : 0u) | (traits<BASE>::V_REGS_SIZE ? (0b11u << 9) : 0u);

    // Notation for differing fields is: 32 bits / 64 bits
    static constexpr uint32_t mstatus_lower = 0b00000000000000000001100010001000;
    static constexpr uint32_t sstatus_lower = 0b00000000011111100000000100100010;
    static constexpr uint32_t ustatus_lower = 0b00000000000000000000000000010001;
    //                                          ||||||/|||||||||/|/|/|/|||||||||
    //                                          |||||/ ||||||||| | | | ||||||||+-- UIE
    //                                          ||||/||||||||||| | | | |||||||+--- SIE
    //                                          |||/|||||||||||| | | | ||||||+---- WPRI
    //                                          ||/||||||||||||| | | | |||||+----- MIE
    //                                          |||||||||||||||| | | | ||||+------ UPIE
    //                                          |||||||||||||||| | | | |||+------- SPIE
    //                                          |||||||||||||||| | | | ||+-------- UBE
    //                                          |||||||||||||||| | | | |+--------- MPIE
    //                                          |||||||||||||||| | | | +---------- SPP
    //                                          |||||||||||||||| | | +------------ VS
    //                                          |||||||||||||||| | +-------------- MPP
    //                                          |||||||||||||||| +---------------- FS
    //                                          |||||||||||||||+------------------ XS
    //                                          ||||||||||||||+------------------- MPRV
    //                                          |||||||||||||+-------------------- SUM
    //                                          ||||||||||||+--------------------- MXR
    //                                          |||||||||||+---------------------- TVM
    //                                          ||||||||||+----------------------- TW
    //                                          |||||||||+------------------------ TSR
    //                                          ||||||||+------------------------- SPELP
    //                                          |||||||+-------------------------- SDT
    //                                          |++++++--------------------------- WPRI
    //                                          +--------------------------------- SD / WPRI

    // upper half does not correspond to mstatush bit meanings (UXL and SXL)
    static constexpr uint32_t mstatus_upper = 0b00000000000000000000000000001111;
    static constexpr uint32_t sstatus_upper = 0b00000000000000000000000000000011;
    //                                          |||||||||||||||||||||||||||||/|/
    //                                          ||||||||||||||||||||||||||||| +--- WPRI / UXL
    //                                          ||||||||||||||||||||||||||||+----- WPRI / SXL
    //                                          |||||||||||||||||||||||||||+------ SBE
    //                                          |||||||||||||||||||||||||+-------- MBE
    //                                          ||||||||||||||||||||||||+--------- GVA
    //                                          |||||||||||||||||||||||+---------- MPV
    //                                          ||||||||||||||||||||||+----------- WPRI
    //                                          |||||||||||||||||||||+------------ MPELP
    //                                          ||||||||||||||||||||+------------- MDT
    //                                          |+++++++++++++++++++-------------- WPRI
    //                                          +--------------------------------- WPRI / SD

    static constexpr reg_t get_mstatus_mask() {
        if constexpr(sizeof(reg_t) == 4)
            return mstatus_lower | riscv_hart_common<BASE>::extension_status_mask;
        else if constexpr(sizeof(reg_t) == 8)
            return static_cast<reg_t>(mstatus_upper) << 32 | mstatus_lower | riscv_hart_common<BASE>::extension_status_mask;
        else
            static_assert("Unsupported XLEN value");
    }
    static constexpr reg_t get_mu_status_mask(unsigned priv_lvl) { return ustatus_lower | (priv_lvl >= PRIV_M ? get_mstatus_mask() : 0); }
    static constexpr reg_t get_msu_status_mask(unsigned priv_lvl) {
        return get_mu_status_mask(priv_lvl) | ((priv_lvl >= PRIV_S) ? sstatus_lower : 0);
    }
    const std::array<const char, 4> lvl = {{'U', 'S', 'H', 'M'}};
    const std::array<const char*, 16> trap_str = {{""
                                                   "Instruction address misaligned", // 0
                                                   "Instruction access fault",       // 1
                                                   "Illegal instruction",            // 2
                                                   "Breakpoint",                     // 3
                                                   "Load address misaligned",        // 4
                                                   "Load access fault",              // 5
                                                   "Store/AMO address misaligned",   // 6
                                                   "Store/AMO access fault",         // 7
                                                   "Environment call from U-mode",   // 8
                                                   "Environment call from S-mode",   // 9
                                                   "Reserved",                       // a
                                                   "Environment call from M-mode",   // b
                                                   "Instruction page fault",         // c
                                                   "Load page fault",                // d
                                                   "Reserved",                       // e
                                                   "Store/AMO page fault"}};
    const std::array<const char*, 12> irq_str = {{"User software interrupt", "Supervisor software interrupt", "Reserved",
                                                  "Machine software interrupt", "User timer interrupt", "Supervisor timer interrupt",
                                                  "Reserved", "Machine timer interrupt", "User external interrupt",
                                                  "Supervisor external interrupt", "Reserved", "Machine external interrupt"}};

#define MK_CSR_RD_CB(FCT) [this](unsigned a, reg_t& r) -> iss::status { return this->FCT(a, r); };
#define MK_CSR_WR_CB(FCT) [this](unsigned a, reg_t r) -> iss::status { return this->FCT(a, r); };

    riscv_hart_common()
    : state()
    , instr_if(*this) {
        // reset values
        csr[misa] = traits<BASE>::MISA_VAL;
        csr[mvendorid] = 0x669;
        csr[marchid] = traits<BASE>::MARCHID_VAL;
        csr[mimpid] = 1;
        csr[mtvt] = 0;
        const std::array<unsigned, 5> rwaddrs{{mepc, mtvec, mscratch, mtval, mip}};
        for(auto addr : rwaddrs) {
            this->csr_rd_cb[addr] = MK_CSR_RD_CB(read_plain);
            this->csr_wr_cb[addr] = MK_CSR_WR_CB(write_plain);
        }
        this->csr_rd_cb[mcause] = MK_CSR_RD_CB(read_cause);
        this->csr_wr_cb[mcause] = MK_CSR_WR_CB(write_cause);
        this->csr_rd_cb[mtvec] = MK_CSR_RD_CB(read_tvec);
        this->csr_wr_cb[mepc] = MK_CSR_WR_CB(write_epc);

        if(traits<BASE>::FLEN > 0) {
            csr_rd_cb[fcsr] = MK_CSR_RD_CB(read_fcsr);
            csr_wr_cb[fcsr] = MK_CSR_WR_CB(write_fcsr);
            csr_rd_cb[fflags] = MK_CSR_RD_CB(read_fcsr);
            csr_wr_cb[fflags] = MK_CSR_WR_CB(write_fcsr);
            csr_rd_cb[frm] = MK_CSR_RD_CB(read_fcsr);
            csr_wr_cb[frm] = MK_CSR_WR_CB(write_fcsr);
        }
        if(traits<BASE>::V_REGS_SIZE > 0) {
            csr_rd_cb[vstart] = MK_CSR_RD_CB(read_vstart);
            csr_wr_cb[vstart] = MK_CSR_WR_CB(write_vstart);
            csr_rd_cb[vxsat] = MK_CSR_RD_CB(read_vxsat);
            csr_wr_cb[vxsat] = MK_CSR_WR_CB(write_vxsat);
            csr_rd_cb[vxrm] = MK_CSR_RD_CB(read_vxrm);
            csr_wr_cb[vxrm] = MK_CSR_WR_CB(write_vxrm);
            csr_rd_cb[vcsr] = MK_CSR_RD_CB(read_vcsr);
            csr_wr_cb[vcsr] = MK_CSR_WR_CB(write_vcsr);
            csr_rd_cb[vl] = MK_CSR_RD_CB(read_vl);
            csr_rd_cb[vtype] = MK_CSR_RD_CB(read_vtype);
            csr_rd_cb[vlenb] = MK_CSR_RD_CB(read_vlenb);
        }
        for(unsigned addr = mhpmcounter3; addr <= mhpmcounter31; ++addr) {
            csr_rd_cb[addr] = MK_CSR_RD_CB(read_null);
            csr_wr_cb[addr] = MK_CSR_WR_CB(write_plain);
        }
        if(traits<BASE>::XLEN == 32)
            for(unsigned addr = mhpmcounter3h; addr <= mhpmcounter31h; ++addr) {
                csr_rd_cb[addr] = MK_CSR_RD_CB(read_null);
                csr_wr_cb[addr] = MK_CSR_WR_CB(write_plain);
            }
        for(unsigned addr = mhpmevent3; addr <= mhpmevent31; ++addr) {
            csr_rd_cb[addr] = MK_CSR_RD_CB(read_null);
            csr_wr_cb[addr] = MK_CSR_WR_CB(write_plain);
        }
        for(unsigned addr = hpmcounter3; addr <= hpmcounter31; ++addr) {
            csr_rd_cb[addr] = MK_CSR_RD_CB(read_null);
        }
        if(traits<BASE>::XLEN == 32)
            for(unsigned addr = hpmcounter3h; addr <= hpmcounter31h; ++addr) {
                csr_rd_cb[addr] = MK_CSR_RD_CB(read_null);
            }
        // common regs
        const std::array<unsigned, 4> roaddrs{{misa, mvendorid, marchid, mimpid}};
        for(auto addr : roaddrs) {
            csr_rd_cb[addr] = MK_CSR_RD_CB(read_plain);
            csr_wr_cb[addr] = MK_CSR_WR_CB(write_null);
        }
        // special handling & overrides
        csr_rd_cb[time] = MK_CSR_RD_CB(read_time);
        if(traits<BASE>::XLEN == 32)
            csr_rd_cb[timeh] = MK_CSR_RD_CB(read_time);
        csr_rd_cb[cycle] = MK_CSR_RD_CB(read_cycle);
        if(traits<BASE>::XLEN == 32)
            csr_rd_cb[cycleh] = MK_CSR_RD_CB(read_cycle);
        csr_rd_cb[instret] = MK_CSR_RD_CB(read_instret);
        if(traits<BASE>::XLEN == 32)
            csr_rd_cb[instreth] = MK_CSR_RD_CB(read_instret);

        csr_rd_cb[mcycle] = MK_CSR_RD_CB(read_cycle);
        csr_wr_cb[mcycle] = MK_CSR_WR_CB(write_cycle);
        if(traits<BASE>::XLEN == 32) {
            csr_rd_cb[mcycleh] = MK_CSR_RD_CB(read_cycle);
            csr_wr_cb[mcycleh] = MK_CSR_WR_CB(write_cycle);
        }
        csr_rd_cb[minstret] = MK_CSR_RD_CB(read_instret);
        csr_wr_cb[minstret] = MK_CSR_WR_CB(write_instret);
        if(traits<BASE>::XLEN == 32) {
            csr_rd_cb[minstreth] = MK_CSR_RD_CB(read_instret);
            csr_wr_cb[minstreth] = MK_CSR_WR_CB(write_instret);
        }
        if(traits<BASE>::XLEN == 32) {
            csr_rd_cb[mstatush] = MK_CSR_RD_CB(read_null);
            csr_wr_cb[mstatush] = MK_CSR_WR_CB(write_null);
        }
        csr_rd_cb[mhartid] = MK_CSR_RD_CB(read_hartid);
    };

    virtual ~riscv_hart_common() {
        if(io_buf.str().length()) {
            ILOG(isslogger, logging::INFO, fmt::format("tohost send '{}'", io_buf.str()));
        }
    }

    std::unordered_map<std::string, uint64_t> symbol_table;
    uint64_t entry_address{0};
    uint64_t tohost = std::numeric_limits<uint64_t>::max();
    uint64_t fromhost = std::numeric_limits<uint64_t>::max();
    std::stringstream io_buf;

    void enable_disass_output(bool enable) {
        if(enable)
            this->disass_func =
                util::delegate<void(uint64_t, std::string const&, bool)>::from<this_class, &this_class::print_disass_output>(this);
        else
            this->disass_func = util::delegate<void(uint64_t, std::string const&, bool)>(nullptr);
    }

    void set_semihosting_callback(semihosting_cb_t<reg_t> cb) { semihosting_cb = cb; };

    std::pair<uint64_t, bool> load_file(std::string const& name, int type) override {
        return std::make_pair(entry_address, read_elf_file(name, sizeof(reg_t) == 4 ? ELFIO::ELFCLASS32 : ELFIO::ELFCLASS64));
    }

    bool read_elf_file(std::string const& name, uint8_t expected_elf_class) {
        // Create elfio reader
        ELFIO::elfio reader;
        // Load ELF data
        if(reader.load(name)) {
            // check elf properties
            if(reader.get_class() != expected_elf_class) {
                ILOG(isslogger, logging::ERR, "ISA missmatch, selected XLEN does not match supplied file ");
                return false;
            }
            if(reader.get_type() != ELFIO::ET_EXEC && reader.get_type() != ELFIO::ET_DYN) {
                ILOG(isslogger, logging::ERR, "Input is neither an executable nor a pie executable (dyn)");
                return false;
            }
            if(reader.get_machine() != ELFIO::EM_RISCV)
                return false;
            entry_address = reader.get_entry();
            for(const auto& pseg : reader.segments) {
                const auto fsize = pseg->get_file_size(); // 0x42c/0x0
                const auto seg_data = pseg->get_data();
                const auto type = pseg->get_type();
                if(type == ELFIO::PT_LOAD && fsize > 0) {
                    auto res = this->write(
                        {iss::address_type::LOGICAL, iss::access_type::DEBUG_WRITE, traits<BASE>::IMEM, pseg->get_physical_address()},
                        fsize, reinterpret_cast<const uint8_t* const>(seg_data));
                    if(res != iss::Ok)
                        ILOG(isslogger, logging::ERR,
                             fmt::format("problem writing {} bytes to 0x{:x}", fsize, pseg->get_physical_address()));
                }
            }
            const auto sym_sec = reader.sections[".symtab"];
            if(ELFIO::SHT_SYMTAB == sym_sec->get_type() || ELFIO::SHT_DYNSYM == sym_sec->get_type()) {
                ELFIO::symbol_section_accessor symbols(reader, sym_sec);
                auto sym_no = symbols.get_symbols_num();
                std::string name;
                ELFIO::Elf64_Addr value = 0;
                ELFIO::Elf_Xword size = 0;
                unsigned char bind = 0;
                unsigned char type = 0;
                ELFIO::Elf_Half section = 0;
                unsigned char other = 0;
                for(auto i = 0U; i < sym_no; ++i) {
                    symbols.get_symbol(i, name, value, size, bind, type, section, other);
                    if(name != "") {
                        this->symbol_table[name] = value;
#ifndef NDEBUG
                        ILOG(isslogger, logging::TRACE, fmt::format("Found Symbol {}", name));
#endif
                    }
                }
                auto to_it = symbol_table.find("tohost");
                if(to_it != std::end(symbol_table))
                    tohost = to_it->second;
                auto from_it = symbol_table.find("tohost");
                if(from_it != std::end(symbol_table))
                    tohost = from_it->second;
            }
            return true;
        }
        return false;
    };

    iss::status execute_sys_write(arch_if* aif, const std::array<uint64_t, 8>& loaded_payload, unsigned mem_type) {
        uint64_t fd = loaded_payload[1];
        uint64_t buf_ptr = loaded_payload[2];
        uint64_t len = loaded_payload[3];
        std::vector<char> buf(len);
        if(aif->read({address_type::LOGICAL, access_type::DEBUG_READ, mem_type, buf_ptr}, len, reinterpret_cast<uint8_t*>(buf.data()))) {
            ILOG(isslogger, logging::ERR, "SYS_WRITE buffer read went wrong");
            return iss::Err;
        }
        // we disregard the fd and just log to stdout
        for(size_t i = 0; i < len; i++) {
            if(buf[i] == '\n' || buf[i] == '\0') {
                ILOG(isslogger, logging::INFO, fmt::format("tohost send '{}'", io_buf.str()));
                io_buf.str("");
            } else
                io_buf << buf[i];
        }

        // Not sure what the correct return value should be
        uint8_t ret_val = 1;
        if(fromhost != std::numeric_limits<uint64_t>::max())
            if(aif->write({address_type::LOGICAL, access_type::DEBUG_WRITE, mem_type, fromhost}, 1, &ret_val) != iss::Ok) {
                ILOG(isslogger, logging::ERR, "Fromhost write went wrong");
                return iss::Err;
            }
        return iss::Ok;
    }

    constexpr bool has_compressed() { return traits<BASE>::MISA_VAL & 0b0100; }

    constexpr reg_t get_pc_mask() { return has_compressed() ? (reg_t)~1 : (reg_t)~3; }

    void print_disass_output(uint64_t pc, std::string const& string, bool printpc) {
        static CONSTEXPR char const* fmt_str =
            sizeof(reg_t) == 4 ? "0x{:08x}    {:40} [p:{};s:0x{:02x};i:{};c:{}]" : "0x{:012x}    {:40} [p:{};s:0x{:04x};i:{};c:{}]";
        if(printpc) {
            CLOG(INFO, disass) << fmt::format(fmt_str, pc, string, lvl[this->reg.PRIV], (reg_t)this->state.mstatus, this->reg.icount,
                                              this->reg.cycle + cycle_offset);
        } else {
            CLOG(INFO, disass) << string;
        }
    };

    void register_csr(unsigned addr, rd_csr_f f) { csr_rd_cb[addr] = f; }
    void register_csr(unsigned addr, wr_csr_f f) { csr_wr_cb[addr] = f; }
    void register_csr(unsigned addr, rd_csr_f rdf, wr_csr_f wrf) {
        csr_rd_cb[addr] = rdf;
        csr_wr_cb[addr] = wrf;
    }
    void unregister_csr_rd(unsigned addr) { csr_rd_cb.erase(addr); }
    void unregister_csr_wr(unsigned addr) { csr_wr_cb.erase(addr); }

    bool debug_mode_active() { return this->reg.PRIV & 0x4; }

    const reg_t& get_mhartid() const { return mhartid_reg; }
    void set_mhartid(reg_t mhartid) { mhartid_reg = mhartid; };

    void add_debug_csrs() {
        this->csr_wr_cb[dscratch0] = MK_CSR_WR_CB(write_dscratch);
        this->csr_rd_cb[dscratch0] = MK_CSR_RD_CB(read_debug);
        this->csr_wr_cb[dscratch1] = MK_CSR_WR_CB(write_dscratch);
        this->csr_rd_cb[dscratch1] = MK_CSR_RD_CB(read_debug);
        this->csr_wr_cb[dpc] = MK_CSR_WR_CB(write_dpc);
        this->csr_rd_cb[dpc] = MK_CSR_RD_CB(read_dpc);
        this->csr_wr_cb[dcsr] = MK_CSR_WR_CB(write_dcsr);
        this->csr_rd_cb[dcsr] = MK_CSR_RD_CB(read_debug);
    }

    std::array<const uint64_t, 4> mie_mip_mask = {{
        (std::numeric_limits<uint64_t>::max() & ~0xffffULL) | 0b000100010001U, // U mode
        (std::numeric_limits<uint64_t>::max() & ~0xffffULL) | 0b001100110011U, // S mode
        (std::numeric_limits<uint64_t>::max() & ~0xffffULL) | 0b011101110111U, // H mode
        (std::numeric_limits<uint64_t>::max() & ~0xffffULL) | 0b111111111111U  // M mode
    }};

    iss::status read_csr(unsigned addr, reg_t& val) {
        if(addr >= csr.size()) {
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        auto req_priv_lvl = (addr >> 8) & 0x3;
        if(this->reg.PRIV < req_priv_lvl) { // not having required privileges
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        auto it = csr_rd_cb.find(addr);
        if(it == csr_rd_cb.end() || !it->second) { // non existent register
            return iss::Err;
        }
        return it->second(addr, val);
    }

    iss::status write_csr(unsigned addr, reg_t val) {
        if(addr >= csr.size()) {
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        auto req_priv_lvl = (addr >> 8) & 0x3;
        if(this->reg.PRIV < req_priv_lvl) { // not having required privileges
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        if((addr & 0xc00) == 0xc00) { // writing to read-only region
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        auto it = csr_wr_cb.find(addr);
        if(it == csr_wr_cb.end() || !it->second) { // non existent register
            this->reg.trap_state = (1U << 31) | traits<BASE>::RV_CAUSE_ILLEGAL_INSTRUCTION << 16;
            return iss::Err;
        }
        return it->second(addr, val);
    }

    iss::status read_null(unsigned addr, reg_t& val) {
        val = 0;
        return iss::Ok;
    }

    iss::status write_null(unsigned addr, reg_t val) { return iss::status::Ok; }

    iss::status read_plain(unsigned addr, reg_t& val) {
        val = csr[addr];
        return iss::Ok;
    }

    iss::status write_plain(unsigned addr, reg_t val) {
        csr[addr] = val;
        return iss::Ok;
    }

    iss::status read_cycle(unsigned addr, reg_t& val) {
        auto cycle_val = this->reg.cycle + cycle_offset;
        if(addr == mcycle || addr == cycle) {
            val = static_cast<reg_t>(cycle_val);
        } else if(addr == mcycleh || addr == cycleh) {
            val = static_cast<reg_t>(cycle_val >> 32);
        } else {
            return iss::Err;
        }
        return iss::Ok;
    }

    iss::status write_cycle(unsigned addr, reg_t val) {
        if(sizeof(typename traits<BASE>::reg_t) != 4) {
            mcycle_csr = static_cast<uint64_t>(val);
        } else {
            if(addr == mcycle) {
                mcycle_csr = (mcycle_csr & 0xffffffff00000000) + val;
            } else {
                mcycle_csr = (static_cast<uint64_t>(val) << 32) + (mcycle_csr & 0xffffffff);
            }
        }
        cycle_offset = mcycle_csr - this->reg.cycle; // TODO: relying on wrap-around
        return iss::Ok;
    }

    iss::status read_instret(unsigned addr, reg_t& val) {
        if((addr & 0xff) == (minstret & 0xff)) {
            val = static_cast<reg_t>(this->reg.instret);
        } else if((addr & 0xff) == (minstreth & 0xff)) {
            val = static_cast<reg_t>(this->reg.instret >> 32);
        }
        return iss::Ok;
    }

    iss::status write_instret(unsigned addr, reg_t val) {
        if(sizeof(typename traits<BASE>::reg_t) != 4) {
            this->reg.instret = static_cast<uint64_t>(val);
        } else {
            if((addr & 0xff) == (minstret & 0xff)) {
                this->reg.instret = (this->reg.instret & 0xffffffff00000000) + val;
            } else {
                this->reg.instret = (static_cast<uint64_t>(val) << 32) + (this->reg.instret & 0xffffffff);
            }
        }
        this->reg.instret--;
        return iss::Ok;
    }

    iss::status read_time(unsigned addr, reg_t& val) {
        uint64_t time_val = this->reg.cycle / (100000000 / 32768 - 1); //-> ~3052;
        if(addr == time) {
            val = static_cast<reg_t>(time_val);
        } else if(addr == timeh) {
            if(sizeof(typename traits<BASE>::reg_t) != 4)
                return iss::Err;
            val = static_cast<reg_t>(time_val >> 32);
        }
        return iss::Ok;
    }

    iss::status read_cause(unsigned addr, reg_t& val) {
        val = this->csr[addr] & ((1UL << (traits<BASE>::XLEN - 1)) | (mcause_max_irq - 1));
        return iss::Ok;
    }

    iss::status write_cause(unsigned addr, reg_t val) {
        auto mask = ((1UL << (traits<BASE>::XLEN - 1)) | (mcause_max_irq - 1));
        this->csr[addr] = (val & mask) | (this->csr[addr] & ~mask);
        return iss::Ok;
    }

    iss::status read_tvec(unsigned addr, reg_t& val) {
        val = csr[addr] & ~2;
        return iss::Ok;
    }

    iss::status read_hartid(unsigned addr, reg_t& val) {
        val = mhartid_reg;
        return iss::Ok;
    }

    iss::status write_epc(unsigned addr, reg_t val) {
        csr[addr] = val & get_pc_mask();
        return iss::Ok;
    }

    iss::status write_dcsr(unsigned addr, reg_t val) {
        if(!debug_mode_active())
            return iss::Err;
        //                  +-------------- ebreakm
        //                  |   +---------- stepi
        //                  |   |  +++----- cause
        //                  |   |  |||   +- step
        csr[addr] = val & 0b1000100111000100U;
        return iss::Ok;
    }

    iss::status read_debug(unsigned addr, reg_t& val) {
        if(!debug_mode_active())
            return iss::Err;
        val = csr[addr];
        return iss::Ok;
    }

    iss::status write_dscratch(unsigned addr, reg_t val) {
        if(!debug_mode_active())
            return iss::Err;
        csr[addr] = val;
        return iss::Ok;
    }

    iss::status read_dpc(unsigned addr, reg_t& val) {
        if(!debug_mode_active())
            return iss::Err;
        val = this->reg.DPC;
        return iss::Ok;
    }

    iss::status write_dpc(unsigned addr, reg_t val) {
        if(!debug_mode_active())
            return iss::Err;
        this->reg.DPC = val;
        return iss::Ok;
    }

    iss::status read_fcsr(unsigned addr, reg_t& val) {
        switch(addr) {
        case 1: // fflags, 4:0
            val = bit_sub<0, 5>(this->get_fcsr());
            break;
        case 2: // frm, 7:5
            val = bit_sub<5, 3>(this->get_fcsr());
            break;
        case 3: // fcsr
            val = this->get_fcsr();
            break;
        default:
            return iss::Err;
        }
        return iss::Ok;
    }

    iss::status write_fcsr(unsigned addr, reg_t val) {
        switch(addr) {
        case 1: // fflags, 4:0
            this->set_fcsr((this->get_fcsr() & 0xffffffe0) | (val & 0x1f));
            break;
        case 2: // frm, 7:5
            this->set_fcsr((this->get_fcsr() & 0xffffff1f) | ((val & 0x7) << 5));
            break;
        case 3: // fcsr
            this->set_fcsr(val & 0xff);
            break;
        default:
            return iss::Err;
        }
        return iss::Ok;
    }

    iss::status read_vstart(unsigned addr, reg_t& val) {
        val = this->get_vstart();
        return iss::Ok;
    }

    iss::status write_vstart(unsigned addr, reg_t val) {
        this->set_vstart(val);
        return iss::Ok;
    }

    iss::status read_vxsat(unsigned addr, reg_t& val) {
        val = this->get_vxsat();
        return iss::Ok;
    }

    iss::status write_vxsat(unsigned addr, reg_t val) {
        this->set_vxsat(val & 1);
        csr[vcsr] = (~1ULL & csr[vcsr]) | (val & 1);
        return iss::Ok;
    }

    iss::status read_vxrm(unsigned addr, reg_t& val) {
        val = this->get_vxrm();
        return iss::Ok;
    }

    iss::status write_vxrm(unsigned addr, reg_t val) {
        this->set_vxrm(val & 0b11);
        csr[vcsr] = (~0b110ULL & csr[vcsr]) | ((val & 0b11) << 1);
        return iss::Ok;
    }

    iss::status read_vcsr(unsigned addr, reg_t& val) {
        val = csr[vcsr];
        return iss::Ok;
    }

    iss::status write_vcsr(unsigned addr, reg_t val) {
        csr[vcsr] = val;
        return iss::Ok;
    }

    iss::status read_vl(unsigned addr, reg_t& val) {
        val = this->get_vl();
        return iss::Ok;
    }

    iss::status read_vtype(unsigned addr, reg_t& val) {
        val = this->get_vtype();
        return iss::Ok;
    }

    iss::status read_vlenb(unsigned addr, reg_t& val) {
        val = traits<BASE>::V_REGS_SIZE;
        return iss::Ok;
    }

    priv_if<reg_t> get_priv_if() {
        return priv_if<reg_t>{
            .read_csr = [this](unsigned addr, reg_t& val) -> iss::status { return read_csr(addr, val); },
            .write_csr = [this](unsigned addr, reg_t val) -> iss::status { return write_csr(addr, val); },
            .get_csr = [this](unsigned addr) -> reg_t { return csr.at(addr); },
            .set_csr = [this](unsigned addr, reg_t val) -> void { csr.at(addr) = val; },
            .exec_htif = [this](uint8_t const* data, unsigned length) -> iss::status { return execute_htif(data, length); },
            .raise_trap =
                [this](uint16_t trap_id, uint16_t cause, reg_t fault_data) {
                    if(trap_id == 1) {
                        this->reg.pending_trap = 0x80ULL << 24 | cause << 16 | 1;
                    } else {
                        this->reg.trap_state = 0x80ULL << 24 | (cause << 16) | trap_id;
                        this->fault_data = fault_data;
                    }
                },
            .csr_rd_cb{this->csr_rd_cb},
            .csr_wr_cb{this->csr_wr_cb},
            .state{this->state},
            .PRIV{this->reg.PRIV},
            .PC{this->reg.PC},
            .tohost{this->tohost},
            .fromhost{this->fromhost},
            .max_irq{mcause_max_irq}};
    }

    iss::status execute_htif(uint8_t const* data, unsigned length) {
        reg_t cur_data{0};
        memcpy(&cur_data, data, length);
        // according to https://github.com/riscv-software-src/riscv-isa-sim/issues/364#issuecomment-607657754:
        // Extract Device (bits 63:56)
        uint8_t device = traits<BASE>::XLEN == 32 ? 0 : (cur_data >> 56) & 0xFF;
        // Extract Command (bits 55:48)
        uint8_t command = traits<BASE>::XLEN == 32 ? 0 : (cur_data >> 48) & 0xFF;
        // Extract payload (bits 47:0)
        uint64_t payload_data = cur_data & 0xFFFFFFFFFFFFULL;
        if(payload_data & 1) {
            if(payload_data & ~1) {
                ILOG(isslogger, logging::FATAL,
                     fmt::format("this->tohost value is 0x{:x} ({}), stopping simulation", payload_data, payload_data));
            } else {
                ILOG(isslogger, logging::INFO,
                     fmt::format("this->tohost value is 0x{:x} ({}), stopping simulation", payload_data, payload_data));
            }
            this->reg.trap_state = std::numeric_limits<uint32_t>::max();
            this->interrupt_sim = payload_data;
            return iss::Ok;
        } else if(device == 0 && command == 0) {
            std::array<uint64_t, 8> loaded_payload;
            if(memory.rd_mem({address_type::LOGICAL, access_type::DEBUG_READ, traits<BASE>::MEM, payload_data}, 8 * sizeof(uint64_t),
                             reinterpret_cast<uint8_t*>(loaded_payload.data())) == iss::Err)
                ILOG(isslogger, logging::ERR, "Syscall read went wrong");
            uint64_t syscall_num = loaded_payload.at(0);
            if(syscall_num == 64) { // SYS_WRITE
                return this->execute_sys_write(this, loaded_payload, traits<BASE>::MEM);
            } else {
                ILOG(isslogger, logging::ERR,
                     fmt::format("this->tohost syscall with number 0x{:x} ({}) not implemented", syscall_num, syscall_num));
                this->reg.trap_state = std::numeric_limits<uint32_t>::max();
                this->interrupt_sim = payload_data;
                return iss::Ok;
            }
        } else {
            ILOG(isslogger, logging::ERR,
                 fmt::format("this->tohost functionality not implemented for device {} and command {}", device, command));
            this->reg.trap_state = std::numeric_limits<uint32_t>::max();
            this->interrupt_sim = payload_data;
            return iss::Ok;
        }
    }

    mem::memory_hierarchy memories;

    mem::memory_if get_mem_if() override {
        assert(false || "This function should never be called");
        return mem::memory_if{};
    }

    void set_next(mem::memory_if mem_if) override { memory = mem_if; };

    //! Delegates interrupt arbitration to the CLIC while it is in CLIC mode (see clic_if::in_clic_mode()), the regular
    //! mip/mie arbitration of check_interrupt() applies otherwise.
    void set_clic_ctrl(mem::clic_if* c) { clic_ctrl = c; }

    void set_max_irq_num(unsigned i) { mcause_max_irq = std::max(1u << util::ilog2(i), 16u); }

    void set_clint_irq_num(unsigned num) {
        assert(num <= max_clint_irq_num && "CLINT irq count exceeds what the hart supports");
        clint_custom_irq_mask = num >= 64 ? std::numeric_limits<uint64_t>::max() : (1ULL << num) - 1;
        // mcause needs to be able to hold the highest irq number
        while(mcause_max_irq < num)
            mcause_max_irq <<= 1;
    }
    // This resolves ambiguity between the methods inherited from arch_if and memory_elem
    checkpoint_if* get_checkpoint_if() override { return nullptr; }

protected:
    util::InstanceLogger<logging::dbt_rise_iss> isslogger;
    hart_state<reg_t> state;

    mem::memory_if memory;
    struct riscv_instrumentation_if : public iss::instrumentation_if {

        riscv_instrumentation_if(riscv_hart_common<BASE>& arch)
        : arch(arch) {}
        /**
         * get the name of this architecture
         *
         * @return the name of this architecture
         */
        const std::string core_type_name() const override { return traits<BASE>::core_type; }

        uint64_t get_pc() override { return arch.reg.PC; }

        uint64_t get_next_pc() override { return arch.reg.NEXT_PC; }

        uint64_t get_instr_word() override { return arch.reg.instruction; }

        uint64_t get_instr_count() override { return arch.reg.icount; }

        uint64_t get_pending_traps() override { return arch.reg.trap_state; }

        uint64_t get_total_cycles() override { return arch.reg.cycle + arch.cycle_offset; }

        void update_last_instr_cycles(unsigned cycles) override { arch.cycle_offset += cycles - 1; }

        bool is_branch_taken() override { return arch.reg.last_branch; }

        unsigned get_reg_num() override { return traits<BASE>::NUM_REGS; }

        unsigned get_reg_size(unsigned num) override { return traits<BASE>::reg_bit_widths[num]; }

        std::unordered_map<std::string, uint64_t> const& get_symbol_table(std::string name) override { return arch.symbol_table; }

        unsigned get_core_id() override { return arch.mhartid_reg; };
        riscv_hart_common<BASE>& arch;
    };

    friend struct riscv_instrumentation_if;
    riscv_instrumentation_if instr_if;

    instrumentation_if* get_instrumentation_if() override { return &instr_if; };

    using csr_type = std::array<typename traits<BASE>::reg_t, 1ULL << 12>;
    csr_type csr{0};

    std::unordered_map<unsigned, rd_csr_f> csr_rd_cb;
    std::unordered_map<unsigned, wr_csr_f> csr_wr_cb;

    reg_t mhartid_reg{0x0};
    uint64_t mcycle_csr{0};
    uint64_t minstret_csr{0};
    uint64_t mie_csr{0};
    uint64_t mip_csr{0};
    uint64_t mideleg_csr{0};
    uint64_t sie_csr{0};
    uint64_t sip_csr{0};
    uint64_t sideleg_csr{0};
    reg_t fault_data{0};
    std::unordered_map<uint64_t, uint8_t> atomic_reservation;
    int64_t cycle_offset{0};
    int64_t instret_offset{0};
    semihosting_cb_t<reg_t> semihosting_cb;
    unsigned mcause_max_irq{traits<BASE>::XLEN};
    // AIA adds mieh/miph on RV32, so a hart with FEAT_AIA may raise this to 64
    unsigned max_clint_irq_num{traits<BASE>::XLEN};
    uint64_t clint_custom_irq_mask{0xffff};
    // external interrupt arbiter, used instead of mip/mie while in CLIC mode
    mem::clic_if* clic_ctrl{nullptr};
};

template <typename CORE> struct checkpoint_impl : checkpoint_if {
    explicit checkpoint_impl(CORE& hart)
    : hart(hart) {}

    struct snapshot {
        void* operator new(std::size_t) { return util::pool_allocator<sizeof(snapshot)>::get().allocate(); }

        void operator delete(void* ptr) { util::pool_allocator<sizeof(snapshot)>::get().free(ptr); }

        CORE& hart;
        decltype(std::declval<typename CORE::core>().reg) registers;
        hart_state<typename CORE::reg_t> state;
        typename CORE::csr_type csr;
        std::unordered_map<uint64_t, uint8_t> atomic_reservation;
        uint64_t mcycle_csr, minstret_csr, mie_csr, mip_csr;
        uint64_t mideleg_csr, sie_csr, sip_csr, sideleg_csr;
        typename CORE::reg_t fault_data;
        int64_t cycle_offset, instret_offset;
        checkpoint_hndl memory;

        explicit snapshot(CORE& hart)
        : hart(hart)
        , registers(hart.reg)
        , state(hart.state)
        , csr(hart.csr)
        , atomic_reservation(hart.atomic_reservation)
        , mcycle_csr(hart.mcycle_csr)
        , minstret_csr(hart.minstret_csr)
        , mie_csr(hart.mie_csr)
        , mip_csr(hart.mip_csr)
        , mideleg_csr(hart.mideleg_csr)
        , sie_csr(hart.sie_csr)
        , sip_csr(hart.sip_csr)
        , sideleg_csr(hart.sideleg_csr)
        , fault_data(hart.fault_data)
        , cycle_offset(hart.cycle_offset)
        , instret_offset(hart.instret_offset)
        , memory(hart.memories.create()) {}

        snapshot() = delete;

        snapshot(snapshot const&) = delete;

        snapshot(snapshot&& o)
        : hart(o.hart)
        , registers(o.hart.reg)
        , state(o.hart.state)
        , csr(o.hart.csr)
        , atomic_reservation(o.hart.atomic_reservation)
        , mcycle_csr(o.hart.mcycle_csr)
        , minstret_csr(o.hart.minstret_csr)
        , mie_csr(o.hart.mie_csr)
        , mip_csr(o.hart.mip_csr)
        , mideleg_csr(o.hart.mideleg_csr)
        , sie_csr(o.hart.sie_csr)
        , sip_csr(o.hart.sip_csr)
        , sideleg_csr(o.hart.sideleg_csr)
        , fault_data(o.hart.fault_data)
        , cycle_offset(o.hart.cycle_offset)
        , instret_offset(o.hart.instret_offset)
        , memory(std::exchange(o.memory, 0)) {}

        snapshot& operator=(snapshot const&) = delete;

        snapshot& operator=(snapshot&&) = delete;

        ~snapshot() {
            if(memory)
                hart.memories.drop(memory);
        }

        void restore() const {
            auto res = hart.memories.restore(memory);
            assert(res && "hart.memories.restore(memory)");
            hart.reg = registers;
            hart.state = state;
            hart.csr = csr;
            hart.atomic_reservation = atomic_reservation;
            hart.mcycle_csr = mcycle_csr;
            hart.minstret_csr = minstret_csr;
            hart.mie_csr = mie_csr;
            hart.mip_csr = mip_csr;
            hart.mideleg_csr = mideleg_csr;
            hart.sie_csr = sie_csr;
            hart.sip_csr = sip_csr;
            hart.sideleg_csr = sideleg_csr;
            hart.fault_data = fault_data;
            hart.cycle_offset = cycle_offset;
            hart.instret_offset = instret_offset;
        }
    };

    checkpoint_hndl create() override {
        snapshots.try_emplace(++handle, std::make_unique<snapshot>(hart));
        return handle;
    }

    bool restore(checkpoint_hndl handle) override {
        auto it = snapshots.find(handle);
        if(it == snapshots.end())
            return false;
        it->second->restore();
        return true;
    }

    bool drop(checkpoint_hndl handle) override {
        auto it = snapshots.find(handle);
        if(it == snapshots.end())
            return false;
        snapshots.erase(it);
        return true;
    }

    CORE& hart;
    checkpoint_hndl handle{0};
    std::unordered_map<checkpoint_hndl, std::unique_ptr<snapshot>> snapshots;
};
} // namespace arch
} // namespace iss

#endif
