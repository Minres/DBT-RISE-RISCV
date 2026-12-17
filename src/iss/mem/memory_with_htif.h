/*******************************************************************************
 * Copyright (C) 2025 MINRES Technologies GmbH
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

#ifndef _MEMORY_WITH_HTIF_
#define _MEMORY_WITH_HTIF_

#include "iss/vm_types.h"
#include "memory_if.h"
#include <cstdlib>
#include <iss/arch/riscv_hart_common.h>
#include <iss/arch/traits.h>
#include <iss/vm_types.h>
#include <util/logging.h>
#include <util/sparse_array.h>

namespace iss {
namespace mem {
/**
 * @brief Sparse memory with host-target interface (HTIF) support.
 *
 * @note The effective size of the memory is limited to 16GiB. This is the maximum addressable range for a 32bit system.
 * For larger addresses a wrap around will happen.
 *
 * Maps instruction accesses to the main memory space while maintaining separate
 * storage for other address spaces. Accepts physical addresses or debug accesses,
 * allocates pages on writes, and returns random bytes for reads from unallocated
 * pages. Writes to the hart's tohost address invoke its HTIF handler.
 *
 * This is a leaf memory element and does not provide checkpoint support.
 *
 * @tparam PLAT Platform type providing register types and architecture traits.
 */
template <typename PLAT> struct memory_with_htif : public memory_elem {
    using this_class = memory_with_htif<PLAT>;
    using reg_t = typename PLAT::reg_t;
    // the maximum size of the embedded memory (16GiB)
    static constexpr uint64_t MAX_MEMORY_SIZE = 1ull << 34;

    memory_with_htif(arch::priv_if<reg_t> hart_if)
    : hart_if(hart_if) {}

    ~memory_with_htif() = default;

    memory_if get_mem_if() override {
        return memory_if{.rd_mem{util::delegate<rd_mem_func_sig>::from<this_class, &this_class::read_mem>(this)},
                         .wr_mem{util::delegate<wr_mem_func_sig>::from<this_class, &this_class::write_mem>(this)}};
    }

    void set_next(memory_if) override {
        // intentionally left empty, leaf element
    }

    checkpoint_if* get_checkpoint_if() override { return nullptr; }

private:
    iss::status read_mem(const iss::addr_t& addr, unsigned length, uint8_t* data) {
        assert((addr.type == iss::address_type::PHYSICAL || is_debug(addr.access)) &&
               "Only physical addresses are expected in memory_with_htif");
        mem_type& mem = addr.space == iss::arch::traits<PLAT>::IMEM ? memories[iss::arch::traits<PLAT>::MEM] : memories[addr.space];
        auto mem_size = addr.space == iss::arch::traits<PLAT>::IMEM ? arch::traits<PLAT>::mem_sizes[iss::arch::traits<PLAT>::MEM]
                                                                    : arch::traits<PLAT>::mem_sizes[addr.space];
        auto start_addr = addr.val;
        auto end_addr = start_addr + (length - 1);
        if(end_addr < start_addr /* 64bit wrap around */ || (start_addr + length) > mem_size)
            return iss::Err;
        start_addr &= MAX_MEMORY_SIZE - 1;
        for(size_t offset = 0; offset < length;) {
            const auto address = start_addr + offset;
            const auto page_offset = address & mem_type::PAGE_ADDR_MASK;
            const auto count = std::min<uint64_t>(length - offset, mem_type::PAGE_SIZE - page_offset);
            if(mem.is_allocated(address)) {
                const auto& page = mem(address / mem_type::PAGE_SIZE);
                std::copy_n(page.data() + page_offset, count, data + offset);
            } else {
                std::generate_n(data + offset, count, [] { return std::rand() % 256; });
            }
            offset += count;
        }
        return iss::Ok;
    }

    iss::status write_mem(const iss::addr_t& addr, unsigned length, uint8_t const* data) {
        assert((addr.type == iss::address_type::PHYSICAL || is_debug(addr.access)) &&
               "Only physical addresses are expected in memory_with_htif");
        mem_type& mem = addr.space == iss::arch::traits<PLAT>::IMEM ? memories[iss::arch::traits<PLAT>::MEM] : memories[addr.space];
        auto mem_size = addr.space == iss::arch::traits<PLAT>::IMEM ? arch::traits<PLAT>::mem_sizes[iss::arch::traits<PLAT>::MEM]
                                                                    : arch::traits<PLAT>::mem_sizes[addr.space];
        if(addr.val == hart_if.tohost) {
            return hart_if.exec_htif(data, length);
        }
        auto start_addr = addr.val;
        auto end_addr = start_addr + (length - 1);
        if(end_addr < start_addr /* 64bit wrap around */ || (start_addr + length) > mem_size)
            return iss::Err;
        start_addr &= MAX_MEMORY_SIZE - 1;
        for(size_t offset = 0; offset < length;) {
            const auto address = start_addr + offset;
            const auto page_offset = address & mem_type::PAGE_ADDR_MASK;
            const auto count = std::min<uint64_t>(length - offset, mem_type::PAGE_SIZE - page_offset);
            auto& page = mem(address / mem_type::PAGE_SIZE);
            std::copy_n(data + offset, count, page.data() + page_offset);
            offset += count;
        }
        return iss::Ok;
    }

protected:
    // Currently no type erasure for the sparse_array is available, so all memories
    // have the largest possible size. Memory footprint should still be small as it
    // a sparse array
    using mem_type = util::sparse_array < uint8_t,
          arch::traits<PLAT>::max_mem_size<MAX_MEMORY_SIZE ? arch::traits<PLAT>::max_mem_size : MAX_MEMORY_SIZE>;
    std::array<mem_type, arch::traits<PLAT>::mem_sizes.size()> memories{};
    arch::priv_if<reg_t> hart_if;
};
} // namespace mem
} // namespace iss
#endif // _MEMORY_WITH_HTIF_
