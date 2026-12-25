/*******************************************************************************
 * Copyright (C) 2017 - 2026, MINRES Technologies GmbH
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
 *       alex@minres.com - initial API and implementation
 ******************************************************************************/

#ifndef _ISS_ARCH_DELEGATE_ARCH_IF_H_
#define _ISS_ARCH_DELEGATE_ARCH_IF_H_

#include <iss/arch_if.h>
#include <util/delegate.h>

namespace iss::arch {

class delegate_arch_if : public arch_if {
public:
    using arch_if::read;
    using arch_if::write;

    iss::status read(const addr_t& addr, unsigned length, uint8_t* data) final { return rd_func(addr, length, data); }

    iss::status write(const addr_t& addr, unsigned length, const uint8_t* data) final { return wr_func(addr, length, data); }

    void disass_output(uint64_t pc, const std::string& instr) override {
        if(disass_func)
            disass_func(pc, instr, true);
    }

    void disass_output(const std::string& instr) override {
        if(disass_func)
            disass_func(0, instr, false);
    }

    bool can_handle_unknown_instruction() override { return static_cast<bool>(unknown_instr_cb); }

    std::tuple<bool, uint64_t> handle_unknown_instruction(uint64_t addr, std::size_t len, const uint8_t* instr) override {
        if(unknown_instr_cb)
            return unknown_instr_cb(this, addr, len, instr);
        return {false, 0};
    }

protected:
    using rd_func_sig = iss::status(const addr_t&, unsigned, uint8_t*);
    using wr_func_sig = iss::status(const addr_t&, unsigned, const uint8_t*);
    util::delegate<rd_func_sig> rd_func{nullptr};
    util::delegate<wr_func_sig> wr_func{nullptr};
    util::delegate<unknown_instr_cb_t> unknown_instr_cb{nullptr};
    util::delegate<void(uint64_t, const std::string&, bool)> disass_func{nullptr};
};

} // namespace iss::arch

#endif // _ISS_ARCH_DELEGATE_ARCH_IF_H_
