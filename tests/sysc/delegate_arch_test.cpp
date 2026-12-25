#include <gtest/gtest.h>
#include <iss/arch/riscv_hart_m_p.h>
#include <iss/arch/rv32imac.h>

namespace {

using namespace iss;

class test_hart : public arch::riscv_hart_m_p<arch::rv32imac> {
public:
    void rebind_read() { rd_func = util::delegate<rd_func_sig>::from<test_hart, &test_hart::read_replacement>(this); }

    void replace_disassembly() {
        disass_func = decltype(disass_func)::from<test_hart, &test_hart::record_replacement>(this);
    }

    void set_callbacks(bool enabled) {
        if(enabled) {
            disass_func = decltype(disass_func)::from<test_hart, &test_hart::record_disassembly>(this);
            unknown_instr_cb = decltype(unknown_instr_cb)::from<test_hart, &test_hart::handle_instruction>(this);
        } else {
            disass_func.reset();
            unknown_instr_cb.reset();
        }
    }

    unsigned reads{0};
    unsigned traces{0};
    uint64_t trace_pc{0};
    bool trace_has_pc{false};
    std::string trace_text;
    bool accept_instruction{true};

private:
    status read_replacement(const addr_t& addr, unsigned length, uint8_t* data) {
        ++reads;
        EXPECT_EQ(addr.type, address_type::PHYSICAL);
        EXPECT_EQ(addr.access, access_type::DEBUG_READ);
        EXPECT_EQ(addr.space, 11u);
        EXPECT_EQ(addr.val, 0x1234u);
        EXPECT_EQ(length, 1u);
        *data = 0x67;
        return NotSupported;
    }

    void record_disassembly(uint64_t pc, const std::string& text, bool has_pc) {
        ++traces;
        trace_pc = pc;
        trace_text = text;
        trace_has_pc = has_pc;
    }

    void record_replacement(uint64_t pc, const std::string& text, bool has_pc) {
        record_disassembly(pc, "replacement " + text, has_pc);
    }

    std::tuple<bool, uint64_t> handle_instruction(arch_if* core, uint64_t pc, std::size_t length, const uint8_t* data) {
        EXPECT_EQ(core, static_cast<arch_if*>(this));
        EXPECT_EQ(pc, 0x1234u);
        EXPECT_EQ(length, 1u);
        EXPECT_EQ(*data, 0x67u);
        return {accept_instruction, pc + 4};
    }
};

TEST(DelegateArchTest, DispatchesToInitialAndReplacementMemoryTargets) {
    test_hart hart;
    arch_if& arch = hart;
    constexpr auto memory = arch::traits<arch::rv32imac>::MEM;
    const addr_t read_addr{address_type::PHYSICAL, access_type::DEBUG_READ, memory, 0x1234};
    const addr_t write_addr{address_type::PHYSICAL, access_type::DEBUG_WRITE, memory, 0x1234};
    uint8_t value = 0xa5;
    ASSERT_EQ(arch.write(write_addr, 1, &value), Ok);
    value = 0;
    ASSERT_EQ(arch.read(read_addr, 1, &value), Ok);
    EXPECT_EQ(value, 0xa5u);

    hart.rebind_read();
    EXPECT_EQ(arch.read(read_addr.type, read_addr.access, 11, read_addr.val, 1, &value), NotSupported);
    EXPECT_EQ(value, 0x67u);
    EXPECT_EQ(hart.reads, 1u);
}

TEST(DelegateArchTest, ForwardsOptionalHooksAndAllowsClearingThem) {
    test_hart hart;
    arch_if& arch = hart;
    const uint8_t value = 0x67;
    auto unknown = [&] { return arch.handle_unknown_instruction(0x1234, 1, &value); };
    arch.disass_output("disabled");
    EXPECT_EQ(hart.traces, 0u);
    EXPECT_FALSE(arch.can_handle_unknown_instruction());
    EXPECT_FALSE(std::get<0>(unknown()));

    hart.set_callbacks(true);
    arch.disass_output(0x1234, "with pc");
    EXPECT_EQ(hart.trace_pc, 0x1234u);
    EXPECT_TRUE(hart.trace_has_pc);
    EXPECT_EQ(hart.trace_text, "with pc");
    arch.disass_output("without pc");
    EXPECT_EQ(hart.trace_pc, 0u);
    EXPECT_FALSE(hart.trace_has_pc);
    EXPECT_EQ(hart.trace_text, "without pc");
    EXPECT_TRUE(arch.can_handle_unknown_instruction());
    EXPECT_EQ(unknown(), std::make_tuple(true, uint64_t{0x1238}));
    hart.accept_instruction = false;
    EXPECT_EQ(unknown(), std::make_tuple(false, uint64_t{0x1238}));

    hart.replace_disassembly();
    arch.disass_output("callback");
    EXPECT_EQ(hart.trace_text, "replacement callback");
    hart.set_callbacks(false);
    arch.disass_output(0x1234, "disabled");
    EXPECT_EQ(hart.traces, 3u);
    EXPECT_FALSE(arch.can_handle_unknown_instruction());
    EXPECT_FALSE(std::get<0>(unknown()));
}

} // namespace
