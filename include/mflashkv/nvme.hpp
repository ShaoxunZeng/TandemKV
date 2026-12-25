#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The NVMe wire implementation requires a little-endian host"
#endif

namespace mflashkv::nvme {
// Portable NVMe protocol layouts, not application request descriptors.
// All multi-byte fields are little endian.
struct alignas(16) Command {
    uint8_t opcode;
    uint8_t flags;
    uint16_t cid;
    uint32_t nsid;
    uint64_t reserved;
    uint64_t metadata;
    uint64_t prp1;
    uint64_t prp2;
    uint64_t slba;
    uint16_t nlb;
    uint16_t control;
    uint32_t dsmgmt;
    uint32_t reftag;
    uint16_t apptag;
    uint16_t appmask;
};
struct alignas(16) Completion {
    uint32_t result;
    uint32_t reserved;
    uint16_t sq_head;
    uint16_t sq_id;
    uint16_t cid;
    uint16_t status;
};
inline constexpr uint8_t kWrite = 0x01;
inline constexpr uint8_t kRead = 0x02;
inline constexpr uint16_t kForceUnitAccess = 1u << 14;
// NVMe Base advises against CID 0xffff and some controllers reject it.
// All backends allocate from [0, 65534] and use the same wrap arithmetic.
#if defined(__CUDACC__) || defined(__MUSACC__)
#define MFLASH_NVME_FN __host__ __device__
#elif defined(__CCE_AICORE__)
#define MFLASH_NVME_FN __aicore__
#elif defined(__HIP__)
// Spelled as attributes so this header does not depend on HIP include order.
#define MFLASH_NVME_FN __attribute__((host)) __attribute__((device))
#else
#define MFLASH_NVME_FN
#endif
MFLASH_NVME_FN inline uint16_t advance_cid(uint16_t cid, uint32_t count)
{
    return uint16_t((uint32_t(cid) + count) % 65535u);
}
MFLASH_NVME_FN inline uint32_t cid_slot(uint16_t cid, uint16_t base)
{
    return cid == 65535u ? 65535u : (uint32_t(cid) + 65535u - base) % 65535u;
}
MFLASH_NVME_FN inline uint32_t wave_size(uint32_t remaining, uint32_t depth)
{
    return remaining < depth ? remaining : depth - 1;
}
MFLASH_NVME_FN inline uint32_t ring_advance(uint32_t position, uint32_t count, uint32_t depth)
{
    return (position + count) % depth;
}

// The caller supplies a zero-initialized command or a previously filled R/W slot.
MFLASH_NVME_FN inline void fill_rw(
#if defined(__CCE_AICORE__)
    __gm__
#endif
    Command& cmd, uint8_t opcode, uint16_t cid, uint32_t nsid, uint64_t dma,
    uint64_t block, uint32_t lbas)
{
    cmd.opcode = opcode;
    cmd.cid = cid;
    cmd.nsid = nsid;
    cmd.prp1 = dma;
    cmd.slba = block * lbas;
    cmd.nlb = uint16_t(lbas - 1);
    cmd.control = opcode == kWrite ? kForceUnitAccess : 0;
}
#undef MFLASH_NVME_FN
static_assert(sizeof(Command) == 64 && sizeof(Completion) == 16);
static_assert(offsetof(Command, prp1) == 24 && offsetof(Command, slba) == 40);
static_assert(offsetof(Command, nlb) == 48 && offsetof(Command, control) == 50);
static_assert(offsetof(Completion, sq_head) == 8 && offsetof(Completion, status) == 14);
static_assert(std::is_trivially_copyable_v<Command>);
static_assert(std::is_trivially_copyable_v<Completion>);
} // namespace mflashkv::nvme
