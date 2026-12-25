#pragma once
#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"

namespace mflashkv::ascend {
constexpr unsigned depth = 256;
constexpr unsigned page_bytes = kBlockBytes;
using Request = IoRequest;
using Status = IoStatus;
using Result = IoCode;

struct alignas(64) Doorbell {
    uint32_t value;
};
struct Geometry {
    uint64_t first_block, block_count;
    uint32_t nsid, qid, lba_bytes;
    uint64_t slot_dma[depth];
};

// Private per-link state. The staging and readback areas are local UDMA operands.
struct Link {
    Geometry geometry;
    uint32_t tail, head, phase, next_cid;
    uint32_t batch_count, count, base_cid, opcode, fault;
    alignas(64) nvme::Command staging[depth];
    alignas(64) nvme::Completion snapshot[depth];
    Doorbell doorbell;
    alignas(64) uint32_t ordering_word;
};
int initialize_link(Link& image, const Geometry& geometry, uint16_t first_cid = 0);
} // namespace mflashkv::ascend
