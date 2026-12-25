#pragma once
#include "mflashkv/ascend.hpp"
#include "shmem.h"
#include <acl/acl.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

void check(int rc, const char* action)
{
    if (rc) throw std::runtime_error(std::string(action) + ": " + std::to_string(rc));
}

uint64_t parse_block(const char* text)
{
    uint64_t block;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, block);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("BLOCK must be an unsigned decimal block number");
    return block;
}

struct BatchStorage {
    mflashkv::IoBatch batch;
    mflashkv::IoRequest request;
    mflashkv::IoStatus result;
    uint32_t count;
    alignas(64) uint8_t page[mflashkv::kBlockBytes];
};

void transfer(mflashkv::Operation operation, char** args, uint64_t block, void* storage,
              BatchStorage* device, aclrtStream stream)
{
    using namespace mflashkv;
    mflashkv_urma_endpoint endpoint{};
    if (!std::ifstream(args[0], std::ios::binary).read(reinterpret_cast<char*>(&endpoint), sizeof(endpoint)))
        throw std::runtime_error("cannot read target endpoint");

    ascend::LinkOptions options{};
    options.cpu_device = args[1];
    options.physical_device = std::stoul(args[2]);
    options.source_eid = args[3];
    const char* file = args[5];

    BatchStorage host{};
    if (operation == Operation::Write) {
        std::ifstream input(file, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(host.page), sizeof(host.page)) || input.peek() != EOF)
            throw std::runtime_error("input must contain exactly one 4 KiB block");
    }

    ascend::IoLink link{};
    check(ascend::open_link(options, endpoint, storage, &link), "open link");
    host.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
    host.count = 1;
    host.request = {block, device->page, 0};
    check(aclrtMemcpy(device, sizeof(host), &host, sizeof(host), ACL_MEMCPY_HOST_TO_DEVICE), "upload batch");
    check(ascend::submit_batches(&device->batch, 1, stream, operation), "submit");
    check(ascend::finish_batches(&device->batch, 1, stream), "finish");
    check(aclrtSynchronizeStream(stream), "wait for I/O");
    check(ascend::close_link(&link), "close link");
    check(aclrtMemcpy(&host, sizeof(host), device, sizeof(host), ACL_MEMCPY_DEVICE_TO_HOST), "download result");
    if (host.result.code != IoCode::Success)
        throw std::runtime_error("I/O failed: code=" + std::to_string(unsigned(host.result.code)) +
                                 " sct=" + std::to_string(host.result.nvme_sct) +
                                 " sc=" + std::to_string(host.result.nvme_sc));
    if (operation == Operation::Read) {
        std::ofstream output(file, std::ios::binary);
        output.write(reinterpret_cast<const char*>(host.page), sizeof(host.page));
        output.close();
        if (!output) throw std::runtime_error("cannot write output block");
    }
}

int run_block_io(mflashkv::Operation operation, int argc, char** argv)
try {
    if (argc != 10) {
        std::fprintf(stderr, "usage: %s RANK DEVICE BOOTSTRAP_URI ENDPOINT CPU_UDMA PHYSICAL_DEVICE NPU_EID BLOCK FILE\n", argv[0]);
        return 2;
    }
    const uint64_t block = parse_block(argv[8]);
    int rank = std::stoi(argv[1]);
    if (rank != 0 && rank != 1) throw std::runtime_error("rank must be 0 or 1");
    check(aclInit(nullptr), "initialize ACL");
    check(aclrtSetDevice(std::stoi(argv[2])), "set device");
    aclrtStream stream;
    check(aclrtCreateStream(&stream), "create stream");

    aclshmemx_uniqueid_t id{};
    aclshmemx_init_attr_t attr{};
    attr.my_pe = rank;
    attr.n_pes = 2;
    attr.local_mem_size = 16u << 20;
    attr.comm_args = &id;
    if (std::strlen(argv[3]) >= sizeof(attr.ip_port)) throw std::runtime_error("bootstrap URI too long");
    std::strcpy(attr.ip_port, argv[3]);
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    check(aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr), "initialize ACLSHMEM");

    void* storage = aclshmem_malloc(mflashkv::ascend::link_storage_bytes());
    auto* device = static_cast<BatchStorage*>(aclshmem_malloc(sizeof(BatchStorage)));
    if (!storage || !device) {
        std::fprintf(stderr, "cannot allocate symmetric HBM\n");
        aclshmem_global_exit(1);
        std::_Exit(1);
    }
    aclshmem_barrier_all();
    if (rank == 0) {
        try {
            transfer(operation, argv + 4, block, storage, device, stream);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            // An interrupted transfer may still own the pages. Terminate both
            // ranks without freeing symmetric memory underneath that queue.
            aclshmem_global_exit(1);
            std::_Exit(1);
        }
    }
    aclshmem_barrier_all();
    aclshmem_free(device);
    aclshmem_free(storage);
    check(aclshmem_finalize(), "finalize ACLSHMEM");
    check(aclrtDestroyStream(stream), "destroy stream");
    check(aclFinalize(), "finalize ACL");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}

} // namespace
