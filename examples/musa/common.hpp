#pragma once
#include "mflashkv/musa.hpp"
#include <musa_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::musa;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(musaError_t rc) {
    if (rc != musaSuccess)
        throw std::runtime_error(musaGetErrorString(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}
template <class T> T number(const char* text) {
    const char* end = text + std::strlen(text);
    T value;
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error(std::string("Invalid decimal number: ") + text);
    return value;
}

struct Session {
    // Only the payload page needs NIC registration.
    struct Input {
        IoRequest request;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    uint8_t* page = nullptr;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;
    musaStream_t stream = nullptr;

    void open(char** argv) {
        const std::string dir = argv[1];
        const auto block_id = number<uint64_t>(argv[5]);
        io::ContextOptions options;
        options.gpu = number<int>(argv[2]);
        options.hca = argv[3];
        options.gid_index = number<int>(argv[4]);
        check(io::create_context(options, &context), "create_context");

        io::LinkOptions remote;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        mflashkv_endpoint peer{};
        check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        check(io::activate_link(&link), "activate_link");

        check(musaMalloc(&page, kBlockBytes));
        check(io::register_buffer(context, page, kBlockBytes, &buffer), "register_buffer");
        check(musaMalloc(&device, sizeof(Input)));
        input.request = {block_id, buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));
        check(musaMemcpyAsync(device, &input, sizeof(input), musaMemcpyHostToDevice, stream));
    }

    void run(Operation op) {
        check(io::submit_batches(&device->batch, 1, stream, op), "submit_batches");
        check(io::finish_batches(&device->batch, 1, stream), "finish_batches");
        check(musaMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), musaMemcpyDeviceToHost,
                              stream));
        check(musaStreamSynchronize(stream));
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));
        // The CQ acknowledgement can fail after a successful request.
        uint32_t fault;
        check(musaMemcpy(&fault, &link.device->state.fault, sizeof(fault), musaMemcpyDeviceToHost));
        if (fault)
            throw std::runtime_error("Link fault after I/O");
    }

    int close(int exit_code) {
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && musaStreamDestroy(stream) != musaSuccess)
            exit_code = 1;
        if (device && musaFree(device) != musaSuccess)
            exit_code = 1;
        if (page && musaFree(page) != musaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example
