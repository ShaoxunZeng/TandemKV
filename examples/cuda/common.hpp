#pragma once
#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::cuda;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}

struct Session {
    // Only page is registered with the NIC. Each graph reads its metadata from device.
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
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    void open_roce(char** argv) {
        const std::string dir = argv[1];
        io::ContextOptions options;
        options.gpu = std::stoi(argv[2]);
        options.hca = argv[3];
        options.gid_index = std::stoi(argv[4]);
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

        check(cudaMalloc(&page, kBlockBytes));
        check(io::register_buffer(context, page, kBlockBytes, &buffer), "register_buffer");
    }
#endif

    template <class T> static T number(const char* text) {
        const char* end = text + std::strlen(text);
        T value;
        const auto parsed = std::from_chars(text, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error(std::string("Invalid decimal number: ") + text);
        return value;
    }

    void open(char** argv) {
        const auto block_id = number<uint64_t>(argv[5]);
        if (std::strcmp(argv[1], "--local") == 0) {
            io::LocalLinkOptions options;
            options.gpu = number<int>(argv[2]);
            options.index = number<uint32_t>(argv[3]);
            options.qid = number<uint32_t>(argv[4]);
            check(io::open_local_link(options, &link), "open_local_link");
            check(cudaMalloc(&page, kBlockBytes));
        } else {
#ifdef MFLASHKV_CUDA_LOCAL_ONLY
            throw std::runtime_error("Use --local with the local-only build");
#else
            open_roce(argv);
#endif
        }
        check(cudaMalloc(&device, sizeof(Input)));
        input.request = {block_id, page, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMemcpyAsync(device, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
    }

    template <class Enqueue> void run_graph(Enqueue enqueue) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const int rc = enqueue(&device->batch, stream);
        const auto capture = cudaStreamEndCapture(stream, &graph);
        check(rc, "submit/finish");
        check(capture);
        check(cudaGraphInstantiate(&exec, graph, 0));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), cudaMemcpyDeviceToHost,
                              stream));
        check(cudaStreamSynchronize(stream));
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));
    }

    int close(int exit_code) {
        if (exec && cudaGraphExecDestroy(exec) != cudaSuccess)
            exit_code = 1;
        if (graph && cudaGraphDestroy(graph) != cudaSuccess)
            exit_code = 1;
        int rc;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
        if (context)
            rc = io::close_context(&context);
        else
#endif
            rc = io::close_link(&link);
        if (rc) {
            std::fprintf(stderr, "close: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && cudaStreamDestroy(stream) != cudaSuccess)
            exit_code = 1;
        if (device && cudaFree(device) != cudaSuccess)
            exit_code = 1;
        if (page && cudaFree(page) != cudaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example
