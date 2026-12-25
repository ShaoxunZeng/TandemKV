#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "Usage: write RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID INPUT_FILE\n       write --local GPU INDEX QID BLOCK_ID INPUT_FILE\n");
        return 2;
    }
    example::Session session;
    uint8_t block[kBlockBytes];
    int exit_code = 0;
    try {
        std::ifstream source(argv[6], std::ios::binary);
        if (!source)
            throw std::runtime_error(std::string("Cannot open ") + argv[6]);
        if (!source.read(reinterpret_cast<char*>(block), sizeof(block)) || source.peek() != EOF ||
            source.bad())
            throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");

        session.open(argv);
        example::check(
            cudaMemcpyAsync(session.page, block, sizeof(block), cudaMemcpyHostToDevice, session.stream));
        session.run_graph([](const IoBatch* batch, cudaStream_t stream) {
            const int rc = mflashkv::cuda::submit_batches(batch, 1, stream, Operation::Write);
            return rc ? rc : mflashkv::cuda::finish_batches(batch, 1, stream);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
