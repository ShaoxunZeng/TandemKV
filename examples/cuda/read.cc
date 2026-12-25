#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    const bool local = argc > 1 && std::strcmp(argv[1], "--local") == 0;
    if (argc != (local ? 7 : 6)) {
        std::fprintf(stderr, "Usage: read RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID\n       read --local GPU INDEX QID BLOCK_ID OUTPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv);
        session.run_graph([](const IoBatch* batch, cudaStream_t stream) {
            const int rc = mflashkv::cuda::submit_batches(batch, 1, stream, Operation::Read);
            return rc ? rc : mflashkv::cuda::finish_batches(batch, 1, stream);
        });

        uint8_t block[kBlockBytes];
        example::check(cudaMemcpy(block, session.page, sizeof(block), cudaMemcpyDeviceToHost));
        example::save(local ? argv[6] : std::string(argv[1]) + "/block.bin", block, sizeof(block));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
