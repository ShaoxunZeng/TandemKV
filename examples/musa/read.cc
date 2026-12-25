#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: read RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv);
        session.run(Operation::Read);

        uint8_t block[kBlockBytes];
        example::check(musaMemcpy(block, session.page, sizeof(block), musaMemcpyDeviceToHost));
        example::save(std::string(argv[1]) + "/block.bin", block, sizeof(block));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
