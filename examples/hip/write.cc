#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: write RUN_DIRECTORY GPU HCA BLOCK_ID INPUT_FILE\n");
        return 2;
    }
    example::Session session;
    uint8_t block[kBlockBytes];
    int exit_code = 0;
    try {
        std::ifstream source(argv[5], std::ios::binary);
        if (!source)
            throw std::runtime_error(std::string("Cannot open ") + argv[5]);
        if (!source.read(reinterpret_cast<char*>(block), sizeof(block)) || source.peek() != EOF ||
            source.bad())
            throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");

        session.open(argv);
        example::check(
            hipMemcpyAsync(session.page, block, sizeof(block), hipMemcpyHostToDevice, session.stream));
        session.run(Operation::Write);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
