#include "block_io.hpp"

int main(int argc, char** argv)
{
    return run_block_io(mflashkv::Operation::Read, argc, argv);
}
