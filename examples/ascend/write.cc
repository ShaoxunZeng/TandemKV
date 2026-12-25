#include "block_io.hpp"

int main(int argc, char** argv)
{
    return run_block_io(mflashkv::Operation::Write, argc, argv);
}
