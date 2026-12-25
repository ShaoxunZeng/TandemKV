#pragma once
#include "mflashkv/batch.hpp"

namespace mflashkv::musa::detail {
// Only the batch leader uses this list. Entries are wave-relative slots and
// can arrive in any order; they remain Pending until the chain is confirmed.
struct PendingReads {
    uint16_t* slots;
    IoStatus* results = nullptr;
    unsigned count = 0;

#if defined(__MUSACC__)
    __host__ __device__
#endif
    void settle(IoCode code) {
        for (unsigned i = 0; i < count; ++i)
            results[slots[i]] = {code};
        count = 0;
    }
};
#if defined(__MUSACC__)
__host__ __device__
#endif
inline void fail_pending(IoStatus* results, unsigned count) {
    for (unsigned i = 0; i < count; ++i)
        if (results[i].code == IoCode::Pending)
            results[i] = {IoCode::TransportError};
}
} // namespace mflashkv::musa::detail
