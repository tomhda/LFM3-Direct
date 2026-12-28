// Shared by the kernels for several tokens (prompt.cc and prefill.cc), in which two cores form a pair.
#pragma once
#include "simd.h"

using A64 = aie::accum<accfloat, 64>;
#define NOINLINE static __attribute__((noinline))
#define INLINE_MEMBER __attribute__((always_inline))
#define NOINLINE_MEMBER __attribute__((noinline))
INLINE v64accfloat join(const A &a, const A &b) { return A64(aie::concat(a, b)); }

// Buffers between a core and a DMA channel. The locks are those of prompt_graph.py and prefill_graph.py:
// locks 48 to 63 are those of this tile, 32 to 47 those of the tile above, 0 to 15 those of the tile below.
template <int N> struct Ring {
  int32 *buffer[N];
  int32_t acquire, release, at;
  // Not inlined: Peano merges the address updates of many stores to one object and writes some of them to the wrong place.
  NOINLINE_MEMBER void locks(int32_t to_acquire, int32_t to_release) {
    acquire = to_acquire;
    release = to_release;
    at = 0;
  }
  INLINE_MEMBER int32 *take() {
    acquire_greater_equal(acquire, 1);
    int32 *p = buffer[at];
    at = at + 1 == N ? 0 : at + 1;
    return p;
  }
  INLINE_MEMBER void give() const { ::release(release, 1); }
};
