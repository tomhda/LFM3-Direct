// LFM3 on 16 cores. Each core multiplies its own rows; every core receives all results and keeps a full copy
// of the residual, so norms, SiLU and the short convolution need no other device.
#include "layout.h"
#include "simd.h"

// 32 rows. Weights are q + offset in 4 or 8 bits; 0x43qq is exactly 128 + q in bfloat16.
template <int Inputs, int Blocks, bool Six>
INLINE void product(const bfloat16 *__restrict x, const float *__restrict sums, const uint8_t *__restrict w, float *__restrict out) {
  const aie::vector<uint8, 64> top = aie::broadcast<uint8, 64>(0x43);
  const B one = all(1.0f);
  A t = load(out);
  for (int b = 0; b < Blocks; b++) {
    const B scale = aie::load_v<32>((const bfloat16 *)w);
    w += 64;
    A s = acc(aie::broadcast<float, 32>(sums[b]));
    for (int i = 0; i < 8; i++) chess_prepare_for_pipelining {
      if constexpr (Six) {
        const auto [a0, a1] = aie::interleave_zip(aie::load_v<64>(w), top, 1);
        s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
        s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
        x += 2;
      } else {
        const aie::vector<uint4, 128> q = aie::load_v<64>(w).template cast_to<uint4>();
        const auto [a0, a1] = aie::interleave_zip(q.template extract<64>(0).unpack(), top, 1);
        const auto [a2, a3] = aie::interleave_zip(q.template extract<64>(1).unpack(), top, 1);
        s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
        s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
        s = aie::mac(s, a2.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[2]));
        s = aie::mac(s, a3.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[3]));
        x += 4;
      }
      w += 64;
    }
    const B hi = s.to_vector<bfloat16>();
    s = aie::msc(s, hi, one);
    t = aie::mac(t, hi, scale);
    t = aie::mac(t, s.to_vector<bfloat16>(), scale);
  }
  aie::store_v(out, t.to_vector<float>());
}
static __attribute__((noinline)) void product4(const bfloat16 *x, const float *sums, const uint8_t *w, float *out) {
  product<32, 16, false>(x, sums, w, out);
}
static __attribute__((noinline)) void product6(const bfloat16 *x, const float *sums, const uint8_t *w, float *out) {
  product<16, 16, true>(x, sums, w, out);
}

extern "C" {
void init_state(const int32 *chunk, int32 *stage, float *h) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  copy(chunk, stage, 64);
  copy(chunk + kInitBody / 4, h, 8192);
}
void init_x(const int32 *chunk, const int32 *stage, int32 *narrow, int32 *wide) {
  if (((const Stage *)stage)->wide) copy(chunk, wide, kWideX + 4096);
  else copy(chunk, narrow, kNarrowBytes);
}

void send_one(const int32 *own, int32 *out) { copy(own, out, 256); }
void send_two(const int32 *own, const int32 *next, int32 *out) {
  copy(own, out, 256);
  copy(next, out + 64, 256);
}
void send_four(const int32 *before, const int32 *own, const int32 *next, int32 *out) {
  copy(before, out, 512);
  copy(own, out + 128, 256);
  copy(next, out + 192, 256);
}

void clear_acc(float *a) { aie::store_v(a, aie::zeros<float, 32>()); }
void stash(const float *a, int32_t i, float *own) { aie::store_v(own + i * 32, aie::load_v<32>(a)); }

void stream_product(const int32 *stage, int32_t c, const int32 *narrow, const int32 *w, float *a) {
  const uint8_t *n = (const uint8_t *)narrow;
  const bfloat16 *x = (const bfloat16 *)(n + kNarrowX);
  if (((const Stage *)stage)->six) product6(x + c * 256, (const float *)(n + kNarrowSix) + c * 16, (const uint8_t *)w, a);
  else product4(x + c * 512, (const float *)n + c * 16, (const uint8_t *)w, a);
}
void plain_product(const int32 *stage, int32_t c, const int32 *narrow, const int32 *wide, const int32 *w, float *a) {
  const bool from_wide = ((const Stage *)stage)->wide;
  const uint8_t *n = (const uint8_t *)(from_wide ? wide : narrow);
  product4((const bfloat16 *)(n + (from_wide ? kWideX : kNarrowX)) + c * 512, (const float *)n + c * 16, (const uint8_t *)w, a);
}

void make_stream(const int32 *stage, const float *own, int32 *block) {
  Block *b = (Block *)block;
  if (((const Stage *)stage)->gate) {
    const F g = aie::load_v<32>(own);
    const A silu = mul(split(acc(g)), split(acc(sigmoid(g))));
    const B x = mul(split(silu), split(load(own + 32))).to_vector<bfloat16>();
    aie::store_v((bfloat16 *)b->x, x);
    b->sum = sum_of(x, -136.0f);
  } else {
    aie::store_v(b->wide, aie::load_v<32>(own));
  }
}
void take_stream(const int32 *stage, int32_t round, const int32 *blocks, int32 *wide) {
  if (!((const Stage *)stage)->gate) return;
  const Block *b = (const Block *)blocks;
  float *sums = (float *)wide + round * kCores;
  bfloat16 *x = (bfloat16 *)((uint8_t *)wide + kWideX) + round * kCores * 32;
  for (int c = 0; c < kCores; c++) {
    sums[c] = b[c].sum;
    aie::store_v(x + c * 32, aie::load_v<32>((const bfloat16 *)b[c].x));
  }
}

void make_square(const float *own, int32 *block) {
  A s = aie::zeros<accfloat, 32>();
  for (int i = 0; i < 4; i++) {
    const D v = split(load(own + i * 32));
    s = aie::mac(s, v.hi, v.hi);
    s = aie::mac(s, v.hi, v.lo);
    s = aie::mac(s, v.hi, v.lo);
  }
  ((Block *)block)->sum = aie::reduce_add(s.to_vector<float>());
}
// scratch[0..31]: squared sums of the new residual. scratch[32..95]: post norm factor (hi, lo).
void take_square(const int32 *blocks, float *scratch) {
  const Block *b = (const Block *)blocks;
  aie::vector<float, 16> s;
  for (int c = 0; c < kCores; c++) s[c] = b[c].sum;
  const D k = inverse_rms(aie::broadcast<float, 32>(aie::reduce_add(s)));
  aie::store_v((bfloat16 *)(scratch + 32), k.hi);
  aie::store_v((bfloat16 *)(scratch + 48), k.lo);
  aie::store_v(scratch, aie::zeros<float, 32>());
}

void make_tail(const int32 *stage, int32_t round, int32_t core, const float *own, const int32 *tail, const float *h,
               const float *scratch, int32 *block) {
  Block *b = (Block *)block;
  const uint8_t *t = (const uint8_t *)tail;
  if (((const Stage *)stage)->op == kResidual) {
    const D k = {aie::load_v<32>((const bfloat16 *)(scratch + 32)), aie::load_v<32>((const bfloat16 *)(scratch + 48))};
    const D v = split(mul(split(load(own + round * 32)), split(load((const float *)(t + kTailPost) + round * 32))));
    const A r = aie::add(mul(v, k), aie::load_v<32>(h + (round * kCores + core) * 32));
    aie::store_v(b->wide, r.to_vector<float>());
    return;
  }
  // y = C * sum(weight[k] * state[position - 6 + k]), state = B * X
  const float *weight = (const float *)(t + kTailConv) + round * 32, *state = (const float *)(t + kTailState) + round * 32;
  const F now = mul(split(load(own + round * 32)), split(load(own + 256 + round * 32))).to_vector<float>();
  aie::store_v(b->wide, now);
  A s = mul(split(acc(now)), split(load(weight + 6 * 128)));
  int slot = *(const int32_t *)(t + kTailSlot);
  for (int i = 5; i >= 0; i--) {
    slot = slot == 0 ? 6 : slot - 1;
    const D a = split(load(state + slot * 128)), c = split(load(weight + i * 128));
    s = aie::mac(s, a.hi, c.hi);
    s = aie::mac(s, a.hi, c.lo);
    s = aie::mac(s, a.lo, c.hi);
  }
  const B y = mul(split(s), split(load(own + 128 + round * 32))).to_vector<bfloat16>();
  aie::store_v((bfloat16 *)b->x, y);
  b->sum = sum_of(y, -136.0f);
}
void take_tail(const int32 *stage, int32_t round, const int32 *blocks, float *h, float *scratch, int32 *wide) {
  const Block *b = (const Block *)blocks;
  if (((const Stage *)stage)->op == kResidual) {
    A s = load(scratch);
    h += round * kCores * 32;
    for (int c = 0; c < kCores; c++) {
      const F v = aie::load_v<32>(b[c].wide);
      aie::store_v(h + c * 32, v);
      const D d = split(acc(v));
      s = aie::mac(s, d.hi, d.hi);
      s = aie::mac(s, d.hi, d.lo);
      s = aie::mac(s, d.hi, d.lo);
    }
    aie::store_v(scratch, s.to_vector<float>());
    return;
  }
  float *sums = (float *)wide + round * kCores;
  bfloat16 *x = (bfloat16 *)((uint8_t *)wide + kWideX) + round * kCores * 32;
  for (int c = 0; c < kCores; c++) {
    sums[c] = b[c].sum;
    aie::store_v(x + c * 32, aie::load_v<32>((const bfloat16 *)b[c].x));
  }
}
// Normalize the residual for the next stage and load its description.
void finish(int32 *stage, const int32 *tail, const float *h, const float *scratch, int32 *narrow) {
  const int op = ((const Stage *)stage)->op;
  copy(tail, stage, 64);
  if (op != kResidual) return;
  const float *weight = (const float *)((const uint8_t *)tail + kTailNorm);
  float *sums = (float *)narrow, *sums6 = (float *)((uint8_t *)narrow + kNarrowSix);
  bfloat16 *x = (bfloat16 *)((uint8_t *)narrow + kNarrowX);
  const D k = inverse_rms(aie::broadcast<float, 32>(aie::reduce_add(aie::load_v<32>(scratch))));
  const bool six = ((const Stage *)stage)->six;
  for (int i = 0; i < 64; i++) {
    const B v = mul(split(mul(split(load(h + i * 32)), split(load(weight + i * 32)))), k).to_vector<bfloat16>();
    aie::store_v(x + i * 32, v);
    if (six) {
      const F s = A(aie::mul(v, all(-160.0f))).to_vector<float>();
      sums6[i * 2] = aie::reduce_add(s.extract<16>(0));
      sums6[i * 2 + 1] = aie::reduce_add(s.extract<16>(1));
    } else {
      sums[i] = sum_of(v, -136.0f);
    }
  }
}
}
