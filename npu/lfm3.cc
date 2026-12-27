// LFM3 on two sets of 16 cores, one set for each token. Each core multiplies its own rows; every core receives all results of its set and keeps a full copy
// of the residual, so norms, SiLU and the short convolution need no other device.
#include "layout.h"
#include "simd.h"

// 32 rows x 512 columns. Weights are q + 8 in 4 bits; 0x43qq is exactly 128 + q in bfloat16. `first`: start from 0
static __attribute__((noinline)) void product(const bfloat16 *__restrict x, const float *__restrict sums, const uint8_t *__restrict w, bool first, float *__restrict out) {
  const aie::vector<uint8, 64> top = aie::broadcast<uint8, 64>(0x43);
  const B one = all(1.0f);
  A t = first ? A(aie::zeros<accfloat, 32>()) : load(out);
  for (int b = 0; b < 16; b++) {
    const B scale = aie::load_v<32>((const bfloat16 *)w);
    w += 64;
    A s = acc(aie::broadcast<float, 32>(sums[b]));
    for (int i = 0; i < 8; i++) chess_prepare_for_pipelining {
      const aie::vector<uint4, 128> q = aie::load_v<64>(w).template cast_to<uint4>();
      const auto [a0, a1] = aie::interleave_zip(q.template extract<64>(0).unpack(), top, 1);
      const auto [a2, a3] = aie::interleave_zip(q.template extract<64>(1).unpack(), top, 1);
      s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
      s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
      s = aie::mac(s, a2.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[2]));
      s = aie::mac(s, a3.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[3]));
      x += 4;
      w += 64;
    }
    const B hi = s.to_vector<bfloat16>();
    s = aie::msc(s, hi, one);
    t = aie::mac(t, hi, scale);
    t = aie::mac(t, s.to_vector<bfloat16>(), scale);
  }
  aie::store_v(out, t.to_vector<float>());
}

// 64 rows x 512 columns with 2-bit weights a = 0..3. They become 4 * a + 2 in 4 bits: -6, -2, 2 or 6 plus 8.
static __attribute__((noinline)) void coarse_product(const bfloat16 *__restrict x, const float *__restrict sums, const uint8_t *__restrict w, bool first, float *__restrict out) {
  using Bytes = aie::vector<uint8, 64>;
  const Bytes top = aie::broadcast<uint8, 64>(0x43), keep = aie::broadcast<uint8, 64>(0xcc), middle = aie::broadcast<uint8, 64>(0x22);
  const B one = all(1.0f);
  A t0 = first ? A(aie::zeros<accfloat, 32>()) : load(out), t1 = first ? A(aie::zeros<accfloat, 32>()) : load(out + 32);
  const auto four = [&](A s, const Bytes &bits, const bfloat16 *x) __attribute__((always_inline)) {
    const aie::vector<uint4, 128> q = aie::bit_or(aie::bit_and(bits, keep), middle).template cast_to<uint4>();
    const auto [a0, a1] = aie::interleave_zip(q.template extract<64>(0).unpack(), top, 1);
    const auto [a2, a3] = aie::interleave_zip(q.template extract<64>(1).unpack(), top, 1);
    s = aie::mac(s, a0.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[0]));
    s = aie::mac(s, a1.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[1]));
    s = aie::mac(s, a2.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[2]));
    return A(aie::mac(s, a3.template cast_to<bfloat16>(), aie::broadcast<bfloat16, 32>(x[3])));
  };
  const auto add = [&](A t, A s, const uint8_t *scales) __attribute__((always_inline)) {
    const B scale = aie::load_v<32>((const bfloat16 *)scales), hi = s.to_vector<bfloat16>();
    t = aie::mac(t, hi, scale);
    return A(aie::mac(t, A(aie::msc(s, hi, one)).to_vector<bfloat16>(), scale));
  };
  for (int b = 0; b < 8; b++) {
    const uint8_t *scales = w;
    w += 128;
    A s0 = acc(aie::broadcast<float, 32>(sums[2 * b] + sums[2 * b + 1])), s1 = s0;
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      const Bytes bits = aie::load_v<64>(w);
      s0 = four(s0, aie::upshift(bits.cast_to<int32>(), 2).cast_to<uint8>(), x);
      s1 = four(s1, bits, x);
      x += 4;
      w += 64;
    }
    t0 = add(t0, s0, scales);
    t1 = add(t1, s1, scales + 64);
  }
  aie::store_v(out, t0.to_vector<float>());
  aie::store_v(out + 32, t1.to_vector<float>());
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

void skip(const int32 *) {}

void send_one(const int32 *own, int32 *out) { copy(own, out, 256); }
void send_two(const int32 *before, const int32 *own, int32 *out) {
  copy(before, out, 256);
  copy(own, out + 64, 256);
}
void send_four(const int32 *before, const int32 *own, const int32 *next, int32 *out) {
  copy(before, out, 512);
  copy(own, out + 128, 256);
  copy(next, out + 192, 256);
}

// Chunk c of product i
void stream_product(const int32 *stage, int32_t i, int32_t c, const int32 *narrow, const int32 *w, float *own) {
  const uint8_t *n = (const uint8_t *)narrow;
  const auto run = ((const Stage *)stage)->sends == 2 ? coarse_product : product;
  run((const bfloat16 *)(n + kNarrowX) + c * 512, (const float *)n + c * 16, (const uint8_t *)w, c == 0, own + i * 32);
}
void plain_product(const int32 *stage, int32_t i, int32_t c, const int32 *narrow, const int32 *wide, const int32 *w, float *own) {
  const bool from_wide = ((const Stage *)stage)->wide;
  const uint8_t *n = (const uint8_t *)(from_wide ? wide : narrow);
  product((const bfloat16 *)(n + (from_wide ? kWideX : kNarrowX)) + c * 512, (const float *)n + c * 16, (const uint8_t *)w, c == 0, own + i * 32);
}

void make_stream(const int32 *stage, int32_t send, const float *own, int32 *block) {
  Block *b = (Block *)block;
  if (((const Stage *)stage)->gate) {
    const F g = aie::load_v<32>(own);
    const A silu = mul(split(acc(g)), split(acc(sigmoid(g))));
    const B x = mul(split(silu), split(load(own + 32))).to_vector<bfloat16>();
    aie::store_v((bfloat16 *)b->x, x);
    b->sum = sum_of(x, -136.0f);
  } else {
    aie::store_v(b->wide, aie::load_v<32>(own + send * 32));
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

// link: 32 new convolution states of the first token, which the second one needs
void make_tail(const int32 *stage, int32_t round, int32_t core, int32_t set, const float *own, const int32 *tail, const float *h,
               const float *scratch, float *link, int32 *block) {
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
  int slot = *(const int32_t *)(t + kTailSlot) + set;
  if (set == 0) aie::store_v(link, now);
  for (int i = 5; i >= 0; i--) {
    slot = slot == 0 ? 6 : slot - 1;
    const D a = split(load(set == 1 && i == 5 ? link : state + slot * 128)), c = split(load(weight + i * 128));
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
  float *sums = (float *)narrow;
  bfloat16 *x = (bfloat16 *)((uint8_t *)narrow + kNarrowX);
  const D k = inverse_rms(aie::broadcast<float, 32>(aie::reduce_add(aie::load_v<32>(scratch))));
  for (int i = 0; i < 64; i++) {
    const B v = mul(split(mul(split(load(h + i * 32)), split(load(weight + i * 32)))), k).to_vector<bfloat16>();
    aie::store_v(x + i * 32, v);
    sums[i] = sum_of(v, -136.0f);
  }
}
}
