// Float32 arithmetic on 32 lanes, built from bfloat16 products.
#pragma once
#include <aie_api/aie.hpp>
#ifndef ROLLED
#define ROLLED
#endif

using B = aie::vector<bfloat16, 32>;
using F = aie::vector<float, 32>;
using I = aie::vector<int32, 32>;
using A = aie::accum<accfloat, 32>;
#define INLINE static inline __attribute__((always_inline))

// hi + lo keeps 16 significant bits of a float32 vector.
struct D {
  B hi, lo;
};
INLINE B all(float v) { return aie::broadcast<bfloat16, 32>(bfloat16(v)); }
INLINE A acc(const F &v) {
  A a;
  a.from_vector(v);
  return a;
}
INLINE A load(const float *p) { return acc(aie::load_v<32>(p)); }
INLINE D split(const A &a) {
  D d;
  d.hi = a.to_vector<bfloat16>();
  d.lo = A(aie::msc(a, d.hi, all(1.0f))).to_vector<bfloat16>();
  return d;
}
INLINE A mul(const D &a, const D &b) {
  A r = aie::mul(a.hi, b.hi);
  r = aie::mac(r, a.hi, b.lo);
  return aie::mac(r, a.lo, b.hi);
}
INLINE A mul(const D &a, const B &b) { return aie::mac(A(aie::mul(a.hi, b)), a.lo, b); }
INLINE A plus(const A &a, float v) { return aie::add(a, aie::broadcast<float, 32>(v)); }

// 1 / sqrt(s / 2048 + 1e-5)
INLINE D inverse_rms(const F &s) {
  const D m = split(plus(mul(split(acc(s)), all(1.0f / 2048)), 1e-5f));
  A mean = aie::mul(m.hi, all(1.0f));
  mean = aie::mac(mean, m.lo, all(1.0f));
  const I bits = mean.to_vector<float>().cast_to<int32>();
  const I guess = aie::sub(aie::broadcast<int32, 32>(0x5f3759df), aie::downshift(bits, 1));
  D y = split(acc(guess.cast_to<float>()));
  ROLLED for (int i = 0; i < 3; i++) {
    const D t = split(mul(m, split(mul(y, y))));
    A u = acc(aie::broadcast<float, 32>(1.5f));
    u = aie::msc(u, t.hi, all(0.5f));
    u = aie::msc(u, t.lo, all(0.5f));
    y = split(mul(y, split(u)));
  }
  return y;
}

INLINE F sigmoid(const F &g) {
  const I bits = g.cast_to<int32>();
  const auto negative = aie::lt(bits, aie::zeros<int32, 32>());
  // a = -min(|g|, 40)
  const I size = aie::min(aie::bit_and(bits, aie::broadcast<int32, 32>(0x7fffffff)), aie::broadcast<int32, 32>(0x42200000));
  const A a = acc(aie::bit_or(size, aie::broadcast<int32, 32>(int32(0x80000000))).cast_to<float>());
  const D d = split(a);
  // n = round(a / ln 2) through the 1.5 * 2^23 offset
  const F shifted = plus(aie::mul(d.hi, all(1.44269504f)), 12582912.0f).to_vector<float>();
  const I n = aie::sub(shifted.cast_to<int32>(), aie::broadcast<int32, 32>(0x4b400000));
  const B nf = plus(acc(shifted), -12582912.0f).to_vector<bfloat16>();
  A r = aie::msc(a, nf, all(0.69140625f));
  r = aie::msc(r, nf, all(0.0017395019f));
  const D x = split(r);
  A p = plus(mul(x, all(1.0f / 120)), 1.0f / 24);
  p = plus(mul(split(p), x), 1.0f / 6);
  p = plus(mul(split(p), x), 0.5f);
  p = plus(mul(split(p), x), 1.0f);
  p = plus(mul(split(p), x), 1.0f);
  const F e = aie::add(p.to_vector<float>().cast_to<int32>(), aie::upshift(n, 23)).cast_to<float>();
  const D y = split(plus(acc(e), 1.0f));
  D q = split(plus(mul(y, all(-0.470588f)), 1.41176f));
  ROLLED for (int i = 0; i < 3; i++) {
    A u = acc(aie::broadcast<float, 32>(2.0f));
    const D t = split(mul(y, q));
    u = aie::sub(u, t.hi);
    u = aie::sub(u, t.lo);
    q = split(mul(q, split(u)));
  }
  A s = aie::mul(q.hi, all(1.0f));
  s = aie::mac(s, q.lo, all(1.0f));
  return aie::select(s.to_vector<float>(), mul(q, split(acc(e))).to_vector<float>(), negative);
}

INLINE float sum_of(const B &x, float scale) { return aie::reduce_add(A(aie::mul(x, all(scale))).to_vector<float>()); }

INLINE void copy(const void *from, void *to, int bytes) {
  const int32 *__restrict a = (const int32 *)from;
  int32 *__restrict b = (int32 *)to;
  for (int i = 0; i < bytes / 64; i++) chess_prepare_for_pipelining {
    aie::store_v(b, aie::load_v<16>(a));
    a += 16;
    b += 16;
  }
}
