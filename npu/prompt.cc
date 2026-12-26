// LFM3 prompt processing: 32 tokens at once on 32 cores. The two cores of a pair read the same weights: `first` computes tokens 0 to 15,
// the other core tokens 16 to 31. Each core multiplies its own rows and keeps only its own part of the residual and of x.
// The parts of x circulate through the 16 cores with the same tokens. The products of the rows that use the same columns follow each other,
// so x circulates once for 2 to 4 products.
// x is the sum of two bfp16 numbers with 8-bit mantissas; 8 neighbouring values of a token share an exponent.
#include "layout.h"
#include "simd.h"

using A64 = aie::accum<accfloat, 64>;
#define NOINLINE static __attribute__((noinline))
#define INLINE_MEMBER __attribute__((always_inline))
#define NOINLINE_MEMBER __attribute__((noinline))

struct Norm {             // one factor per token, repeated 8 times: [4 tokens][8]
  B hi[4], lo[4];
};
struct Constant {
  v64int8 one;            // the 8 x 8 identity in bfp16
  v8int8 one_exponent;
  v8int8 exponent;        // of a bfp16 value whose mantissas are integers
};

INLINE v64accfloat join(const A &a, const A &b) { return A64(aie::concat(a, b)); }
INLINE D rows(const float *weight) { return split(acc(aie::load_v<8>(weight).grow_replicate<32>())); }
INLINE int four(int unit, int i) { return unit % 2 * 2 + i; }   // which 4 of the 16 tokens

NOINLINE void to_parts(const float *x, int32 *parts, const int32 *constant) {
  const Constant *c = (const Constant *)constant;
  const v64bfp16ebs8 one = {c->one, c->one_exponent};
  for (int t = 0; t < 2; t++) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8 *)(parts + t * (kPartBytes / 8)));
    for (int r = 0; r < 4; r++) {
      const float *p = x + (r * 2 + t) * kUnitFloats;
      const v64accfloat v = join(load(p), load(p + 32));
      const v64bfp16ebs8 hi = to_v64bfp16ebs8(v);
      out.push(hi);
      out.push(to_v64bfp16ebs8(msc_8x8_8x8T(hi, one, v)));
    }
  }
}

INLINE void squares(const A &v, A &sum) {
  const D d = split(v);
  sum = aie::mac(sum, d.hi, d.hi);
  sum = aie::mac(sum, d.hi, d.lo);
  sum = aie::mac(sum, d.hi, d.lo);
}
NOINLINE void sum_squares(const float *x, float *out) {         // of 4 groups, for every token
  for (int q = 0; q < 4; q++) {
    A s = aie::zeros<accfloat, 32>();
    const float *__restrict p = x + q / 2 * kUnitFloats + q % 2 * 32;
    for (int i = 0; i < 16; i++) {
      squares(load(p), s);
      p += 2 * kUnitFloats;
    }
    const F v = s.to_vector<float>();
    for (int t = 0; t < 4; t++) *out++ = aie::reduce_add(aie::shuffle_down(v, t * 8).extract<8>(0));
  }
}

NOINLINE void make_constant(float *work, int32 *constant) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  Constant *c = (Constant *)constant;
  for (int i = 0; i < 64; i++) work[i] = i % 9 == 0 ? 1.0f : 0.0f;
  const v64bfp16ebs8 v = to_v64bfp16ebs8(join(load(work), load(work + 32)));
  c->one = v.mantissa;
  c->one_exponent = v.exponent;
  const A integer = acc(aie::broadcast<float, 32>(64.0f));  // mantissa 64
  c->exponent = to_v64bfp16ebs8(join(integer, integer)).exponent;
}
NOINLINE void clear(float *groups, int count) {
  for (int i = 0; i < count * (kGroupFloats / 64); i++) chess_prepare_for_pipelining {
    aie::store_v(groups, aie::zeros<float, 32>());
    aie::store_v(groups + 32, aie::zeros<float, 32>());
    groups += 64;
  }
}
// out += weights * x for 8 tokens
extern "C" void product(const int32 *x, const int32 *weights, float *out, const int32 *constant);
asm(".include \"product.s\"");

// x = silu(a) * b. Overwrites a.
NOINLINE void gate(float *a, const float *b, int32 *part, const int32 *constant) {
  for (int i = 0; i < kGroupFloats; i += 32) {
    const F v = aie::load_v<32>(a + i);
    const D silu = split(mul(split(acc(v)), split(acc(sigmoid(v)))));
    aie::store_v(a + i, mul(silu, split(load(b + i))).to_vector<float>());
  }
  to_parts(a, part, constant);
}

NOINLINE void add_sums(const int32 *parts, float *sums) {       // of 8 cores
  auto s = aie::load_v<16>(sums);
  for (int c = 0; c < 8; c++) s = aie::add(s, aie::load_v<16>((const float *)parts + c * (kPartBytes / 8)));
  aie::store_v(sums, s);
}
NOINLINE void factors(const float *sums, float *norm) {
  const D k = inverse_rms(aie::load_v<16>(sums).grow_replicate<32>());
  alignas(64) bfloat16 hi[32], lo[32];
  aie::store_v(hi, k.hi);
  aie::store_v(lo, k.lo);
  bfloat16 *out = (bfloat16 *)norm;
  for (int t = 0; t < kCoreTokens; t++) {
    aie::store_v(out + t * 8, aie::broadcast<bfloat16, 8>(hi[t]));
    aie::store_v(out + t * 8 + 128, aie::broadcast<bfloat16, 8>(lo[t]));
  }
}
// residual += own * post norm weight * factor
NOINLINE void add(const float *weight, const float *own, const float *norm, float *h) {
  const Norm *n = (const Norm *)norm;
  for (int u = 0; u < 32; u++) {
    const D w = rows(weight + u / 2 * 8);
    for (int i = 0; i < 2; i++) {
      const int q = four(u, i);
      const D v = split(mul(split(load(own)), w));
      aie::store_v(h, A(aie::add(mul(v, D{n->hi[q], n->lo[q]}), aie::load_v<32>(h))).to_vector<float>());
      own += 32;
      h += 32;
    }
  }
}
// x = residual * norm weight * factor
NOINLINE void normalize(const float *weight, const float *h, const float *norm, int32 *narrow, float *work, const int32 *constant) {
  const Norm *n = (const Norm *)norm;
  for (int r = 0; r < 4; r++) {
    for (int u = 0; u < 8; u++) {
      const D w = rows(weight + r * 32 + u / 2 * 8);
      for (int i = 0; i < 2; i++) {
        const int q = four(u, i);
        aie::store_v(work + u * 64 + i * 32, mul(split(mul(split(load(h)), w)), D{n->hi[q], n->lo[q]}).to_vector<float>());
        h += 32;
      }
    }
    to_parts(work, narrow + r * (kPartBytes / 4), constant);
  }
}
NOINLINE void times(const float *b, float *x) {                 // x *= b
  for (int i = 0; i < kGroupFloats; i += 32) aie::store_v(x + i, mul(split(load(b + i)), split(load(x + i))).to_vector<float>());
}
NOINLINE void last_states(const float *state, float *to) {      // the last 6 of 16 tokens: [6][32 rows]
  for (int k = 0; k < 6; k++)
    for (int d = 0; d < 4; d++) aie::store_v(to + k * 32 + d * 8, aie::load_v<8>(state + (d * 2 + 1) * kUnitFloats + (k + 2) * 8));
}
// x = C * sum(weight[k] * state[token - 6 + k]). Overwrites C.
NOINLINE void convolve(const float *weight, const float *before, const float *state, float *c, int32 *part, float *work, const int32 *constant) {
  float *out = c;
  for (int d = 0; d < 4; d++) {
    for (int k = 0; k < 6; k++) aie::store_v(work + k * 8, aie::load_v<8>(before + k * 32 + d * 8));
    copy(state + d * 128, work + 48, 512);
    for (int q = 0; q < 4; q++) {
      A y = aie::zeros<accfloat, 32>();
      for (int k = 0; k < 7; k++) {
        const D w = rows(weight + k * 32 + d * 8), a = split(acc(aie::load_unaligned_v<32>(work + (q * 4 + k) * 8, 8)));
        y = aie::mac(y, a.hi, w.hi);
        y = aie::mac(y, a.hi, w.lo);
        y = aie::mac(y, a.lo, w.hi);
      }
      aie::store_v(c, mul(split(y), split(load(c))).to_vector<float>());
      c += 32;
    }
  }
  to_parts(out, part, constant);
}

// ---------------------------------------------------------------- data movement
// Buffers between a core and a DMA channel. The locks are those of prompt_graph.py.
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
constexpr int kAhead = 4;           // parts sent before the first one is used
constexpr int kBlocks = 7680 / 512; // rounds of the feed-forward products

struct Core {
  Ring<5> w;
  Ring<3> x;
  Ring<1> r;
  Ring<2> y;
  Ring<1> hand;                     // the last states of the first core, for the second one
  int32_t relay;                    // lock that passes a weight buffer on to the second core
  float *h, *own;
  int32 *narrow, *extra;
  float *norm;
  int32 *constant;
  // The parts to send: 4 of `narrow`, again and again; if `mixed`, followed by `extra` from the second time on.
  int32_t left, slot, slots, mixed;

  NOINLINE_MEMBER const int32 *weights() {
    const int32 *p = w.take();
    if (relay >= 0) ::release(relay, 1);
    return p;
  }
  // Both cores read a weight buffer. The second one frees it, when the first one is done, too.
  NOINLINE_MEMBER void used() {
    if (relay < 0) acquire_greater_equal(1, 1);
    w.give();
  }
  NOINLINE_MEMBER void send() {
    if (left == 0) return;
    left--;
    copy(slot == 4 ? extra : narrow + slot * (kPartBytes / 4), y.take(), kPartBytes);
    y.give();
    if (++slot == slots) {
      slot = 0;
      slots = 4 + mixed;
    }
  }
  NOINLINE_MEMBER void start(int parts, int with_extra) {
    left = parts;
    slot = 0;
    slots = 4;
    mixed = with_extra;
    for (int i = 0; i < kAhead; i++) send();
  }
  // Products with 512 columns, for `count` groups of rows
  NOINLINE_MEMBER void multiply(float *groups, int count) {
    for (int b = 0; b < 2; b++) {
      const int32 *lo = x.take(), *hi = x.take();
      float *out = groups;
      for (int g = 1; g <= count; g++) {
        const int32 *p = weights();
        product(lo, p, out, constant);
        if (g == count) x.give();
        product(hi, p, out + kUnitFloats, constant);
        used();
        out += kGroupFloats;
      }
      x.give();
    }
    send();
  }
  NOINLINE_MEMBER void multiply_all(float *groups, int count) {
    clear(groups, count);
    for (int i = 0; i < 4; i++) multiply(groups, count);
  }
  NOINLINE_MEMBER void result(const float *groups, int count) {
    for (int i = 0; i < count; i++) {
      copy(groups + i * kGroupFloats, r.take(), kGroupBytes);
      r.give();
    }
  }
  // norm = 1 / rms of 2,048 values of every token
  NOINLINE_MEMBER void measure(const float *groups) {
    alignas(64) float sums[16] = {};
    sum_squares(groups, (float *)y.take());
    y.give();
    for (int b = 0; b < 2; b++) {
      add_sums(x.take(), sums);
      x.give();
      x.take();
      x.give();
    }
    factors(sums, norm);
  }
  NOINLINE_MEMBER void residual(const float *groups) {
    const ResidualTail *tail = (const ResidualTail *)weights();
    measure(groups);
    add(tail->post[0], groups, norm, h);
    measure(h);
    normalize(tail->norm[0], h, norm, narrow, own, constant);
    used();
  }
  NOINLINE_MEMBER void convolution() {
    float *b = own, *c = own + kGroupFloats, *s = own + 2 * kGroupFloats, *work = own + 5 * kGroupFloats + 128;
    int32 *out = (int32 *)(own + 3 * kGroupFloats);
    start(16, 0);
    for (int i = 0; i < 4; i++) {
      multiply_all(b, 3);           // B, C, X
      const ConvolutionTail *tail = (const ConvolutionTail *)weights();
      times(b, s);                  // the state is B * X
      const float *before = tail->state[0];
      if (relay >= 0) last_states(s, (float *)hand.take());
      else before = (const float *)hand.take();
      if (relay >= 0) hand.give();
      convolve(tail->weight[0], before, s, c, out + i * (kPartBytes / 4), work, constant);
      if (relay < 0) hand.give();
      used();
      result(s, 1);
    }
    copy(out, narrow, 4 * kPartBytes);
  }
  NOINLINE_MEMBER void feed_forward() {
    float *a = own, *b = own + kGroupFloats, *down = own + 2 * kGroupFloats;
    clear(down, 4);
    start(5 * kBlocks - 1, 1);
    for (int i = 0; i < kBlocks; i++) {
      multiply_all(a, 2);
      gate(a, b, extra, constant);
      if (i + 1 == kBlocks) {       // `narrow` is not needed again
        left = 1;
        slot = 4;
        send();
      }
      if (i > 0) multiply(down, 4); // the products with the x of the round before
    }
    multiply(down, 4);
    residual(down);
  }
};

extern "C" void run(int32 *w0, int32 *w1, int32 *w2, int32 *w3, int32 *w4, int32 *x0, int32 *x1, int32 *x2, int32 *r, int32 *y0, int32 *y1,
                    int32 *hand, float *h, float *own, int32 *narrow, int32 *extra, float *norm, int32 *constant, int32 *steps, int32_t second) {
  // Locks 48 to 63 are those of this tile, 32 to 47 those of the tile above, 0 to 15 those of the tile below.
  Core c;
  int32 *const weights[5] = {w0, w1, w2, w3, w4};
  for (int i = 0; i < 5; i++) c.w.buffer[i] = weights[i];
  c.x.buffer[0] = x0;
  c.x.buffer[1] = x1;
  c.x.buffer[2] = x2;
  c.r.buffer[0] = r;
  c.y.buffer[0] = y0;
  c.y.buffer[1] = y1;
  c.hand.buffer[0] = hand;
  c.x.locks(48 + 5, 48 + 4);
  if (second) {
    c.w.locks(3, 0);
    c.r.locks(48 + 2, 48 + 3);
    c.y.locks(48 + 8, 48 + 9);
    c.hand.locks(48 + 11, 48 + 10);
  } else {
    c.w.locks(48 + 2, 48 + 1);
    c.r.locks(32 + 0, 32 + 1);
    c.y.locks(32 + 6, 32 + 7);
    c.hand.locks(32 + 10, 32 + 11);
  }
  c.relay = second ? -1 : 48 + 3;
  c.h = h;
  c.own = own;
  c.narrow = narrow;
  c.extra = extra;
  c.norm = norm;
  c.constant = constant;
  make_constant(own, constant);
  const Steps &s = *(const Steps *)steps;
  for (;;) {
    for (int i = 0; i < kInitPieces; i++) {
      const int32 *piece = c.weights();
      if (i == 0) copy(piece, steps, sizeof(Steps));
      const float *groups = (const float *)piece + kInitGroups / 4;
      const int at = i % 2 * 2;
      if (i / 2 == second) copy(groups, h + at * kGroupFloats, 2 * kGroupBytes);
      if (i / 2 == 2 + second)
        for (int k = 0; k < 2; k++) to_parts(groups + k * kGroupFloats, narrow + (at + k) * (kPartBytes / 4), constant);
      c.used();
    }
    for (int i = 0; i < s.count; i++) {
      const int op = s.op[i];
      if (op == kStepConvolution) {
        c.convolution();
      } else if (op == kStepFeedForward) {
        c.feed_forward();
      } else {
        const bool attention = op == kStepAttention;
        c.start(attention ? 8 : 4, 0);
        c.multiply_all(own, 4);
        if (attention) {
          c.result(own, 4);
          c.multiply_all(own, 3);
          c.result(own, 3);
        } else {
          c.residual(own);
        }
      }
    }
    c.result(h, 4);
  }
}
