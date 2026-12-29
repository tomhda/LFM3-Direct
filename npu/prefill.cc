// LFM3 prompt processing: 128 tokens at once on 32 cores, for longer prompts than prompt.cc. The NPU computes the matrix products, the gate
// of the feed-forward block and the attention. Everything that a step needs or returns is in the memory of the host.
// The lower core of a pair (`second` = 0) computes tokens 0 to 63, the upper one tokens 64 to 127, both in 4 sets of 16.
// A step starts with a piece that holds its plan.
//   Products: x piece 0, then for every 512 columns the x piece of the next 512 columns and 4 weight pieces [256 columns][32 rows].
//     A pass gives 64 rows per pair. x is bfp16: 8 neighbouring values of a token share an exponent. An x piece holds 32 of the 512 columns:
//     [core][32 tokens][16 tokens][8 tokens][8 columns]. The memory tiles send it as 16 tokens of 256 columns at a time (prefill_graph.py).
//     Results: bfloat16 rows, or silu(a) * b as x pieces for the next product, a and b being the first and the last 32 rows.
//   Attention of one head: for each core, the gates and the queries of its 64 tokens, then pieces of 32 keys and of their values.
//     The result is the x of the output projection.
#include "layout.h"
#include "pair.h"

using In = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using Out = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
constexpr int kSetsPerCore = 4;                                    // of 16 tokens
INLINE A64 load64(const float *p) { return A64(aie::load_v<64>(p)); }

NOINLINE void clear(float *p, int count) {                         // 64 values each
  for (int i = 0; i < count; i++) chess_prepare_for_pipelining {
    aie::store_v(p, aie::zeros<float, 32>());
    aie::store_v(p + 32, aie::zeros<float, 32>());
    p += 64;
  }
}

// ---------------------------------------------------------------- products
struct Table {              // for expand()
  int32_t exponent[16];     // the first 8 bytes: exponents of a bfp16 value whose mantissas are integers
  bfloat16 unit[64];        // the 8 x 8 identity
};
NOINLINE void make_table(int32 *to) {
  Table *t = (Table *)to;
  const A integer = acc(aie::broadcast<float, 32>(64.0f));         // mantissa 64
  const v8int8 exponent = to_v64bfp16ebs8(join(integer, integer)).exponent;
  for (int i = 0; i < 2; i++) t->exponent[i] = ((const int32 *)&exponent)[i];
  for (int i = 0; i < 64; i++) t->unit[i] = i % 9 == 0 ? 1.0f : 0.0f;
}
// The weights of a piece as bfp16 numbers that contain the scales: [2 of 16 rows][32 of 8 columns][2 of 8 rows], 9,216 bytes
extern "C" void expand(const void *scale, const void *value, void *to, const void *table);
// Sums of 16 tokens += weights * x, for 32 rows and 256 columns with the weights of this core and with those of the other one.
// The function takes and frees x itself: 4 jobs without a gap between them, and one more that does not wait.
// other_ready, ready: locks with which the two cores start every job at the same time.
struct Job {
  const int32 *x;
  float *own_out, *other_out;
  int32_t acquire, release;
};
extern "C" void products(const Job *jobs, const int32 *own, const int32 *other, int32_t other_ready, int32_t ready);
asm(".include \"prefill.s\"");

NOINLINE void rows_out(const float *from, bfloat16 *to) {          // two groups
  for (int i = 0; i < 32; i++) chess_prepare_for_pipelining {
    aie::store_v(to, load(from).to_vector<bfloat16>());
    from += 32;
    to += 32;
  }
}
// silu(a) * b of 64 tokens with bfloat16 factors. Two loops: each one is short enough for the compiler to overlap its iterations.
NOINLINE void half_sigmoid(const float *__restrict a, bfloat16 *__restrict to) {  // 1 / (1 + exp(-a)) = (1 + tanh(a / 2)) / 2
  const B half = all(0.5f);
  const A middle = acc(aie::broadcast<float, 32>(0.5f));
  for (int i = 0; i < kSetsPerCore * 16; i++) chess_prepare_for_pipelining {
    const B t = aie::tanh<bfloat16>(A(aie::mul(load(a).to_vector<bfloat16>(), half)).to_vector<float>());
    aie::store_v(to, A(aie::mac(middle, t, half)).to_vector<bfloat16>());
    a += 32;
    to += 32;
  }
}
NOINLINE void gate(float *__restrict a, const float *__restrict b, const bfloat16 *__restrict sigmoid) {
  for (int i = 0; i < kSetsPerCore * 16; i++) chess_prepare_for_pipelining {
    const B silu = A(aie::mul(load(a).to_vector<bfloat16>(), aie::load_v<32>(sigmoid))).to_vector<bfloat16>();
    aie::store_v(a, A(aie::mul(silu, load(b).to_vector<bfloat16>())).to_vector<float>());
    a += 32;
    b += 32;
    sigmoid += 32;
  }
}
NOINLINE void gated_out(float *rows, int32 *work, int32 *to) {     // work: 4,096 bytes
  half_sigmoid(rows, (bfloat16 *)work);
  gate(rows, rows + kSetsPerCore * kGroupFloats, (const bfloat16 *)work);
  for (int s = 0; s < kSetsPerCore; s++) {
    Out out((bfp16ebs8 *)(to + s * (kPartBytes / 8)));
    for (int i = 0; i < 8; i++) out.push(to_v64bfp16ebs8(v64accfloat(load64(rows + (i % 4 * 2 + i / 4) * 64))));
    rows += 512;
  }
}

// ---------------------------------------------------------------- attention
// The visible keys of 8 tokens x 8 keys. d: position of the first token minus that of the first key, a multiple of 8.
INLINE aie::mask<64> visible(int d, int window) {
  uint32_t low, high;
  if (d == 0) low = 0x0f070301, high = 0xff7f3f1f;                 // key <= token
  else if (window && d == window) low = 0xf0f8fcfe, high = 0x0080c0e0;  // key > token - window
  else low = high = d > 0 && (!window || d < window) ? 0xffffffff : 0;
  return aie::mask<64>::from_uint32(low, high);
}
// 32 tokens and 32 keys. out += weights * values, sums += weights, the weights being 2^(query * key). The host has scaled the queries.
NOINLINE void attend(const int32 *q, const int32 *k, const int32 *v, float *out, float *sums, int d, int window) {
  const v64bfp16ebs8 one = to_v64bfp16ebs8(v64accfloat(A64(aie::broadcast<float, 64>(1.0f))));
  In queries((const bfp16ebs8 *)q);
  for (int t = 0; t < 4; t++, d += 8) {
    A64 s0 = aie::zeros<accfloat, 64>(), s1 = s0, s2 = s0, s3 = s0;
    In keys((const bfp16ebs8 *)k);
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      const v64bfp16ebs8 a = queries.pop();
      const v64bfp16ebs8 b0 = keys.pop(), b1 = keys.pop(), b2 = keys.pop(), b3 = keys.pop();
      s0 = mac_8x8_8x8T(a, b0, s0);
      s1 = mac_8x8_8x8T(a, b1, s1);
      s2 = mac_8x8_8x8T(a, b2, s2);
      s3 = mac_8x8_8x8T(a, b3, s3);
    }
    const auto weight = [&](const A64 &s, int e) INLINE_MEMBER {
      const auto p = aie::exp2<bfloat16>(s.to_vector<float>());
      A64 a;
      a.from_vector(aie::select(aie::zeros<bfloat16, 64>(), p, visible(e, window)));
      return to_v64bfp16ebs8(v64accfloat(a));
    };
    const v64bfp16ebs8 p0 = weight(s0, d), p1 = weight(s1, d - 8), p2 = weight(s2, d - 16), p3 = weight(s3, d - 24);
    A64 n = load64(sums);
    n = mac_8x8_8x8T(p0, one, n);
    n = mac_8x8_8x8T(p1, one, n);
    n = mac_8x8_8x8T(p2, one, n);
    n = mac_8x8_8x8T(p3, one, n);
    aie::store_v(sums, n.to_vector<float>());
    sums += 64;
    In values((const bfp16ebs8 *)v);
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      A64 o = load64(out);
      o = mac_8x8_8x8T(p0, values.pop(), o);
      o = mac_8x8_8x8T(p1, values.pop(), o);
      o = mac_8x8_8x8T(p2, values.pop(), o);
      o = mac_8x8_8x8T(p3, values.pop(), o);
      aie::store_v(out, o.to_vector<float>());
      out += 64;
    }
  }
}
INLINE D inverse(const F &x) {
  D q = split(acc(aie::sub(aie::broadcast<int32, 32>(0x7ef311c7), x.cast_to<int32>()).cast_to<float>()));
  const D y = split(acc(x));
  for (int i = 0; i < 3; i++) {
    A u = acc(aie::broadcast<float, 32>(2.0f));
    const D t = split(mul(y, q));
    u = aie::sub(u, t.hi);
    u = aie::sub(u, t.lo);
    q = split(mul(q, split(u)));
  }
  return q;
}
// out *= gate / sum for 32 tokens. sums and gates: [8 of 4 tokens][4 tokens][8 times the same number]
NOINLINE void finish(float *out, const float *sums, const float *gates) {
  for (int t = 0; t < 8; t++, sums += 32, gates += 32) {
    const D f = split(mul(inverse(aie::load_v<32>(sums)), split(load(gates))));
    float *p = out + t / 2 * 1024 + t % 2 * 32;
    for (int i = 0; i < 16; i++) chess_prepare_for_pipelining {
      aie::store_v(p, mul(split(load(p)), f).to_vector<float>());
      p += 64;
    }
  }
}
NOINLINE void heads_out(const float *from, int32 *to, int first) {  // [8 of 8 tokens][16 of 8 numbers] -> two parts of 32 numbers from first * 32 on
  for (int i = 0; i < 2; i++)
    for (int t = 0; t < 2; t++) {
      Out out((bfp16ebs8 *)(to + (i * 2 + t) * (kPartBytes / 8)));
      for (int z = 0; z < 2; z++)
        for (int r = 0; r < 4; r++) out.push(to_v64bfp16ebs8(v64accfloat(load64(from + ((t * 2 + z) * 16 + (first + i) * 4 + r) * 64))));
    }
}

// Small code: the program memory is nearly full, and nothing here takes long.
extern "C" __attribute__((minsize)) void run(int32 *w0, int32 *w1, int32 *w2, int32 *x0, int32 *x1, int32 *x2, int32 *c, int32 *r0, int32 *r1, int32 *r2,
                    float *sum, int32 *table, int32 *steps, int32 *e0, int32 *e1, int32_t core) {
  const int second = core & 1, half = core >> 1;                   // half: which pair of the column
  Ring<3> w;
  Ring<3> r;
  w.buffer[0] = w0, w.buffer[1] = w1, w.buffer[2] = w2;
  r.buffer[0] = r0, r.buffer[1] = r1, r.buffer[2] = r2;
  if (second) w.locks(3, 0), r.locks(48 + 2, 48 + 3);
  else w.locks(48 + 2, 48 + 1), r.locks(32 + 0, 32 + 1);
  Job jobs[kSetsPerCore + 1];                                      // of 256 columns. c: the last set of the 64 tokens
  for (int i = 0; i <= kSetsPerCore; i++) {
    const int s = i % kSetsPerCore, set = second ? s : s == 1 ? 3 : s - (s > 1);  // the cores use c at different times
    float *const to = sum + set * kGroupFloats, *const down = to + kSetsPerCore * kGroupFloats;
    const int32_t full = set == 3 ? (second ? 48 + 9 : 32 + 7) : 48 + 5;
    jobs[i] = {set == 3 ? c : set == 2 ? x2 : set ? x1 : x0, second ? down : to, second ? to : down, full, full - 1};
  }
  jobs[kSetsPerCore].acquire = 48 + 15;                            // a lock that is always free
  // Both cores read a buffer of the input stream. The second one frees it, when the first one is done, too.
  const auto take = [&]() __attribute__((noinline, minsize)) -> const int32 * {
    const int32 *p = w.take();
    if (!second) release(48 + 3, 1);
    return p;
  };
  const auto used = [&]() __attribute__((noinline, minsize)) {
    if (second) acquire_greater_equal(1, 1);
    w.give();
  };
  const auto skip = [&](int pieces) __attribute__((noinline, minsize)) {
    for (int i = 0; i < pieces; i++) take(), used();
  };
  // Each core expands the weights of 32 rows into its own memory. The other core reads them there.
  const int32 *const weights[2] = {e0, e1};
  int32 *const own = second ? e1 : e0;
  const int own_free = 48 + (second ? 12 : 6), own_full = own_free + 1, theirs_free = second ? 6 : 32 + 12, theirs_full = theirs_free + 1;
  float *const sums = (float *)own + 1152, *const gates = sums + 256;  // behind the queries

  aie::set_rounding(aie::rounding_mode::conv_even);
  make_table(table);
  for (;;) {
    copy(take(), steps, 64);
    used();
    const Plan p = *(const Plan *)steps;
    if (p.op == kPlanAttention) {
      acquire_greater_equal(own_free, 1);
      for (int pass = 0; pass < p.passes; pass++) {
        skip(half * 3);
        copy(take() + second * 256, gates, 1024);
        used();
        for (int i = 0; i < 2; i++) {
          const int32 *queries = take();
          if (i == second) copy(queries, own, 4608);
          used();
        }
        skip(!half * 3);
        clear(sum, 64);
        clear(sums, 4);
        int d = pass * 64 + second * 32 - p.first;
        for (int i = 0; i < p.keys; i++, d -= 32) {
          const int32 *k = take(), *v = take();
          attend(own, k, v, sum, sums, d, p.window);
          used(), used();
        }
        finish(sum, sums, gates);
        for (int i = 0; i < 2; i++) {
          heads_out(sum, r.take(), i * 2);
          r.give();
        }
      }
      release(own_free, 1);
      continue;
    }
    for (int pass = 0; pass < p.passes; pass++) {
      clear(sum, 64);
      for (int b = 0; b < 2 * p.blocks; b++) {                     // 256 columns each
        if (p.split && half) skip(2);
        const int32 *piece[2];
        piece[0] = take(), piece[1] = take();
        acquire_greater_equal(own_free, 1);
        const ColumnPiece *mine = (const ColumnPiece *)piece[second];
        expand(mine->scale, mine->value, own, table);
        release(own_full, 1);
        used(), used();
        if (p.split && !half) skip(2);
        acquire_greater_equal(theirs_full, 1);
        products(jobs, own, weights[!second], second ? 48 + 10 : 48 + 8, second ? 8 : 32 + 10);
        release(48 + 15, 1);
        release(theirs_free, 1);
      }
      if (p.op == kPlanGated) {
        acquire_greater_equal(own_free, 1);
        gated_out(sum, own, r.take());
        release(own_free, 1);
        r.give();
      } else {
        for (int i = 0; i < 4; i++) {
          rows_out(sum + i * 2 * kGroupFloats, (bfloat16 *)r.take());
          r.give();
        }
      }
    }
  }
}
