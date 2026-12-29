// The NPU can return wrong numbers without an error: after a failed memory access, every later run did. So the host checks products W x = y
// while it works. It has sums of the rows of W with random signs, and the same sum of the rows of y must be sum * x. One dot product
// checks a whole group of rows.
#pragma once

struct Checks {
  enum { kInput, kOutput, kDown, kGated, kAttended, kSingle, kPrompt, kHead, kFollow, kKinds };
  static constexpr const char* names[kKinds] = {"input", "output", "feed-forward output", "feed-forward gate", "attention", "token", "prompt", "output layer", "output layer of the guesses"};
  // More than twice what rounding gives with 8,096 real prompts. Wrong numbers give about 1.
  static constexpr double limits[kKinds] = {0.15, 0.15, 0.15, 0.2, 0.25, 0.03, 0.005, 0.04, 0.02};
  unsigned next() { return state_ = state_ * 1664525 + 1013904223, state_ >> 8; }  // which token and which rows
  void note(int kind, double error) {
    require(error < limits[kind], std::string("the NPU returned wrong numbers: ") + names[kind] + ", error " + std::to_string(error));
  }

 private:
  unsigned state_ = 1;
};

class RowSums {
 public:
  static constexpr int kGroups = 16, kAll = kGroups;               // group g: rows 32 g to 32 g + 31 of every 512
  static __mmask8 signs(size_t eight) { return static_cast<__mmask8>((eight * 0x9e3779b97f4a7c15ull) >> 56); }  // of 8 rows

  void start(size_t rows, int columns) {
    rows_ = rows, columns_ = columns;
    sums_.assign(size_t(kGroups + 1) * columns, 0.f);
  }
  // Threads can add rows of different groups at the same time.
  void add(size_t row, int column, const float* values, int count) {
    float* to = &sums_[row / kRows % kGroups * columns_ + column];
    const __m512 sign = _mm512_set1_ps(signs(row / 8) >> row % 8 & 1 ? -1.f : 1.f);
    for (int i = 0; i < count; i += 16) _mm512_storeu_ps(to + i, _mm512_fmadd_ps(_mm512_loadu_ps(values + i), sign, _mm512_loadu_ps(to + i)));
  }
  void finish() {
    for (size_t i = 0; i < size_t(kGroups) * columns_; i++) sums_[size_t(kAll) * columns_ + i % columns_] += sums_[i];
    for (int g = 0; g <= kAll; g++) {
      double s = 0;
      for (int i = 0; i < columns_; i++) s += double(sums_[size_t(g) * columns_ + i]) * sums_[size_t(g) * columns_ + i];
      size_[g] = std::sqrt(s / columns_);
    }
  }
  void read(const Rows& rows) {                                    // Q4_0
    start(rows.size(), static_cast<int>(half_columns(rows)));
#pragma omp parallel for schedule(static)
    for (int g = 0; g < kGroups; g++)
      for (size_t r = size_t(g) * kRows; r < rows_; r += r % kRows == kRows - 1 ? (kGroups - 1) * kRows + 1 : 1)
        for (int b = 0; b < columns_; b += 32) {
          alignas(64) float v[32];
          unpack4(rows[r] + b / 32 * 18, v);
          add(r, b, v, 32);
        }
    finish();
  }
  // eight(i): rows 8 i to 8 i + 7 of the result for x. Returns the difference, relative to the size of such a sum.
  template <class F> double error(int g, const float* x, F eight) const {
    const float* s = &sums_[size_t(g) * columns_];
    __m512 a = _mm512_setzero_ps(), b = a, n = a, m = a;
    for (int i = 0; i < columns_; i += 32) {
      const __m512 v = _mm512_loadu_ps(x + i), w = _mm512_loadu_ps(x + i + 16);
      a = _mm512_fmadd_ps(v, _mm512_loadu_ps(s + i), a), b = _mm512_fmadd_ps(w, _mm512_loadu_ps(s + i + 16), b);
      n = _mm512_fmadd_ps(v, v, n), m = _mm512_fmadd_ps(w, w, m);
    }
    __m256 plus = _mm256_setzero_ps(), minus = plus;
    const size_t end = (rows_ + 7) / 8, count = g == kAll ? end : 4;
    for (size_t r = g == kAll ? 0 : size_t(g) * 4; r < end; r += g == kAll ? end : kGroups * 4)
      for (size_t i = r; i < std::min(r + count, end); i++) {
        const __m256 v = eight(i);
        const __mmask8 k = signs(i);
        plus = _mm256_mask_add_ps(plus, static_cast<__mmask8>(~k), plus, v), minus = _mm256_mask_add_ps(minus, k, minus, v);
      }
    const float have = _mm512_reduce_add_ps(_mm512_zextps256_ps512(_mm256_sub_ps(plus, minus)));
    const double want = _mm512_reduce_add_ps(_mm512_add_ps(a, b)), size = std::sqrt(double(_mm512_reduce_add_ps(_mm512_add_ps(n, m))));
    return std::abs(have - want) / (size_[g] * size + 1e-9);
  }
  struct Errors {
    double sums[kGroups] = {};
    int count = 0;
    double worst() const { return std::sqrt(*std::max_element(sums, sums + kGroups) / count); }
  };
  template <class F> void add_errors(Errors& to, int group, const float* x, F eight) const {  // -1: every group
    to.count++;
    for (int g = group < 0 ? 0 : group; g < (group < 0 ? kGroups : group + 1); g++) {
      const double e = error(g, x, eight);
      to.sums[g] += std::isfinite(e) ? e * e : INFINITY;
    }
  }
  static void unpack4(const uint8_t* p, float* v) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2)), low = _mm_set1_epi8(15), eight = _mm_set1_epi8(8);
    const __m512 scale = _mm512_set1_ps(half(p));
    _mm512_storeu_ps(v, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(q, low), eight)))));
    _mm512_storeu_ps(v + 16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), low), eight)))));
  }

 private:
  static size_t half_columns(const Rows& rows) { return size_t(rows[1] - rows[0]) / 18 * 32; }
  size_t rows_ = 0;
  int columns_ = 0;
  std::vector<float> sums_;
  double size_[kGroups + 1] = {};
};
