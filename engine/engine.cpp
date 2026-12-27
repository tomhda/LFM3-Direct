// LFM3-1.7B decoder. A token takes 12 NPU runs; every run goes from one attention to the next.
// The cores compute all matrix products, norms, SiLU, short convolutions and the output head (npu/lfm3.cc).
// The host computes attention between two runs. A prompt takes the same runs for 32 tokens at once (npu/prompt.cc).
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <omp.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "../npu/layout.h"

namespace {
constexpr int kDim = 2048, kFfn = 7680, kLayers = 24, kHeads = 16, kKv = 4, kHead = 128, kVocab = 128000;
constexpr int kConv = 7, kWindow = 256;
constexpr int kRows = 32, kRuns = 12, kPairs = kCores, kLanes = 16;  // kLanes: floats in a vector
constexpr float kEps = 1e-5f;
constexpr size_t kRow6 = kDim / 256 * 210, kRow4 = kDim / 32 * 18;  // bytes of 2,048 values as Q6_K and as Q4_0
constexpr int kBest = 256;                                           // logits computed again, see refine()

double now() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
// Names of files are UTF-8. The functions of Windows and XRT that take a char* expect the code page of the system.
std::filesystem::path file_path(const std::string& name) { return std::filesystem::path(reinterpret_cast<const char8_t*>(name.c_str())); }
std::vector<char> read_file(const std::string& name) {
  std::ifstream in(file_path(name), std::ios::binary | std::ios::ate);
  require(in.good(), "cannot open " + name);
  std::vector<char> data(static_cast<size_t>(in.tellg()));
  in.seekg(0);
  in.read(data.data(), data.size());
  require(in.good(), "cannot read " + name);
  return data;
}

// ---------------------------------------------------------------- GGUF
struct Tensor {
  std::vector<uint64_t> shape;  // shape[0] is the row length
  uint32_t type = 0;            // 0 F32, 2 Q4_0, 14 Q6_K
  const uint8_t* data = nullptr;
};

class Gguf {
 public:
  explicit Gguf(const std::string& path) {
    const HANDLE file = CreateFileW(file_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    require(file != INVALID_HANDLE_VALUE, "cannot open " + path);
    LARGE_INTEGER size;
    GetFileSizeEx(file, &size);
    end_ = size.QuadPart;
    const HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (map) view_.reset(static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0)));
    if (map) CloseHandle(map);  // the view keeps the file open
    CloseHandle(file);
    base_ = view_.get();
    require(base_ != nullptr, "cannot map " + path);
    require(get<uint32_t>() == 0x46554747 && get<uint32_t>() == 3, "not a GGUF v3 file");
    const auto tensors = get<uint64_t>(), pairs = get<uint64_t>();
    for (uint64_t i = 0; i < pairs; i++) {
      const auto key = text();
      const auto type = get<uint32_t>();
      if (key == "general.architecture") require(type == 8 && text() == "lfm3", "not an lfm3 model");
      else skip(type);
    }
    std::vector<std::pair<Tensor*, uint64_t>> offsets;
    for (uint64_t i = 0; i < tensors; i++) {
      Tensor& t = tensors_[text()];
      t.shape.resize(get<uint32_t>());
      for (auto& d : t.shape) d = get<uint64_t>();
      t.type = get<uint32_t>();
      offsets.emplace_back(&t, get<uint64_t>());
    }
    const uint64_t start = (at_ + 31) / 32 * 32;
    for (auto& [t, offset] : offsets) {
      require(start < end_ && offset < end_ - start, "truncated GGUF");
      t->data = base_ + start + offset;
    }
  }
  const Tensor& at(const std::string& name, uint32_t type, std::vector<uint64_t> shape) const {
    const auto it = tensors_.find(name);
    require(it != tensors_.end(), "missing tensor " + name);
    const Tensor& t = it->second;
    require(t.type == type && t.shape == shape, "unexpected type or shape: " + name);
    uint64_t bytes = type == 0 ? 4 : type == 2 ? 18 : 210;  // of a value, of 32 values or of 256 values
    for (auto d : shape) bytes *= d;
    require(bytes / (type == 0 ? 1 : type == 2 ? 32 : 256) <= uint64_t(base_ + end_ - t.data), "truncated GGUF: " + name);
    return t;
  }
  std::vector<float> floats(const std::string& name, std::vector<uint64_t> shape) const {
    const auto& t = at(name, 0, shape);
    size_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> out(n);
    std::memcpy(out.data(), t.data, n * 4);
    return out;
  }

 private:
  template <class T> T get() {
    require(at_ + sizeof(T) <= end_, "truncated GGUF");
    T v;
    std::memcpy(&v, base_ + at_, sizeof(T));
    at_ += sizeof(T);
    return v;
  }
  std::string text() {
    const auto n = get<uint64_t>();
    require(n <= end_ - at_, "truncated GGUF");
    std::string s(reinterpret_cast<const char*>(base_ + at_), n);
    at_ += n;
    return s;
  }
  void skip(uint32_t type) {
    static const int width[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) text();
    else if (type == 9) {
      const auto inner = get<uint32_t>();
      const auto n = get<uint64_t>();
      for (uint64_t i = 0; i < n; i++) skip(inner);
    } else {
      require(type < 13, "unknown GGUF value type");
      at_ += width[type];
    }
  }
  struct Unmap {
    void operator()(const uint8_t* p) const { UnmapViewOfFile(p); }
  };
  std::unique_ptr<const uint8_t, Unmap> view_;
  const uint8_t* base_ = nullptr;
  uint64_t at_ = 0, end_ = 0;
  std::unordered_map<std::string, Tensor> tensors_;
};

float half(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
uint16_t brain(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return static_cast<uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// ---------------------------------------------------------------- vector helpers
__m512 exp16(__m512 x) {
  x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.f)), _mm512_set1_ps(-87.f));
  const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f), r);
  __m512 p = _mm512_set1_ps(1.f / 720);
  for (float c : {1.f / 120, 1.f / 24, 1.f / 6, .5f, 1.f, 1.f}) p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, n);
}
void rms_norm(const float* x, const float* weight, int n, float* y) {
  __m512 s = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    s = _mm512_fmadd_ps(v, v, s);
  }
  const __m512 k = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(s) / n + kEps));
  for (int i = 0; i < n; i += 16)
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), k), _mm512_loadu_ps(weight + i)));
}
// ---------------------------------------------------------------- weights
using Rows = std::vector<const uint8_t*>;  // one pointer per Q4_0 row

void unpack6(const uint8_t* p, int8_t* q) {  // 256 values of a Q6_K block
  for (int j = 0; j < 2; j++)
    for (int l = 0; l < 32; l++) {
      const uint8_t a = p[j * 64 + l], b = p[j * 64 + l + 32], h = p[128 + j * 32 + l];
      int8_t* o = q + j * 128 + l;
      o[0] = ((a & 15) | (h & 3) << 4) - 32;
      o[32] = ((b & 15) | (h >> 2 & 3) << 4) - 32;
      o[64] = ((a >> 4) | (h >> 4 & 3) << 4) - 32;
      o[96] = ((b >> 4) | (h >> 6 & 3) << 4) - 32;
    }
}
void row6(const uint8_t* p, float* y) {
  int8_t q[256];
  for (int b = 0; b < kDim / 256; b++, p += 210) {
    unpack6(p, q);
    for (int i = 0; i < 256; i++) y[b * 256 + i] = half(p + 208) * static_cast<int8_t>(p[192 + i / 16]) * q[i];
  }
}

float dot6(const uint8_t* p, const float* x) {  // a row of the output layer times x
  const __m512i low = _mm512_set1_epi8(15), two = _mm512_set1_epi8(48), middle = _mm512_set1_epi8(32);
  __m512 y = _mm512_setzero_ps();
  for (int b = 0; b < kDim / 256; b++, p += 210) {
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < 2; j++) {
      const __m512i a = _mm512_loadu_si512(p + j * 64);
      const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + j * 32));
      const __m512i high = _mm512_inserti64x4(_mm512_castsi256_si512(h), _mm256_srli_epi16(h, 2), 1);
      const __m512i q[2] = {_mm512_or_si512(_mm512_and_si512(a, low), _mm512_and_si512(_mm512_slli_epi16(high, 4), two)),
                            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(a, 4), low), _mm512_and_si512(high, two))};
      for (int k = 0; k < 2; k++) {
        alignas(64) int8_t v[64];
        _mm512_store_si512(v, _mm512_sub_epi8(q[k], middle));
        for (int i = 0; i < 4; i++, x += 16) {
          const __m512 value = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(v + i * 16))));
          sum = _mm512_fmadd_ps(_mm512_mul_ps(value, _mm512_loadu_ps(x)), _mm512_set1_ps(static_cast<int8_t>(p[192 + j * 8 + k * 4 + i])), sum);
        }
      }
    }
    y = _mm512_fmadd_ps(sum, _mm512_set1_ps(half(p + 208)), y);
  }
  return _mm512_reduce_add_ps(y);
}
// 2,048 values as Q4_0. Of a few scales, the one with the smallest squared error.
void row4(const float* v, uint8_t* out) {
  for (int g = 0; g < kDim / 32; g++, v += 32, out += 18) {
    const __m512 a = _mm512_loadu_ps(v), b = _mm512_loadu_ps(v + 16);
    float big = 0;
    for (int i = 0; i < 32; i++)
      if (std::abs(v[i]) > std::abs(big)) big = v[i];
    float scale = 0, best = 0;
    __m512 qa = _mm512_setzero_ps(), qb = qa;
    for (float to = -8.6f; big != 0 && to < -5.7f; to += 0.4f) {
      const __m512 k = _mm512_set1_ps(to / big), low = _mm512_set1_ps(-8.f), high = _mm512_set1_ps(7.f);
      const auto round = [&](__m512 x) { return _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(x, k), 0), low), high); };
      const __m512 c = round(a), d = round(b);
      const float vq = _mm512_reduce_add_ps(_mm512_fmadd_ps(a, c, _mm512_mul_ps(b, d))), qq = _mm512_reduce_add_ps(_mm512_fmadd_ps(c, c, _mm512_mul_ps(d, d)));
      if (vq * vq <= best * qq) continue;
      best = vq * vq / qq;
      scale = vq / qq;
      qa = c;
      qb = d;
    }
    const uint16_t h = static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(scale), 0)));
    std::memcpy(out, &h, 2);
    const __m128i eight = _mm_set1_epi8(8), l = _mm_add_epi8(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qa)), eight), u = _mm_add_epi8(_mm512_cvtepi32_epi8(_mm512_cvtps_epi32(qb)), eight);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2), _mm_or_si128(l, _mm_slli_epi16(u, 4)));
  }
}

// One chunk holds 16 blocks: 32 bfloat16 scales, then 32 rows of 32 4-bit values.
void pack4(const Rows& rows, size_t first, int column, uint8_t* out) {
  alignas(64) uint8_t chunk[kChunkBytes];
  for (int b = 0; b < 16; b++) {
    uint8_t *scales = chunk + b * 576, *q = scales + 64, value[kRows][32];
    for (int r = 0; r < kRows; r++) {
      uint16_t scale = 0;
      if (first + r < rows.size()) {
        const uint8_t* src = rows[first + r] + (column * 16 + b) * 18;
        scale = brain(half(src));
        for (int i = 0; i < 16; i++) {
          value[r][i] = src[2 + i] & 15;
          value[r][i + 16] = src[2 + i] >> 4;
        }
      } else {
        std::memset(value[r], 8, 32);
      }
      std::memcpy(scales + r * 2, &scale, 2);
    }
    for (int i = 0; i < 32; i++)
      for (int r = 0; r < kRows; r += 2) q[i * 16 + r / 2] = value[r][i] | value[r + 1][i] << 4;
  }
  std::memcpy(out, chunk, kChunkBytes);
}
// A piece holds 32 rows x 256 columns, 4-bit values with sign. Rows behind the last one are 0.
void pack_piece(const Rows& rows, size_t first, int column, uint8_t* out) {
  alignas(64) Piece piece{};
  const __m128i low = _mm_set1_epi8(15), pair = _mm_set1_epi16(0x1001), sign = _mm_set1_epi8(static_cast<char>(0x88));
  for (int r = 0; r < kRows && first + r < rows.size(); r++) {
    const uint8_t* src = rows[first + r] + column * 8 * 18;
    for (int b = 0; b < 8; b++, src += 18) {
      piece.scale[r / 8][b][r % 8] = brain(half(src));
      const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
      const __m128i a = _mm_maddubs_epi16(_mm_and_si128(q, low), pair), c = _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(q, 4), low), pair);
      alignas(16) uint8_t v[16];
      _mm_store_si128(reinterpret_cast<__m128i*>(v), _mm_xor_si128(_mm_packus_epi16(a, c), sign));
      for (int i = 0; i < 4; i++) std::memcpy(piece.value[r / 8][b][i] + r % 8 * 4, v + i * 4, 4);
    }
  }
  std::memcpy(out, &piece, kPieceBytes);
}

// ---------------------------------------------------------------- NPU
enum { kFirst, kMiddle, kLast, kLastNoHead, kPromptFirst, kPromptMiddle, kPromptLast, kShapes };
struct Shape {
  const char* name;
  int stride, chunks, results;  // the same table is in build.py. Prompts: pieces per pair of cores, groups per core
};
constexpr Shape shapes[kShapes] = {{"first", 524, 524, 65}, {"middle", 475, 475, 61}, {"last", 1447, 1447, 304}, {"last_no_head", 1447, 447, 54},
                                   {"prompt_first", 1052, 1052, 19}, {"prompt_middle", 952, 952, 15}, {"prompt_last", 502, 502, 8}};
constexpr size_t result_bytes(int shape) { return size_t(shapes[shape].results) * (shape < kPromptFirst ? kRoundBytes : 2 * kPairs * kGroupBytes); }
// The streams of the cores start at multiples of 512 KB, as in graph.py. The NPU reads them about 3% faster than streams that follow each other.
constexpr size_t kStreamAlign = 512 << 10;
constexpr size_t stream_bytes(int shape) { return (size_t(shapes[shape].stride) * kChunkBytes + kStreamAlign - 1) / kStreamAlign * kStreamAlign; }

// One xclbin with its shapes. Buffers can be shared between two of them.
class Npu {
 public:
  Npu(xrt::device& device, const std::string& dir, const char* name, int first, int last) : device_(device) {
    const xrt::xclbin bin(read_file(dir + "/" + name));
    context_ = xrt::hw_context(device_, device_.register_xclbin(bin));
    kernel_ = xrt::kernel(context_, bin.get_kernels().at(0).get_name());
    size_t bytes = 0;
    for (int i = first; i <= last; i++) {
      const auto code = read_file(dir + "/" + shapes[i].name + ".bin");
      words_[i] = static_cast<uint32_t>(code.size() / 4);
      code_[i] = xrt::bo(device_, code.size(), xrt::bo::flags::cacheable, kernel_.group_id(1));
      std::memcpy(code_[i].map<char*>(), code.data(), code.size());
      code_[i].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      bytes = std::max(bytes, result_bytes(i));
    }
    results_ = xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(4));
  }
  xrt::bo buffer(size_t bytes) { return xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(3)); }
  xrt::run prepare(int shape, const xrt::bo& weights) {
    xrt::run run(kernel_);
    run.set_arg(0, 3u);
    run.set_arg(1, code_[shape]);
    run.set_arg(2, words_[shape]);
    run.set_arg(3, weights);
    run.set_arg(4, results_);
    return run;
  }
  // The results stay valid until the next run. The driver reports the end of a run about 60 us after the last result has arrived, so
  // the host fills the end of every result stream with marks, sleeps for the first part of a run and then waits until no mark is left.
  // The report is collected during the next run or by finish(). In 21,000 runs no line arrived after the last one of its stream.
  // The marks must not be streaming stores: some stayed in the cache and later replaced results.
  template <class T> const T* execute(int shape, xrt::run& run) {
    char* const data = results_.map<char*>();
    const size_t bytes = result_bytes(shape);
    const size_t streams = shape < kPromptFirst ? 1 : kPairs, stream = bytes / streams, watched = shape < kPromptFirst ? kRoundBytes : 2 * kGroupBytes;
    const __m512i marks = _mm512_set1_epi32(kMark);
    if (last_ == &run) finish();  // it cannot start again before
    for (size_t end = stream; end <= bytes; end += stream)
      for (size_t at = end - watched; at < end; at += 64) _mm512_store_si512(data + at, marks), _mm_clflushopt(data + at);
    _mm_mfence();
    run.start();
    std::swap(running_, before_);
    std::swap(running_shape_, before_shape_);
    running_ = run;
    last_ = &run;
    running_shape_ = shape;
    const double started = now(), limit = started + 50;
    try {
      collect(before_, before_shape_);
    } catch (...) {
      running_.wait(std::chrono::milliseconds(2000));  // the caller may change the weights after an error
      throw;
    }
    if (usual_[shape] > kAwake) {
      LARGE_INTEGER due;  // in units of 100 ns from now
      due.QuadPart = -static_cast<LONGLONG>((usual_[shape] - kAwake) * 1e4);
      if (timer_ && SetWaitableTimer(timer_.get(), &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer_.get(), 100);
    }
    const auto arrived = [&] {
      for (size_t end = stream; end <= bytes; end += stream)
        for (size_t at = end - watched; at < end; at += 64)
          while (_mm512_cmpeq_epi32_mask(_mm512_load_si512(data + at), marks)) {
            _mm_clflushopt(data + at);
            _mm_mfence();
            _mm_pause();
            if (now() > limit) return false;
          }
      return true;
    };
    if (!arrived()) finish();  // the report decides
    const double took = now() - started;
    usual_[shape] = usual_[shape] == 0 ? took : std::min(took, usual_[shape] + 0.01);
    results_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    return results_.map<const T*>();
  }
  void finish() {
    last_ = nullptr;
    collect(running_, running_shape_);
  }

  ~Npu() {
    for (auto* run : {&before_, &running_})
      try {
        if (*run) run->wait(std::chrono::milliseconds(2000));
      } catch (...) {
      }
  }

 private:
  static constexpr int kMark = 0x7fdeadbe;  // a NaN that no result contains
  void collect(xrt::run& run, int shape) {
    if (!run) return;
    const auto state = run.wait(std::chrono::milliseconds(2000));
    require(state == ERT_CMD_STATE_COMPLETED, std::string("NPU run failed: ") + shapes[shape].name + " state " + std::to_string(state));
    run = {};
  }

  struct Close {
    void operator()(void* handle) const { CloseHandle(handle); }
  };
  static constexpr double kAwake = 0.7;  // ms before the usual end of a run. The timer of Windows can be 0.5 ms late.
  double usual_[kShapes] = {};           // ms from the start to the last result
  std::unique_ptr<void, Close> timer_{CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)};
  xrt::run running_, before_;            // the runs whose end the driver has not reported yet
  const xrt::run* last_ = nullptr;       // the same one, as its owner knows it
  int running_shape_ = 0, before_shape_ = 0;
  xrt::device& device_;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  xrt::bo code_[kShapes], results_;
  uint32_t words_[kShapes] = {};
};

// ---------------------------------------------------------------- model
struct Layer {
  bool attention = false, sliding = false;
  std::vector<float> norm, post_norm, ffn_norm, post_ffn_norm, q_norm, k_norm, conv;
  std::vector<float> keys, values;  // [kv head][position][128]
  Rows in, out, gate, up, down;     // used while packing
};
struct Part {  // a stage as the host sees it
  Stage stage{};
  int layer = 0;
  Rows *stream[2] = {}, *plain = nullptr;
  const float *post = nullptr, *next_norm = nullptr;
  int tail_chunk = 0, first_round = 0, blocks_at = 0;  // blocks_at: first round with tail results
};
struct Run {
  int shape = kMiddle;
  std::vector<Part> parts;
  xrt::bo weights;
  uint8_t* data = nullptr;
  xrt::run run, short_run;
  uint8_t* chunk(int core, int index) const { return data + core * stream_bytes(shape) + size_t(index) * kChunkBytes; }
};
struct PromptRun {  // the same stages for a batch of tokens
  int shape = kPromptMiddle;
  Steps steps{};
  std::vector<int> states;  // for each convolution, the first of its 4 tail pieces; they are kStateStride apart
  xrt::bo weights;
  uint8_t* data = nullptr;
  xrt::run run;
  size_t offset(int pair, int index) const { return (size_t(pair) * shapes[shape].stride + index) * kPieceBytes; }
};
constexpr int kStateStride = 3 * 8 + 1;
enum { kTestConvIn, kTestConvOut, kTestFfn, kTestAttnIn, kTestHead, kTestPrompt, kTests };
struct Angles {
  float cos[2][64], sin[2][64];
};

class Model {
 public:
  Model(const std::string& path, const std::string& kernels, int context, int threads) : context_(context), file_(path), device_(0),
        npu_(device_, kernels, "lfm3.xclbin", kFirst, kLastNoHead), prompt_npu_(device_, kernels, "prompt.xclbin", kPromptFirst, kPromptLast) {
    omp_set_num_threads(threads);
    // Without this, Windows moves the threads of a process in the background to the slower cores.
    PROCESS_POWER_THROTTLING_STATE power{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &power, sizeof power);
    table_ = file_.at("token_embd.weight", 14, {kDim, kVocab}).data;
    norm_ = file_.floats("output_norm.weight", {kDim});
    std::vector<uint8_t> head(size_t(kVocab) * kRow4);
    head_.resize(kVocab);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < kVocab; r++) {
      float v[kDim];
      row6(table_ + size_t(r) * kRow6, v);
      row4(v, &head[size_t(r) * kRow4]);
      head_[r] = &head[size_t(r) * kRow4];
    }
    for (int l = 0; l < kLayers; l++) load(l);
    for (int i = 0; i < kRuns; i++) build(i), build_prompt(i);
    // Pairs 32..63 are not rotated in full attention layers (partial rotary factor 0.5).
    for (int i = 0; i < 64; i++) {
      inv_freq_[0][i] = i < 32 ? std::pow(1e6, -i / 64.0) : 0.0;
      inv_freq_[1][i] = std::pow(1e4, -i / 64.0);
    }
    self_test();
    npu_.finish();
    prompt_npu_.finish();
    for (auto& l : layers_) l.in = l.out = l.gate = l.up = l.down = Rows();
    head_ = Rows();
    reset();
  }

  void reset() { restore(0, std::vector<float>(kSavedFloats).data()); }

  // The convolution states at the current position. The keys and values of earlier positions stay where they are,
  // so restore() needs nothing else to go back to this position.
  void save(float* out) {
    rings([&](Run& run, const Part& part, int c) {
      std::memcpy(out, run.chunk(c, part.tail_chunk) + kTailState, kRingFloats * 4);
      out += kRingFloats;
    });
  }
  void restore(int position, const float* in) {
    require(position >= 0 && position <= position_, "can only go back");
    position_ = position;
    rings([&](Run& run, const Part& part, int c) {
      std::memcpy(run.chunk(c, part.tail_chunk) + kTailState, in, kRingFloats * 4);
      in += kRingFloats;
      set_slot(run, part, c, position % kConv);
      sync(run, c, part.tail_chunk, kTailState + kRingFloats * 4);
    });
  }

  // The output layer on the NPU has 4-bit weights. That is enough to find the best tokens: their logits are computed again with the
  // 6-bit weights of the file.
  void refine(const float* h, float* logits) const {
    constexpr int kGroups = kVocab / kLanes;
    alignas(64) float x[kDim];
    float best[kGroups], sorted[kGroups];
    rms_norm(h, norm_.data(), kDim, x);
    for (int g = 0; g < kGroups; g++) best[g] = _mm512_reduce_max_ps(_mm512_loadu_ps(logits + g * kLanes));
    std::copy_n(best, kGroups, sorted);
    std::nth_element(sorted, sorted + kBest - 1, sorted + kGroups, std::greater<float>());
    const float limit = sorted[kBest - 1];
    for (int g = 0; g < kGroups; g++) {
      if (best[g] < limit) continue;
      for (int t = g * kLanes; t < (g + 1) * kLanes; t++)
        if (logits[t] >= limit) logits[t] = dot6(table_ + size_t(t) * kRow6, x);
    }
  }
  void step(int token, float* logits) {
    require(position_ < context_, "context is full");
    require(token >= 0 && token < kVocab, "token out of range");
    const double begin = now();
    alignas(64) float h[kDim], x[kDim];
    row6(table_ + size_t(token) * kRow6, h);
    rms_norm(h, layers_[0].norm.data(), kDim, x);
    const Angles angles = rotation(position_);
    for (auto& run : runs_) {
      const bool no_head = run.shape == kLast && !logits;
      send(run, h, x, static_cast<int>(run.parts.size()) - no_head);
      const double start = now();
      const Block* blocks = npu_.execute<Block>(no_head ? kLastNoHead : run.shape, no_head ? run.short_run : run.run);
      times[1] += now() - start;
      receive(run, blocks, h);
      const Part& last = run.parts.back();
      if (run.shape == kLast) {
        if (!logits) continue;
        copy_rows(blocks + last.first_round * kCores, last.stage.rounds, logits);
        refine(h, logits);
      } else {
        alignas(64) float y[7 * 512];
        copy_rows(blocks + last.first_round * kCores, 7, y);
        const double at = now();
        Layer& l = layers_[last.layer];
        remember(l, y, position_, angles);
#pragma omp parallel for schedule(static) if (position_ >= 256)
        for (int kv = 0; kv < kKv; kv++) attend(l, y, position_, kv, angles, x);
        times[2] += now() - at;
      }
    }
    npu_.finish();
    position_++;
    times[0] += now() - begin;
  }

  // Read `count` tokens without computing logits.
  void prompt(const int* tokens, int count) {
    require(count >= 0 && count <= context_ - position_, "context is full");
    for (int i = 0; i < count; i++) require(tokens[i] >= 0 && tokens[i] < kVocab, "token out of range");
    for (; count > 0; tokens += kTokens, count -= kTokens) batch(tokens, std::min(count, kTokens));
    prompt_npu_.finish();
  }

  double times[3] = {}, test_error[kTests] = {};
  // Each core keeps the states of the last 7 tokens for its 128 rows of each of the 13 convolution layers.
  static constexpr int kRingFloats = kConv * 128, kSavedFloats = 13 * kCores * kRingFloats;

 private:
  template <class F> void rings(F f) {
    for (auto& run : runs_)
      for (auto& part : run.parts)
        if (part.stage.op == kShortConv)
          for (int c = 0; c < kCores; c++) f(run, part, c);
  }
  void load(int l) {
    Layer& layer = layers_[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    const auto rows = [&](const std::string& name, uint64_t in, uint64_t out, Rows& list) {
      const auto& t = file_.at(p + name, 2, {in, out});
      for (uint64_t r = 0; r < out; r++) list.push_back(t.data + r * (in / 32 * 18));
    };
    layer.attention = l >= 2 && l % 2 == 0;
    layer.sliding = layer.attention && l % 4 == 0;
    layer.norm = file_.floats(p + "attn_norm.weight", {kDim});
    layer.post_norm = file_.floats(p + "post_attention_norm.weight", {kDim});
    layer.ffn_norm = file_.floats(p + "ffn_norm.weight", {kDim});
    layer.post_ffn_norm = file_.floats(p + "post_ffw_norm.weight", {kDim});
    if (layer.attention) {
      rows("attn_q.weight", kDim, kDim, layer.in);
      rows("attn_k.weight", kDim, kKv * kHead, layer.in);
      rows("attn_v.weight", kDim, kKv * kHead, layer.in);
      rows("attn_gate.weight", kDim, kHeads, layer.in);
      layer.q_norm = file_.floats(p + "attn_q_norm.weight", {kHead});
      layer.k_norm = file_.floats(p + "attn_k_norm.weight", {kHead});
      layer.keys.resize((size_t(kKv) * context_ + 8) * kHead);  // attend_batch() reads up to 5 more keys
      layer.values.resize(size_t(kKv) * context_ * kHead);
    } else {
      rows("shortconv.in_proj.weight", kDim, 3 * kDim, layer.in);  // B, C, x
      const auto c = file_.floats(p + "shortconv.conv.weight", {kConv, kDim});
      layer.conv.resize(kConv * kDim);
      for (int i = 0; i < kDim; i++)
        for (int k = 0; k < kConv; k++) layer.conv[k * kDim + i] = c[i * kConv + k];
    }
    rows(layer.attention ? "attn_output.weight" : "shortconv.out_proj.weight", kDim, kDim, layer.out);
    rows("ffn_gate.weight", kDim, kFfn, layer.gate);
    rows("ffn_up.weight", kDim, kFfn, layer.up);
    rows("ffn_down.weight", kFfn, kDim, layer.down);
  }

  void add_attention_in(Run& run, int l) {
    Part p;
    p.layer = l;
    p.stage.rounds = 7;
    p.stage.sub = 1;
    p.stage.round_chunks = 4;
    p.stream[0] = &layers_[l].in;
    run.parts.push_back(p);
  }
  void add_convolution(Run& run, int l) {
    Part p;
    p.layer = l;
    p.stage.op = kShortConv;
    p.stage.groups = 12;
    p.stage.group_chunks = 4;
    p.stage.blocks = 4;
    p.stage.tail = 1;
    p.plain = &layers_[l].in;
    run.parts.push_back(p);
  }
  // The output projection and the feed-forward block. Both end with a post norm, the residual and the next norm.
  void add_rest(Run& run, int l) {
    Layer& layer = layers_[l];
    Part p;
    p.layer = l;
    p.stage.op = kResidual;
    p.stage.groups = 4;
    p.stage.group_chunks = 4;
    p.stage.before = p.stage.tail = 1;
    p.stage.blocks = 4;
    p.stage.wide = !layer.attention;
    p.plain = &layer.out;
    p.post = layer.post_norm.data();
    p.next_norm = layer.ffn_norm.data();
    run.parts.push_back(p);
    p.stage.rounds = kFfn / 512;
    p.stage.sub = 2;
    p.stage.round_chunks = 4;
    p.stage.gate = p.stage.wide = 1;
    p.stage.group_chunks = kFfn / 512;
    p.stream[0] = &layer.gate;
    p.stream[1] = &layer.up;
    p.plain = &layer.down;
    p.post = layer.post_ffn_norm.data();
    p.next_norm = l + 1 < kLayers ? layers_[l + 1].norm.data() : norm_.data();
    run.parts.push_back(p);
  }

  void build(int index) {
    Run& run = runs_[index];
    run.shape = index == 0 ? kFirst : index == kRuns - 1 ? kLast : kMiddle;
    if (index == 0) {
      add_convolution(run, 0);
      add_rest(run, 0);
    } else {
      add_rest(run, index * 2);
    }
    add_convolution(run, index * 2 + 1);
    add_rest(run, index * 2 + 1);
    if (index < kRuns - 1) {
      add_attention_in(run, index * 2 + 2);
    } else {
      Part head;
      head.stage.rounds = kVocab / 512;
      head.stage.sub = 1;
      head.stage.round_chunks = kDim / 512;
      head.stream[0] = &head_;
      run.parts.push_back(head);
    }
    const Shape& shape = shapes[run.shape];
    int chunks = 2, rounds = 0;
    for (auto& p : run.parts) {
      const Stage& s = p.stage;
      chunks += s.rounds * s.sub * s.round_chunks + s.groups * s.group_chunks;
      p.tail_chunk = chunks;
      chunks += s.tail;
      p.first_round = rounds;
      p.blocks_at = rounds + s.rounds + s.before;
      rounds = p.blocks_at + s.blocks;
    }
    require(chunks == shape.chunks && rounds == shape.results, std::string("the stages do not match build.py: ") + shape.name);
    run.weights = npu_.buffer(kCores * stream_bytes(run.shape));
    run.data = run.weights.map<uint8_t*>();
#pragma omp parallel for schedule(static)
    for (int core = 0; core < kCores; core++) fill(run, core);
    run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    run.run = npu_.prepare(run.shape, run.weights);
    if (run.shape == kLast) run.short_run = npu_.prepare(kLastNoHead, run.weights);
  }
  void fill(Run& run, int core) const {
    int at = 2;
    for (size_t i = 0; i < run.parts.size(); i++) {
      const Part& p = run.parts[i];
      const Stage& s = p.stage;
      for (int r = 0; r < s.rounds; r++)
        for (int sub = 0; sub < s.sub; sub++)
          for (int c = 0; c < s.round_chunks; c++) {
            const size_t row = size_t(r * kCores + core) * kRows;
            pack4(*p.stream[sub], row, c, run.chunk(core, at++));
          }
      for (int g = 0; g < s.groups; g++)
        for (int c = 0; c < s.group_chunks; c++) pack4(*p.plain, size_t(g * kCores + core) * kRows, c, run.chunk(core, at++));
      if (!s.tail) continue;
      uint8_t* tail = run.chunk(core, at++);
      std::memset(tail, 0, kChunkBytes);
      std::memcpy(tail, &run.parts[i + 1].stage, sizeof(Stage));  // a stage with a tail is never the last one
      for (int r = 0; r < 4; r++) {
        const int row = (r * kCores + core) * kRows;
        if (s.op == kResidual) std::memcpy(tail + kTailPost + r * 128, p.post + row, 128);
        else
          for (int k = 0; k < kConv; k++) std::memcpy(tail + kTailConv + k * 512 + r * 128, &layers_[p.layer].conv[size_t(k) * kDim + row], 128);
      }
      if (s.op == kResidual) std::memcpy(tail + kTailNorm, p.next_norm, kDim * 4);
    }
  }

  void build_prompt(int index) {
    const Run& from = runs_[index];
    PromptRun& run = prompt_runs_[index];
    run.shape = index == 0 ? kPromptFirst : index == kRuns - 1 ? kPromptLast : kPromptMiddle;
    run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
    run.data = run.weights.map<uint8_t*>();
    // The last run ends with the states of the last layer: a prompt needs no residual behind them.
    const size_t parts = run.shape == kPromptLast ? 3 : from.parts.size();
    int at = kInitPieces;
    for (size_t i = 0; i < parts; i++) {
      const Part& p = from.parts[i];
      const bool convolution = p.stage.op == kShortConv;
      run.steps.op[run.steps.count++] = convolution ? kStepConvolution : p.stage.op == kNothing ? kStepAttention : p.stage.gate ? kStepFeedForward : kStepOutput;
      if (convolution) run.states.push_back(at + kStateStride - 1);
      int next = at;
#pragma omp parallel for schedule(static)
      for (int pair = 0; pair < kPairs; pair++) {
        const int end = fill_prompt(run, p, pair, at);
        if (pair == 0) next = end;
      }
      at = next;
    }
    require(at == shapes[run.shape].chunks, std::string("the steps do not match build.py: ") + shapes[run.shape].name);
    run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    run.run = prompt_npu_.prepare(run.shape, run.weights);
  }
  // The pieces of a step for one pair of cores, in the order of npu/prompt.cc. Returns the position behind them.
  int fill_prompt(const PromptRun& run, const Part& p, int pair, int at) const {
    // `count` groups of rows from `group`, for the columns [512 * column, 512 * (column + 1))
    const auto products = [&](std::initializer_list<const Rows*> lists, int group, int count, int column) {
      for (int half = 0; half < 2; half++)
        for (const Rows* rows : lists)
          for (int g = group; g < group + count; g++) pack_piece(*rows, size_t(g * kPairs + pair) * kRows, column * 2 + half, run.data + run.offset(pair, at++));
    };
    const auto tail = [&] {
      uint8_t* piece = run.data + run.offset(pair, at++);
      std::memset(piece, 0, kPieceBytes);
      return piece;
    };
    const Layer& layer = layers_[p.layer];
    if (p.stage.op == kShortConv) {
      for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++)
          for (int half = 0; half < 2; half++)
            for (int part = 0; part < 3; part++)  // B, C, x
              pack_piece(layer.in, size_t((part * 4 + r) * kPairs + pair) * kRows, c * 2 + half, run.data + run.offset(pair, at++));
        auto* values = reinterpret_cast<ConvolutionTail*>(tail());
        for (int k = 0; k < kConv; k++) std::memcpy(values->weight[k], &layer.conv[size_t(k) * kDim + (r * kPairs + pair) * kRows], kRows * 4);
      }
      return at;
    }
    if (p.stage.op == kNothing) {
      for (int c = 0; c < 4; c++) products({&layer.in}, 0, 4, c);
      for (int c = 0; c < 4; c++) products({&layer.in}, 4, 3, c);
      return at;
    }
    if (p.stage.gate) {
      for (int block = 0; block < kFfn / 512; block++) {
        for (int c = 0; c < 4; c++) products({&layer.gate, &layer.up}, block, 1, c);
        if (block > 0) products({&layer.down}, 0, 4, block - 1);
      }
      products({&layer.down}, 0, 4, kFfn / 512 - 1);
    } else {
      for (int c = 0; c < 4; c++) products({&layer.out}, 0, 4, c);
    }
    auto* values = reinterpret_cast<ResidualTail*>(tail());
    for (int r = 0; r < 4; r++) {
      std::memcpy(values->post[r], p.post + (r * kPairs + pair) * kRows, kRows * 4);
      std::memcpy(values->norm[r], p.next_norm + (r * kPairs + pair) * kRows, kRows * 4);
    }
    return at;
  }

  static void sync(Run& run, int core, int chunk, size_t bytes) {
    run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, run.chunk(core, chunk) - run.data);
  }
  static void set_slot(Run& run, const Part& part, int core, int32_t slot) {
    std::memcpy(run.chunk(core, part.tail_chunk) + kTailSlot, &slot, 4);
  }

  void send(Run& run, const float* h, const float* x, int stages) {
    alignas(64) uint8_t object[kNarrowBytes] = {};
    auto* sums = reinterpret_cast<float*>(object);
    auto* half_x = reinterpret_cast<uint16_t*>(object + kNarrowX);
    for (int b = 0; b < kDim / 32; b++) {
      __m512 sum = _mm512_setzero_ps();
      for (int i = 0; i < 32; i += 16) {
        const __m256bh y = _mm512_cvtneps_pbh(_mm512_loadu_ps(x + b * 32 + i));
        __m256i v;
        std::memcpy(&v, &y, 32);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(half_x + b * 32 + i), v);
        sum = _mm512_add_ps(sum, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)));
      }
      sums[b] = -136.f * _mm512_reduce_add_ps(sum);
    }
    Stage first = run.parts[0].stage;
    first.stages = stages;
    for (int c = 0; c < kCores; c++) {
      uint8_t* init = run.chunk(c, 0);
      std::memcpy(init, &first, sizeof first);
      std::memcpy(init + kInitBody, h, kDim * 4);
      std::memcpy(init + kChunkBytes, object, kNarrowBytes);
      sync(run, c, 0, kChunkBytes + kNarrowBytes);
    }
  }
  static void copy_rows(const Block* blocks, int rounds, float* y) {
    for (int i = 0; i < rounds * kCores; i++) std::memcpy(y + i * kRows, blocks[i].wide, kRows * 4);
  }
  // Store the new convolution states and read back the residual.
  void receive(Run& run, const Block* blocks, float* h) {
    const int slot = position_ % kConv, next = (position_ + 1) % kConv;
    const Part* residual = nullptr;
    for (auto& p : run.parts) {
      if (p.stage.op == kResidual) residual = &p;
      if (p.stage.op != kShortConv) continue;
      for (int c = 0; c < kCores; c++) {
        auto* state = run.chunk(c, p.tail_chunk) + kTailState + slot * 512;
        for (int r = 0; r < 4; r++) std::memcpy(state + r * 128, blocks[(p.blocks_at + r) * kCores + c].wide, 128);
        set_slot(run, p, c, next);
        sync(run, c, p.tail_chunk, 64 + kTailSlot);
        run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, 512, state - run.data);
      }
    }
    copy_rows(blocks + residual->blocks_at * kCores, 4, h);
  }

  // ---------------------------------------------------------------- 32 tokens at once
  // The position of 8 values of one token in a group.
  static size_t unit(int token, int eight) { return size_t(eight * 2 + token % kCoreTokens / 8) * kUnitFloats + token % 8 * 8; }
  static void spread(const float* y, int token, float* groups) {  // 2,048 values of a token -> [pair][core][4 groups]
    for (int row = 0; row < kDim; row += 8)
      std::memcpy(groups + (size_t(row / 32 % kPairs * 2 + token / kCoreTokens) * 4 + row / 512) * kGroupFloats + unit(token, row / 8 % 4), y + row, 32);
  }
  // Where the results of a pair start, for the core of this token. They are ordered [pair][group][core].
  static const float* result(const float* groups, int shape, int pair, int group, int token) {
    return groups + (size_t(pair * shapes[shape].results + group) * 2 + token / kCoreTokens) * kGroupFloats;
  }

  // Run the steps up to the next attention. h and x are ordered like the output of spread().
  const float* execute_prompt(PromptRun& run, const float* h, const float* x) {
    for (int pair = 0; pair < kPairs; pair++) {
      const size_t at = run.offset(pair, 0);
      std::memcpy(run.data + at, &run.steps, sizeof(Steps));
      for (int i = 0; i < kInitPieces; i++)  // h and x of the first core, then h and x of the second one: see run() in npu/prompt.cc
        std::memcpy(run.data + at + size_t(i) * kPieceBytes + kInitGroups, (i < 4 ? h : x) + size_t(pair * 4 + i % 4) * 2 * kGroupFloats, 2 * kGroupBytes);
      run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, size_t(kInitPieces) * kPieceBytes, at);
    }
    const double start = now();
    const float* groups = prompt_npu_.execute<float>(run.shape, run.run);
    times[1] += now() - start;
    return groups;
  }
  void batch(const int* tokens, int count) {
    const double begin = now();
    std::vector<float> &h = batch_h_, &x = batch_x_, &y = batch_y_;
    Angles angles[kTokens];
#pragma omp parallel for schedule(static)
    for (int t = 0; t < kTokens; t++) {
      alignas(64) float row[kDim], normal[kDim];
      row6(table_ + size_t(tokens[std::min(t, count - 1)]) * kRow6, row);
      rms_norm(row, layers_[0].norm.data(), kDim, normal);
      spread(row, t, h.data());
      spread(normal, t, x.data());
      angles[t] = rotation(position_ + t);
    }
    for (int i = 0; i < kRuns; i++) {
      Run& single = runs_[i];
      PromptRun& run = prompt_runs_[i];
      size_t convolution = 0;
      for (auto& p : single.parts)
        if (p.stage.op == kShortConv && convolution < run.states.size()) load_states(single, p, run, run.states[convolution++]);
      const float* groups = execute_prompt(run, h.data(), x.data());
      int at = 0;
      for (auto& p : single.parts)
        if (p.stage.op == kShortConv) {
          remember_states(single, p, groups, run.shape, at, count);
          at += 4;
        }
      if (run.shape == kPromptLast) break;
      const double start = now();
      Layer& l = layers_[single.parts.back().layer];
#pragma omp parallel
      {
#pragma omp for schedule(static)
        for (int t = 0; t < count; t++) {
          float* values = &y[size_t(t) * 7 * 512];
          for (int r = 0; r < 7; r++)
            for (int pair = 0; pair < kPairs; pair++) {
              const float* g = result(groups, run.shape, pair, at + r, t);
              for (int e = 0; e < 4; e++) std::memcpy(values + (r * kPairs + pair) * kRows + e * 8, g + unit(t, e), 32);
            }
          remember(l, values, position_ + t, angles[t]);
        }
#pragma omp for schedule(static)
        for (int pair = 0; pair < kPairs; pair++)
          for (int core = 0; core < 2; core++)
            for (int g = 0; g < 4; g++)
              std::memcpy(&h[(size_t(pair * 2 + core) * 4 + g) * kGroupFloats], result(groups, run.shape, pair, at + 7 + g, core * kCoreTokens), kGroupBytes);
#pragma omp for schedule(dynamic)
        for (int job = 0; job < kTokens / kLanes * (kHeads / 2); job++) {
          const int first = job / (kHeads / 2) * kLanes;
          if (first < count)
            attend_batch(l, &y[size_t(first) * 7 * 512], position_ + first, std::min(count - first, kLanes), job % (kHeads / 2) * 2, angles + first, &batch_out_[size_t(first) * kDim]);
        }
#pragma omp for schedule(static)
        for (int t = 0; t < count; t++) spread(&batch_out_[size_t(t) * kDim], t, x.data());
      }
      times[2] += now() - start;
    }
    position_ += count;
    times[0] += now() - begin;
  }
  // The last 6 convolution states before the batch, from the ring of the single token.
  void load_states(const Run& single, const Part& part, PromptRun& run, int piece) {
    for (int pair = 0; pair < kPairs; pair++) {
      const auto* ring = reinterpret_cast<const float*>(single.chunk(pair, part.tail_chunk) + kTailState);
      for (int r = 0; r < 4; r++) {
        const size_t at = run.offset(pair, piece + r * kStateStride);
        auto* tail = reinterpret_cast<ConvolutionTail*>(run.data + at);
        for (int k = 0; k < kConv - 1; k++) std::memcpy(tail->state[k], ring + (position_ + 1 + k) % kConv * 128 + r * kRows, kRows * 4);
        run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, sizeof tail->state, at + offsetof(ConvolutionTail, state));
      }
    }
  }
  // Keep the convolution states of the last 6 tokens.
  void remember_states(Run& run, const Part& part, const float* groups, int shape, int group, int count) {
    for (int c = 0; c < kPairs; c++) {
      auto* ring = reinterpret_cast<float*>(run.chunk(c, part.tail_chunk) + kTailState);
      for (int t = std::max(0, count - (kConv - 1)); t < count; t++)
        for (int e = 0; e < 16; e++) std::memcpy(ring + (position_ + t) % kConv * 128 + e * 8, result(groups, shape, c, group + e / 4, t) + unit(t, e % 4), 32);
      set_slot(run, part, c, (position_ + count) % kConv);
      sync(run, c, part.tail_chunk, kTailState + kRingFloats * 4);
    }
  }

  // ---------------------------------------------------------------- attention
  Angles rotation(int position) const {
    Angles a;
    for (int s = 0; s < 2; s++)
      for (int i = 0; i < 64; i++) {
        a.cos[s][i] = static_cast<float>(std::cos(position * inv_freq_[s][i]));
        a.sin[s][i] = static_cast<float>(std::sin(position * inv_freq_[s][i]));
      }
    return a;
  }
  static void rotate(float* v, const float* cos, const float* sin) {
    for (int i = 0; i < 64; i += 16) {
      const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + 64 + i);
      const __m512 c = _mm512_loadu_ps(cos + i), d = _mm512_loadu_ps(sin + i);
      _mm512_storeu_ps(v + i, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, d)));
      _mm512_storeu_ps(v + 64 + i, _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, d)));
    }
  }
  // y holds the queries, keys, values and gates of one token.
  void remember(Layer& l, const float* y, int position, const Angles& angles) const {
    const float *k = y + kDim, *v = k + kKv * kHead;
    for (int h = 0; h < kKv; h++) {
      float* key = &l.keys[(size_t(h) * context_ + position) * kHead];
      rms_norm(k + h * kHead, l.k_norm.data(), kHead, key);
      rotate(key, angles.cos[l.sliding], angles.sin[l.sliding]);
      std::memcpy(&l.values[(size_t(h) * context_ + position) * kHead], v + h * kHead, kHead * 4);
    }
  }
  // The query heads of one kv head: they read its keys and values together.
  void attend(const Layer& l, const float* y, int position, int kv, const Angles& angles, float* out) const {
    constexpr int kQueries = kHeads / kKv;
    const float* gate = y + kDim + 2 * kKv * kHead;
    const int first = l.sliding ? std::max(0, position + 1 - kWindow) : 0, n = position + 1 - first;
    const size_t padded = (size_t(n) + 15) / 16 * 16, base = (size_t(kv) * context_ + first) * kHead;
    const float *keys = &l.keys[base], *values = &l.values[base];
    alignas(64) float q[kQueries][kHead], top[kQueries];
    thread_local std::vector<float> scores;
    scores.resize(padded * kQueries);
    float* score[kQueries];
    for (int j = 0; j < kQueries; j++) {
      rms_norm(y + (kv * kQueries + j) * kHead, l.q_norm.data(), kHead, q[j]);
      rotate(q[j], angles.cos[l.sliding], angles.sin[l.sliding]);
      score[j] = &scores[j * padded];
      top[j] = -INFINITY;
    }
    for (int t = 0; t < n; t++) {
      const float* key = keys + size_t(t) * kHead;
      __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
      for (int i = 0; i < kHead; i += 16) {
        const __m512 k = _mm512_loadu_ps(key + i);
        s0 = _mm512_fmadd_ps(_mm512_load_ps(q[0] + i), k, s0);
        s1 = _mm512_fmadd_ps(_mm512_load_ps(q[1] + i), k, s1);
        s2 = _mm512_fmadd_ps(_mm512_load_ps(q[2] + i), k, s2);
        s3 = _mm512_fmadd_ps(_mm512_load_ps(q[3] + i), k, s3);
      }
      const float s[kQueries] = {_mm512_reduce_add_ps(s0), _mm512_reduce_add_ps(s1), _mm512_reduce_add_ps(s2), _mm512_reduce_add_ps(s3)};
      for (int j = 0; j < kQueries; j++) {
        score[j][t] = s[j] * 0.0883883476f;  // 1 / sqrt(128)
        top[j] = std::max(top[j], score[j][t]);
      }
    }
    float sum[kQueries] = {};
    for (int j = 0; j < kQueries; j++)
      for (int t = 0; t < n; t += 16) {
        const __mmask16 m = n - t >= 16 ? 0xffff : (1u << (n - t)) - 1;
        const __m512 e = _mm512_maskz_mov_ps(m, exp16(_mm512_sub_ps(_mm512_loadu_ps(score[j] + t), _mm512_set1_ps(top[j]))));
        _mm512_storeu_ps(score[j] + t, e);
        sum[j] += _mm512_reduce_add_ps(e);
      }
    alignas(64) float r[kQueries][kHead] = {};
    constexpr int kBlock = 32;  // positions whose values stay in the first cache
    for (int block = 0; block < n; block += kBlock)
      for (int j = 0; j < kQueries; j++) {
        __m512 v[8];
        for (int i = 0; i < 8; i++) v[i] = _mm512_load_ps(r[j] + i * 16);
        for (int t = block; t < std::min(n, block + kBlock); t++) {
          const __m512 w = _mm512_set1_ps(score[j][t]);
          for (int i = 0; i < 8; i++) v[i] = _mm512_fmadd_ps(w, _mm512_loadu_ps(values + size_t(t) * kHead + i * 16), v[i]);
        }
        for (int i = 0; i < 8; i++) _mm512_store_ps(r[j] + i * 16, v[i]);
      }
    for (int j = 0; j < kQueries; j++) {
      const int head = kv * kQueries + j;
      const __m512 scale = _mm512_set1_ps(1.f / (sum[j] * (1.f + std::exp(-gate[head]))));
      for (int i = 0; i < kHead; i += 16) _mm512_storeu_ps(out + head * kHead + i, _mm512_mul_ps(_mm512_load_ps(r[j] + i), scale));
    }
  }

  // The tokens from `position` on that attend to position p, as a mask of vector lanes.
  static __mmask16 visible(const Layer& l, int p, int position, int count) {
    const int from = std::max(0, p - position), to = l.sliding ? std::min(count, p - position + kWindow) : count;
    return static_cast<__mmask16>(((1u << to) - 1) & ~((1u << from) - 1));
  }
  // attend() for up to 16 tokens and the query heads `head` and `head` + 1. Lane t of a vector belongs to token t.
  void attend_batch(const Layer& l, const float* y, int position, int count, int head, const Angles* angles, float* out) const {
    constexpr int kPair = 2, kKeys = 6, kBlock = 48;  // a block of keys or values fits the L1 cache
    const int first = l.sliding ? std::max(0, position + 1 - kWindow) : 0, n = position + count - first;
    const size_t base = (size_t(head / (kHeads / kKv)) * context_ + first) * kHead;
    const float *keys = &l.keys[base], *values = &l.values[base];
    alignas(64) float q[kPair][kHead][16] = {}, one[kHead];
    for (int h = 0; h < kPair; h++)
      for (int t = 0; t < count; t++) {
        rms_norm(y + size_t(t) * 7 * 512 + (head + h) * kHead, l.q_norm.data(), kHead, one);
        rotate(one, angles[t].cos[l.sliding], angles[t].sin[l.sliding]);
        for (int i = 0; i < kHead; i++) q[h][i][t] = one[i];
      }
    thread_local std::vector<__m512> score;  // [position][query head]
    score.resize(size_t(n + kKeys) * kPair);
    for (int block = 0; block < n; block += kBlock)
      for (int p = block; p < std::min(n, block + kBlock); p += kKeys) {
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0, b4 = a0, b5 = a0;
        const float* key = keys + size_t(p) * kHead;
        for (int i = 0; i < kHead; i++, key++) {
          const __m512 a = _mm512_load_ps(q[0][i]), b = _mm512_load_ps(q[1][i]);
          __m512 v = _mm512_set1_ps(key[0]);
          a0 = _mm512_fmadd_ps(a, v, a0), b0 = _mm512_fmadd_ps(b, v, b0), v = _mm512_set1_ps(key[kHead]);
          a1 = _mm512_fmadd_ps(a, v, a1), b1 = _mm512_fmadd_ps(b, v, b1), v = _mm512_set1_ps(key[2 * kHead]);
          a2 = _mm512_fmadd_ps(a, v, a2), b2 = _mm512_fmadd_ps(b, v, b2), v = _mm512_set1_ps(key[3 * kHead]);
          a3 = _mm512_fmadd_ps(a, v, a3), b3 = _mm512_fmadd_ps(b, v, b3), v = _mm512_set1_ps(key[4 * kHead]);
          a4 = _mm512_fmadd_ps(a, v, a4), b4 = _mm512_fmadd_ps(b, v, b4), v = _mm512_set1_ps(key[5 * kHead]);
          a5 = _mm512_fmadd_ps(a, v, a5), b5 = _mm512_fmadd_ps(b, v, b5);
        }
        __m512* s = &score[size_t(p) * kPair];
        s[0] = a0, s[2] = a1, s[4] = a2, s[6] = a3, s[8] = a4, s[10] = a5;
        s[1] = b0, s[3] = b1, s[5] = b2, s[7] = b3, s[9] = b4, s[11] = b5;
      }
    alignas(64) float sum[kPair][16];
    for (int h = 0; h < kPair; h++) {
      const __m512 scale = _mm512_set1_ps(0.0883883476f);  // 1 / sqrt(128)
      __m512 top = _mm512_set1_ps(-INFINITY), total = _mm512_setzero_ps();
      for (int p = 0; p < n; p++) top = _mm512_mask_max_ps(top, visible(l, first + p, position, count), top, _mm512_mul_ps(score[size_t(p) * kPair + h], scale));
      for (int p = 0; p < n; p++) {
        __m512& s = score[size_t(p) * kPair + h];
        s = _mm512_maskz_mov_ps(visible(l, first + p, position, count), exp16(_mm512_fmsub_ps(s, scale, top)));
        total = _mm512_add_ps(total, s);
      }
      _mm512_store_ps(sum[h], total);
    }
    const float* weight = reinterpret_cast<const float*>(score.data());
    alignas(64) float r[kPair * 16][kHead] = {};
    for (int block = 0; block < n; block += kBlock)
      for (int j = 0; j < kPair * 16; j++) {
        if (j % 16 >= count) continue;
        float* to = r[j];
        __m512 r0 = _mm512_load_ps(to), r1 = _mm512_load_ps(to + 16), r2 = _mm512_load_ps(to + 32), r3 = _mm512_load_ps(to + 48);
        __m512 r4 = _mm512_load_ps(to + 64), r5 = _mm512_load_ps(to + 80), r6 = _mm512_load_ps(to + 96), r7 = _mm512_load_ps(to + 112);
        for (int p = block; p < std::min(n, block + kBlock); p++) {
          const __m512 w = _mm512_set1_ps(weight[size_t(p) * kPair * 16 + j]);
          const float* v = values + size_t(p) * kHead;
          r0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v), r0), r1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 16), r1);
          r2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 32), r2), r3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 48), r3);
          r4 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 64), r4), r5 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 80), r5);
          r6 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 96), r6), r7 = _mm512_fmadd_ps(w, _mm512_loadu_ps(v + 112), r7);
        }
        _mm512_store_ps(to, r0), _mm512_store_ps(to + 16, r1), _mm512_store_ps(to + 32, r2), _mm512_store_ps(to + 48, r3);
        _mm512_store_ps(to + 64, r4), _mm512_store_ps(to + 80, r5), _mm512_store_ps(to + 96, r6), _mm512_store_ps(to + 112, r7);
      }
    for (int h = 0; h < kPair; h++)
      for (int t = 0; t < count; t++) {
        const float* gate = y + size_t(t) * 7 * 512 + kDim + 2 * kKv * kHead;
        const float scale = 1.f / (sum[h][t] * (1.f + std::exp(-gate[head + h])));
        for (int i = 0; i < kHead; i++) out[size_t(t) * kDim + (head + h) * kHead + i] = r[h * 16 + t][i] * scale;
      }
  }

  // Run token 1 at position 0 and compare the first run and the output head with float32 on the CPU.
  void self_test() {
    const auto product = [](const Rows& rows, const std::vector<float>& x) {
      std::vector<float> y(rows.size());
#pragma omp parallel for schedule(static)
      for (int r = 0; r < static_cast<int>(rows.size()); r++) {
        double sum = 0;
        const uint8_t* p = rows[r];
        for (size_t b = 0; b < x.size(); b += 32, p += 18) {
          double s = 0;
          for (int i = 0; i < 16; i++) s += ((p[2 + i] & 15) - 8) * double(x[b + i]) + ((p[2 + i] >> 4) - 8) * double(x[b + 16 + i]);
          sum += s * half(p);
        }
        y[r] = static_cast<float>(sum);
      }
      return y;
    };
    const auto normal = [](const std::vector<float>& x, const std::vector<float>& weight) {
      std::vector<float> y(kDim);
      rms_norm(x.data(), weight.data(), kDim, y.data());
      return y;
    };
    const auto compare = [&](int test, const float* a, const float* b, size_t n) {
      double d = 0, s = 0;
      for (size_t i = 0; i < n; i++) {
        d += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
        s += double(b[i]) * b[i];
      }
      const double e = std::sqrt(d / s);
      test_error[test] = std::isfinite(e) ? std::max(test_error[test], e) : INFINITY;
    };
    reset();
    std::vector<float> h(kDim), got(kDim), y;
    row6(table_ + kRow6, h.data());
    auto x = normal(h, layers_[0].norm);
    // The same token in the whole batch. The results of the first one are compared below. The states depend on no other token:
    // they are also compared for the first token of the second cores.
    for (int t = 0; t < kTokens; t++) {
      spread(h.data(), t, batch_h_.data());
      spread(x.data(), t, batch_x_.data());
    }
    const float* groups = execute_prompt(prompt_runs_[0], batch_h_.data(), batch_x_.data());
    int group = 0;
    const auto compare_prompt = [&](const std::vector<float>& want, int token) {
      const int count = static_cast<int>((want.size() + 511) / 512);
      std::vector<float> have(size_t(count) * 512);
      for (int c = 0; c < kPairs; c++)
        for (int r = 0; r < count; r++)
          for (int e = 0; e < 4; e++) std::memcpy(&have[(r * kPairs + c) * kRows + e * 8], result(groups, kPromptFirst, c, group + r, token) + unit(token, e), 32);
      compare(kTestPrompt, have.data(), want.data(), want.size());
      return count;
    };
    send(runs_[0], h.data(), x.data(), static_cast<int>(runs_[0].parts.size()));
    const Block* blocks = npu_.execute<Block>(kFirst, runs_[0].run);
    for (const Part& p : runs_[0].parts) {
      const Layer& l = layers_[p.layer];
      const Block* tail = blocks + p.blocks_at * kCores;
      if (p.stage.op == kShortConv) {
        y = product(l.in, x);
        for (int i = 0; i < kDim; i++) {
          got[i] = y[i] * y[2 * kDim + i];
          x[i] = y[kDim + i] * got[i] * l.conv[6 * kDim + i];
        }
        y = got;
        copy_rows(tail, 4, got.data());
        compare(kTestConvIn, got.data(), y.data(), kDim);
        if (group == 0) compare_prompt(y, kCoreTokens);
        group += compare_prompt(y, 0);
      } else if (p.stage.op == kResidual) {
        if (p.stage.gate) {
          const auto a = product(l.gate, x), b = product(l.up, x);
          x.resize(kFfn);
          for (int i = 0; i < kFfn; i++) x[i] = a[i] / (1.f + std::exp(-a[i])) * b[i];
        }
        const auto added = normal(product(p.stage.gate ? l.down : l.out, x), p.stage.gate ? l.post_ffn_norm : l.post_norm);
        for (int i = 0; i < kDim; i++) h[i] += added[i];
        copy_rows(tail, 4, got.data());
        compare(p.stage.gate ? kTestFfn : kTestConvOut, got.data(), h.data(), kDim);
        x = normal(h, p.stage.gate ? layers_[p.layer + 1].norm : l.ffn_norm);
      } else {
        got.resize(7 * 512);
        copy_rows(blocks + p.first_round * kCores, 7, got.data());
        y = product(l.in, x);
        compare(kTestAttnIn, got.data(), y.data(), y.size());
        group += compare_prompt(y, 0);
        compare_prompt(h, 0);
      }
    }
    // The head uses the residual that the NPU returned.
    Run& last = runs_[kRuns - 1];
    std::vector<float> logits(kVocab);
    send(last, h.data(), normal(h, norm_).data(), static_cast<int>(last.parts.size()));
    blocks = npu_.execute<Block>(kLast, last.run);
    copy_rows(blocks + last.parts[4].blocks_at * kCores, 4, h.data());
    copy_rows(blocks + last.parts[5].first_round * kCores, last.parts[5].stage.rounds, logits.data());
    x = normal(h, norm_);
    Rows some;
    std::vector<float> have;
    for (int r = 0; r < kVocab; r += 61) {
      some.push_back(head_[r]);
      have.push_back(logits[r]);
    }
    compare(kTestHead, have.data(), product(some, x).data(), have.size());
    // Rounding x to bfloat16 gives about 0.003.
    for (double e : test_error) require(e < 1e-2, "NPU result differs from the reference: " + std::to_string(e));
  }

  int context_, position_ = 0;
  Gguf file_;
  xrt::device device_;
  Npu npu_, prompt_npu_;
  const uint8_t* table_ = nullptr;
  Rows head_;  // used while packing
  std::vector<float> norm_;
  Layer layers_[kLayers];
  Run runs_[kRuns];
  PromptRun prompt_runs_[kRuns];
  double inv_freq_[2][64];
  std::vector<float> batch_h_ = std::vector<float>(kDim * kTokens), batch_x_ = batch_h_, batch_out_ = batch_h_, batch_y_ = std::vector<float>(7 * 512 * kTokens);
};

thread_local std::string error;
template <class F> auto guard(F f, decltype(f()) failed) -> decltype(f()) {
  try { return f(); } catch (const std::exception& e) { error = e.what(); return failed; }
}
}  // namespace

#define API extern "C" __declspec(dllexport)
API const char* lfm3_error() { return error.c_str(); }
API void* lfm3_open(const char* model, const char* kernels, int context, int threads) {
  return guard([&]() -> void* { return new Model(model, kernels, context, threads); }, nullptr);
}
API void lfm3_close(void* m) { delete static_cast<Model*>(m); }
API void lfm3_reset(void* m) { static_cast<Model*>(m)->reset(); }
API int lfm3_saved_floats() { return Model::kSavedFloats; }
API void lfm3_save(void* m, float* states) { static_cast<Model*>(m)->save(states); }
API int lfm3_restore(void* m, int position, const float* states) {
  return guard([&] { static_cast<Model*>(m)->restore(position, states); return 0; }, -1);
}
API int lfm3_step(void* m, int token, float* logits) {
  return guard([&] { static_cast<Model*>(m)->step(token, logits); return 0; }, -1);
}
API int lfm3_prompt(void* m, const int* tokens, int count) {
  return guard([&] { static_cast<Model*>(m)->prompt(tokens, count); return 0; }, -1);
}
// total, NPU wait, attention. Clears the counters.
API void lfm3_times(void* m, double* out) {
  auto& t = static_cast<Model*>(m)->times;
  std::copy_n(t, 3, out);
  std::fill_n(t, 3, 0.0);
}
API void lfm3_test(void* m, double* errors) { std::copy_n(static_cast<Model*>(m)->test_error, int(kTests), errors); }
