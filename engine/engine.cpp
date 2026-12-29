// LFM3-1.7B decoder. A token takes 12 NPU runs; every run goes from one attention to the next.
// The cores compute all matrix products, norms, SiLU, short convolutions and the output head (npu/lfm3.cc).
// The host computes attention between two runs. A short prompt takes the same runs for 32 tokens at once (npu/prompt.cc), and so do guesses
// that follow() checks. For longer prompts, the NPU also computes the attention (prefill.h).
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
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include "../npu/layout.h"

namespace {
constexpr int kDim = 2048, kFfn = 7680, kLayers = 24, kHeads = 16, kKv = 4, kHead = 128, kVocab = 128000;
constexpr int kConv = 7, kWindow = 256;
constexpr int kRows = 32, kRuns = 12, kPairs = kCores, kLanes = 16;  // kLanes: floats in a vector
constexpr float kEps = 1e-5f;
constexpr size_t kRow6 = kDim / 256 * 210;  // bytes of 2,048 values as Q6_K
constexpr int kControl = 124893, kControls = 14;  // <|pad|> to <|tool_call_end|>: the logits of these tokens are always exact
constexpr int kBest = 512;                   // logits computed again, see refine()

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
  uint32_t type = 0;            // 0 F32, 2 Q4_0, 8 Q8_0, 14 Q6_K
  const uint8_t* data = nullptr;
};

class Gguf {
 public:
  explicit Gguf(const std::string& path, const std::string& architecture = "lfm3") {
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
      if (key == "general.architecture") require(type == 8 && text() == architecture, "not a model for " + architecture);
      else skip(type);
    }
    std::vector<std::pair<Tensor*, uint64_t>> offsets;
    for (uint64_t i = 0; i < tensors; i++) {
      Tensor& t = tensors_[text()];
      t.shape.resize(get<uint32_t>());
      for (auto& d : t.shape) d = get<uint64_t>();
      while (t.shape.size() > 1 && t.shape.back() == 1) t.shape.pop_back();  // some files list four dimensions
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
    uint64_t bytes = type == 0 ? 4 : type == 2 ? 18 : type == 8 ? 34 : 210;  // of a value, of 32 values or of 256 values
    for (auto d : shape) bytes *= d;
    require(bytes / (type == 0 ? 1 : type == 2 || type == 8 ? 32 : 256) <= uint64_t(base_ + end_ - t.data), "truncated GGUF: " + name);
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
// 64 values as (level - 1.5) * scale with levels from 0 to 3. The root mean square is about the best scale for normally distributed values.
float coarse(const float* v, uint8_t* level) {
  __m512 sum = _mm512_setzero_ps();
  for (int i = 0; i < 64; i += 16) sum = _mm512_fmadd_ps(_mm512_loadu_ps(v + i), _mm512_loadu_ps(v + i), sum);
  const float scale = std::sqrt(_mm512_reduce_add_ps(sum) / 64);
  const __m512 k = _mm512_set1_ps(scale > 0 ? 1.f / scale : 0.f), low = _mm512_setzero_ps(), high = _mm512_set1_ps(3.f), two = _mm512_set1_ps(2.f);
  for (int i = 0; i < 64; i += 16) {
    const __m512 q = _mm512_roundscale_ps(_mm512_fmadd_ps(_mm512_loadu_ps(v + i), k, two), _MM_FROUND_TO_NEG_INF);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(level + i), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(q, low), high))));
  }
  return scale;
}
// 64 rows x 512 columns with 2 bits: 8 blocks of 64 bfloat16 scales and 64 columns. A byte holds the rows r, r + 32, r + 1 and r + 33.
void pack2(const float* rows, uint8_t* out) {
  alignas(64) uint8_t chunk[kChunkBytes], level[64][64];
  for (int b = 0; b < 8; b++) {
    uint8_t *scales = chunk + b * 1152, *q = scales + 128;
    for (int r = 0; r < 64; r++) {
      const uint16_t scale = brain(coarse(rows + r * kDim + b * 64, level[r]) / 4);
      std::memcpy(scales + r * 2, &scale, 2);
    }
    for (int r = 0; r < 32; r += 2)
      for (int i = 0; i < 64; i++) q[i * 16 + r / 2] = level[r][i] | level[r + 32][i] << 2 | level[r + 1][i] << 4 | level[r + 33][i] << 6;
  }
  std::memcpy(out, chunk, kChunkBytes);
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
enum { kFirst, kMiddle, kLast, kLastNoHead, kPromptFirst, kPromptMiddle, kPromptLast, kFollowLast, kFollowHead,
       kTapMiddle, kTapPromptLast, kTapFollowLast, kDraftFirst, kDraftMiddle, kDraftLast, kDraftContext, kDraftJoin, kShapes };
struct Shape {
  const char* name;
  int stride, chunks, results;  // the same table is in build.py. Prompts: pieces per pair of cores, groups per core
};
constexpr Shape shapes[kShapes] = {{"first", 526, 526, 65}, {"middle", 477, 477, 61}, {"last", 949, 949, 304}, {"last_no_head", 949, 449, 54},
                                   {"prompt_first", 1052, 1052, 19}, {"prompt_middle", 952, 952, 15}, {"prompt_last", 502, 502, 8},
                                   {"follow_last", 896, 896, 8}, {"follow_head", 680, 680, 88},
                                   {"tap_middle", 985, 985, 19}, {"tap_last", 535, 535, 12}, {"tap_follow_last", 929, 929, 12},
                                   {"draft_first", 73, 73, 11}, {"draft_middle", 404, 404, 11}, {"draft_last", 339, 339, 4}, {"draft_context", 120, 120, 18},
                                   {"draft_join", 97, 97, 15}};
constexpr size_t result_bytes(int shape) { return size_t(shapes[shape].results) * (shape < kPromptFirst ? kSets * kRoundBytes : 2 * kPairs * kGroupBytes); }
// The streams of the cores start at multiples of 512 KB, as in graph.py. The NPU reads them about 3% faster than streams that follow each other.
constexpr size_t kStreamAlign = 512 << 10;
// The output layer for 32 tokens: 3 runs of 12 attention steps, each with 7 * 512 rows
constexpr int kHeadRuns = 3, kHeadSteps = 12, kHeadGroups = 7 * kHeadSteps;
constexpr size_t stream_bytes(int shape) { return (size_t(shapes[shape].stride) * kChunkBytes + kStreamAlign - 1) / kStreamAlign * kStreamAlign; }

// One xclbin with its shapes. Buffers can be shared between two of them.
class Npu {
 public:
  Npu(xrt::device& device, const std::string& dir, const char* name, int first, int last, int places = 1) : device_(device) {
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
    for (int i = 0; i < places; i++) results_[i] = xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(4));
  }
  xrt::bo buffer(size_t bytes) { return xrt::bo(device_, bytes, xrt::bo::flags::host_only, kernel_.group_id(3)); }
  xrt::run prepare(int shape, const xrt::bo& weights, int place = 0) {
    xrt::run run(kernel_);
    run.set_arg(0, 3u);
    run.set_arg(1, code_[shape]);
    run.set_arg(2, words_[shape]);
    run.set_arg(3, weights);
    run.set_arg(4, results_[place]);
    return run;
  }
  // The host can work between start() and wait(). `place`: one of the buffers for results. They stay valid until the next run with the
  // same place. The driver reports the end of a run about 60 us after the last result has arrived, so the host fills the end of every
  // result stream with marks, sleeps for the first part of a run and then waits until no mark is left.
  // The report is collected during the next run or by finish(). In 21,000 runs no line arrived after the last one of its stream.
  // The marks must not be streaming stores: some stayed in the cache and later replaced results.
  // Single tokens: `sets` tells how many of the two result streams are of interest.
  template <class T> const T* execute(int shape, xrt::run& run, int sets = kSets) {
    start(shape, run, sets);
    return wait<T>(shape, sets);
  }
  void start(int shape, xrt::run& run, int sets = kSets, int place = 0) {
    char* const data = results_[place].map<char*>();
    const bool prompt = shape >= kPromptFirst;
    const size_t stream = result_bytes(shape) / (prompt ? kPairs : kSets), bytes = prompt ? result_bytes(shape) : stream * sets;
    const size_t watched = prompt ? 2 * kGroupBytes : kRoundBytes;
    const __m512i marks = _mm512_set1_epi32(kMark);
    require(!failed_, "an NPU run failed before: open the engine again");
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
    started_ = now();
    try {
      collect(before_, before_shape_);
    } catch (...) {
      running_.wait(std::chrono::milliseconds(2000));  // the caller may change the weights after an error
      throw;
    }
  }
  template <class T> const T* wait(int shape, int sets = kSets, int place = 0) {
    char* const data = results_[place].map<char*>();
    const bool prompt = shape >= kPromptFirst;
    const size_t stream = result_bytes(shape) / (prompt ? kPairs : kSets), bytes = prompt ? result_bytes(shape) : stream * sets;
    const size_t watched = prompt ? 2 * kGroupBytes : kRoundBytes;
    const __m512i marks = _mm512_set1_epi32(kMark);
    const double left = usual_[shape] - (now() - started_), limit = now() + 50;
    if (left > kAwake) {
      LARGE_INTEGER due;  // in units of 100 ns from now
      due.QuadPart = -static_cast<LONGLONG>((left - kAwake) * 1e4);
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
    const double took = now() - started_;
    if (usual_[shape] == 0 || left > 0.05)  // otherwise the host was late, and the time says nothing about the run
      usual_[shape] = usual_[shape] == 0 ? took : std::min(took, usual_[shape] + 0.01);
    results_[place].sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    return results_[place].map<const T*>();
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
    failed_ = true;  // also if wait() throws. The run may still use the buffers then
    const auto state = run.wait(std::chrono::milliseconds(2000));
    require(state == ERT_CMD_STATE_COMPLETED, std::string("NPU run failed: ") + shapes[shape].name + " state " + std::to_string(state));
    failed_ = false;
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
  bool failed_ = false;
  xrt::device& device_;
  xrt::hw_context context_;
  xrt::kernel kernel_;
  xrt::bo code_[kShapes], results_[3];
  double started_ = 0;  // ms
  uint32_t words_[kShapes] = {};
};

// ---------------------------------------------------------------- model
#include "check.h"

struct Layer {
  bool attention = false, sliding = false;
  std::vector<float> norm, post_norm, ffn_norm, post_ffn_norm, q_norm, k_norm, conv;
  std::vector<float> keys, values;  // [kv head][position][128]
  Rows in, out, gate, up, down;     // used while packing
  RowSums in_sums, out_sums, down_sums;
  std::vector<uint8_t> samples;     // [Prefill::kSamples][gate, up]: some Q4_0 rows, see Prefill::check()
  std::vector<double> sample_size;  // the size of a row, so that size * |x| is the usual size of row * x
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
Steps first_steps() {  // a bfp16 value is its mantissa * 2^(exponent - 133)
  Steps s{};
  for (int i = 0; i < 8; i++) s.one[i * 9] = 64, s.one_exponent[i] = 127, s.exponent[i] = int8_t(133);
  return s;
}
struct PromptRun {  // the same stages for a batch of tokens
  int shape = kPromptMiddle;
  Steps steps = first_steps();
  std::vector<int> states;  // for each convolution, the first of its 4 tail pieces; they are kStateStride apart
  xrt::bo weights;
  uint8_t* data = nullptr;
  xrt::run run, other;  // the same with the second place for the results
  size_t offset(int pair, int index) const { return (size_t(pair) * shapes[shape].stride + index) * kPieceBytes; }
};
constexpr int kStateStride = 3 * 8 + 1;
struct Tree {  // guesses that branch: row 0 is the known token, every other row follows its parent, a row before it
  int depth[kCoreTokens] = {};
  __mmask16 below[kCoreTokens] = {};                         // the rows that see this one: itself and those that follow from it
  uint8_t before[2][kConv - 1][kCoreTokens];                 // see ConvolutionTail
  Tree() {
    for (int i = 0; i < 2 * (kConv - 1) * kCoreTokens; i++) before[0][0][i] = static_cast<uint8_t>(i / kCoreTokens % (kConv - 1) + i % kCoreTokens);
  }
  Tree(const int* parents, int count) : Tree() {
    for (int t = 0; t < count; t++) {
      depth[t] = t ? depth[parents[t]] + 1 : 0;
      for (int k = kConv - 2, r = t, outside = kConv - 1; k >= 0; k--) {
        r = r > 0 ? parents[r] : -1;
        before[0][k][t] = static_cast<uint8_t>(r >= 0 ? kConv - 1 + r : --outside);
      }
      for (int r = t;; r = parents[r]) {
        below[r] |= static_cast<__mmask16>(1u << t);
        if (r == 0) break;
      }
    }
  }
};
enum { kTestConvIn, kTestConvOut, kTestFfn, kTestAttnIn, kTestHead, kTestPrompt, kTestPrefill, kTests };
struct Angles {
  float cos[2][64], sin[2][64];
};
void rotate(float* v, const float* cos, const float* sin) {
  for (int i = 0; i < 64; i += 16) {
    const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + 64 + i);
    const __m512 c = _mm512_loadu_ps(cos + i), d = _mm512_loadu_ps(sin + i);
    _mm512_storeu_ps(v + i, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, d)));
    _mm512_storeu_ps(v + 64 + i, _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, d)));
  }
}
#include "prefill.h"

class Model {
 public:
  Model(const std::string& path, const std::string& kernels, int context, int threads, const std::string& draft = "") : context_(context), span_((context + 7) / 8 * 8), file_(path), device_(0),
        npu_(device_, kernels, "lfm3.xclbin", kFirst, kLastNoHead), prompt_npu_(device_, kernels, "prompt.xclbin", kPromptFirst, kDraftJoin, kHeadRuns) {
    omp_set_num_threads(threads);
    // Without this, Windows moves the threads of a process in the background to the slower cores.
    PROCESS_POWER_THROTTLING_STATE power{PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0};
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &power, sizeof power);
    table_ = file_.at("token_embd.weight", 14, {kDim, kVocab}).data;
    norm_ = file_.floats("output_norm.weight", {kDim});
    for (int l = 0; l < kLayers; l++) load(l);
    if (!draft.empty()) load_draft(draft);
    for (int i = 0; i < kRuns; i++) build(i), build_prompt(i, prompt_runs_[i], false);
    build_prompt(kRuns - 1, follow_last_, true);
    build_head();
    if (draft_file_) {
      for (int i = 0; i <= kDraftLayers; i++) build_draft(i, draft_runs_[i]);
      build_context();
      for (int i = 0; i < 3; i++) build_join(i);
      for (auto& d : draft_) d.mix = d.in = d.out = d.ffn_mix = d.gate = d.up = d.down = Rows();
      for (auto& rows : taps_) rows = Rows();
    }
    prefill_ = std::make_unique<Prefill>(device_, kernels, layers_, span_, checks);
    // Pairs 32..63 are not rotated in full attention layers (partial rotary factor 0.5).
    for (int i = 0; i < 64; i++) {
      inv_freq_[0][i] = i < 32 ? std::pow(1e6, -i / 64.0) : 0.0;
      inv_freq_[1][i] = std::pow(1e4, -i / 64.0);
    }
    self_test();
    npu_.finish();
    prompt_npu_.finish();
    for (auto& l : layers_) l.in = l.out = l.gate = l.up = l.down = Rows();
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
    known_ = std::min(known_, position), featured_ = std::min(featured_, position), late_to_ = std::min(late_to_, position);
    second_ = nullptr;
    prefill_->forget(position);
    rings([&](Run& run, const Part& part, int c) {
      std::memcpy(run.chunk(c, part.tail_chunk) + kTailState, in, kRingFloats * 4);
      in += kRingFloats;
      flush(run.chunk(c, part.tail_chunk) + kTailState, kRingFloats * 4);
    });
  }

  // The output layer on the NPU has 2-bit weights. That is enough to find the best tokens: their logits are computed again with the
  // 6-bit weights of the file. If the 50 best ones are not far enough above the others for the error of the 2-bit weights, more follow.
  void refine(const float* h, float* logits) {
    constexpr int kGroups = kVocab / kLanes, kTop = 50, kAhead = 4;
    alignas(64) float x[kDim];
    float best[kGroups], values[kGroups];
    rms_norm(h, norm_.data(), kDim, x);
    for (int t = kControl; t < kControl + kControls; t++) logits[t] = dot6(table_ + size_t(t) * kRow6, x);
    for (int g = 0; g < kGroups; g++) best[g] = _mm512_reduce_max_ps(_mm512_loadu_ps(logits + g * kLanes));
    std::copy_n(best, kGroups, values);
    std::nth_element(values, values + kBest - 1, values + kGroups, std::greater<float>());
    chosen_.resize(kVocab);
    exact_.resize(kVocab);
    float low = values[kBest - 1], high = INFINITY;
    for (int pass = 0; pass < 2; pass++) {
      int count = 0;
      for (int g = 0; g < kGroups; g++) {
        if (best[g] < low) continue;
        const __m512 v = _mm512_loadu_ps(logits + g * kLanes);
        const __mmask16 above = _mm512_cmp_ps_mask(v, _mm512_set1_ps(low), _CMP_GE_OQ), below = _mm512_cmp_ps_mask(v, _mm512_set1_ps(high), _CMP_LT_OQ);
        for (unsigned m = above & below; m; m &= m - 1) chosen_[count++] = g * kLanes + static_cast<int>(_tzcnt_u32(m));
      }
#pragma omp parallel for schedule(static)
      for (int i = 0; i < count; i++) {
        if (i + kAhead < count)  // the rows are far apart in the memory
          for (size_t b = 0; b < kRow6; b += 64) _mm_prefetch(reinterpret_cast<const char*>(table_ + size_t(chosen_[i + kAhead]) * kRow6 + b), _MM_HINT_T0);
        exact_[i] = dot6(table_ + size_t(chosen_[i]) * kRow6, x);
      }
      double error = 0;
      for (int i = 0; i < count; i++) {
        float& v = logits[chosen_[i]];
        error += double(exact_[i] - v) * (exact_[i] - v);
        v = exact_[i];
      }
      if (pass > 0) break;
      std::nth_element(exact_.begin(), exact_.begin() + kTop - 1, exact_.begin() + count, std::greater<float>());
      high = low;
      low = exact_[kTop - 1] - 4 * static_cast<float>(std::sqrt(error / count));
      if (low >= high) break;
    }
  }

  // Check the products behind a norm: y = W x, x = normal(h).
  void check(int kind, const RowSums& sums, const float* h, const float* norm, const float* y) {
    alignas(64) float x[kDim];
    rms_norm(h, norm, kDim, x);
    checks.note(kind, sums.error(RowSums::kAll, x, [&](size_t i) { return _mm256_loadu_ps(y + i * 8); }));
  }
  void check_logits(const float* h, const float* logits) { check(Checks::kHead, head_sums_, h, norm_.data(), logits); }

  // Append one token or two. `logits`: 128,000 values for the first one, or null.
  void step(const int* tokens, int count, float* logits) {
    require(count >= 1 && count <= kSets, "one or two tokens");
    require(position_ + count <= context_, "context is full");
    for (int s = 0; s < count; s++) require(tokens[s] >= 0 && tokens[s] < kVocab, "token out of range");
    const double begin = now();
    second_ = nullptr;
    const Block* second = nullptr;
    constexpr int kInputs = 7 * 512;  // queries, keys, values and gates
    alignas(64) float h[kSets][kDim], x[kSets * kDim], y[kSets * kInputs];
    Angles angles[kSets];
    for (int s = 0; s < count; s++) {
      row6(table_ + size_t(tokens[s]) * kRow6, h[s]);
      rms_norm(h[s], layers_[0].norm.data(), kDim, x + s * kDim);
      angles[s] = rotation(position_ + s);
    }
    for (auto& run : runs_) {
      const bool no_head = run.shape == kLast && !logits;
      const int shape = no_head ? kLastNoHead : run.shape;
      for (int s = 0; s < count; s++) send(run, s, h[s], x + s * kDim, static_cast<int>(run.parts.size()) - no_head);
      const double start = now();
      const Block* results = npu_.execute<Block>(shape, no_head ? run.short_run : run.run, count);
      times[1] += now() - start;
      const Part& last = run.parts.back();
      for (int s = 0; s < count; s++) {
        const Block* blocks = results + size_t(s) * shapes[shape].results * kCores;
        receive(run, position_ + s, blocks, h[s]);
        if (run.shape != kLast) {
          copy_rows(blocks + last.first_round * kCores, 7, y + s * kInputs);
          check(Checks::kSingle, layers_[last.layer].in_sums, h[s], layers_[last.layer].norm.data(), y + s * kInputs);
        } else if (logits && s == 0) {
          copy_rows(blocks + last.first_round * kCores, kVocab / 512, logits);
          check_logits(h[s], logits);
          refine(h[s], logits);
        } else if (logits) {
          second = blocks + last.first_round * kCores;
          std::copy_n(h[s], kDim, second_h_);
        }
      }
      if (run.shape == kLast) continue;
      const double at = now();
      Layer& l = layers_[last.layer];
      for (int s = 0; s < count; s++) remember(l, y + s * kInputs, position_ + s, angles[s]);
#pragma omp parallel for schedule(static) if (position_ * count >= 256)
      for (int kv = 0; kv < kKv; kv++) attend(l, y, position_, count, kv, angles, x);
      times[2] += now() - at;
    }
    npu_.finish();
    position_ += count;
    second_ = second;
    times[0] += now() - begin;
  }
  // The logits of the second token of the last step. They are still in the results of the NPU.
  void second(float* logits) {
    require(second_, "the last step had no second token");
    copy_rows(second_, kVocab / 512, logits);
    check_logits(second_h_, logits);
    refine(second_h_, logits);
  }
  // Forget the second token of the last step. The next one takes its place in the keys, values and convolution states.
  void back() {
    require(second_, "the last step had no second token");
    second_ = nullptr;
    position_--;
  }

  // Read `count` tokens without computing logits.
  void prompt(const int* tokens, int count) {
    require(count >= 0 && count <= context_ - position_, "context is full");
    for (int i = 0; i < count; i++) require(tokens[i] >= 0 && tokens[i] < kVocab, "token out of range");
    second_ = nullptr;
    if (count > 2 * kTokens) chunks(tokens, count);
    else batches(tokens, count);
    prompt_npu_.finish();
  }

  // How follow() draws the tokens
  struct Sampling {
    const int *seen, *banned;                                // tokens in the text so far; tokens that must not come
    int seen_count, banned_count, top_k;
    float temperature, penalty;
    const double* numbers;                                   // from 0 to 1, one for each token
  };
  // Append tokens[0] and the guesses behind it that are right. out[i]: the token drawn behind token i, as if the ones before it had been
  // drawn one by one. Returns how many guesses were right.
  // logits: append all tokens instead, and return the logits of the last one there.
  // parents: the guesses branch. parents[i] is the row before row i. At most 16 rows. out then has the tokens of the accepted branch.
  int follow(const int* tokens, int count, int* out, const Sampling& how, float* logits = nullptr, const int* parents = nullptr) {
    require(count >= 1 && count <= (parents ? kCoreTokens : kTokens), "too many tokens");
    for (int i = 1; parents && i < count; i++) require(parents[i] >= 0 && parents[i] < i, "a guess has to come behind its parent");
    require(position_ + count <= context_, "context is full");
    require(how.temperature >= 0 && how.penalty >= 1 && how.top_k >= 1 && how.top_k + how.banned_count <= 1024, "unexpected sampling parameters");
    for (const auto& [list, n] : {std::pair{tokens, count}, {how.seen, how.seen_count}, {how.banned, how.banned_count}})
      for (int i = 0; i < n; i++) require(list[i] >= 0 && list[i] < kVocab, "token out of range");
    const double begin = now();
    second_ = nullptr;
    Lane& lane = lanes_[0];
    const Tree branches = parents ? Tree(parents, count) : Tree();
    const Tree* tree = parents ? &branches : nullptr;
    lane.tokens = tokens, lane.count = count, lane.position = position_, lane.tree = tree;
    embed(lane);
    constexpr size_t kState = 4 * 2 * kGroupFloats;          // the new states of a convolution for one pair
    states_.resize(13 * kPairs * kState);
    size_t kept = 0;
    alignas(64) float last[kDim];                            // the last token behind the last layer
    for (int i = 0; i < kRuns; i++) {
      Run& single = runs_[i];
      PromptRun& run = i == kRuns - 1 ? follow_last_ : prompt_runs_[i];
      size_t convolution = 0;
      for (auto& p : single.parts)
        if (p.stage.op == kShortConv) load_states(single, p, run, run.states[convolution++], position_, branches);
      give_inputs(run, lane.h.data(), lane.x.data());
      const double start = now();
      lane.groups = prompt_npu_.execute<float>(run.shape, run.run);
      times[1] += now() - start;
      int at = 0;
      if (draft_file_ && tap(i) >= 0) add_tap(lane, i, run.shape), at = 4;
      for (size_t c = 0; c < convolution; c++, kept++, at += 4)
        for (int pair = 0; pair < kPairs; pair++) std::memcpy(&states_[(kept * kPairs + pair) * kState], result(lane.groups, run.shape, pair, at, 0), kState * 4);
      if (i < kRuns - 1) attention(layers_[single.parts.back().layer], run.shape, at, lane);
      else last_norm(run.shape, at, lane), gather(lane.groups, run.shape, at, count - 1, last);
    }
    for (auto& run : head_runs_) give_inputs(run, lane.h.data(), lane.x.data());
    tops_.resize(size_t(kTokens) * kEights);
    const float* groups[kHeadRuns];
    for (int i = 0; i < kHeadRuns; i++) {                    // while a run computes, the host looks at the results of the one before
      prompt_npu_.start(kFollowHead, head_runs_[i].run, kSets, i);
      if (i > 0 && !logits) highest(groups[i - 1], i - 1, count);
      const double start = now();
      groups[i] = prompt_npu_.wait<float>(kFollowHead, kSets, i);
      times[1] += now() - start;
    }
    if (!logits) highest(groups[kHeadRuns - 1], kHeadRuns - 1, count);
    const int checked = logits ? count - 1 : 0;
    checks.note(Checks::kFollow, guess_sums_.error(RowSums::kAll, &lane.y[size_t(checked) * kDim], [&](size_t i) {
      const int row = static_cast<int>(i) * 8, run = row / (kHeadGroups * 512);
      return _mm256_loadu_ps(eight(groups[run], row - run * kHeadGroups * 512, checked));
    }));
    int right = 0, rows[kTokens] = {};                       // rows: those of the accepted branch
    if (logits) {
      for (int row = 0; row < kVocab; row += 8) {
        const int run = row / (kHeadGroups * 512);
        std::memcpy(logits + row, eight(groups[run], row - run * kHeadGroups * 512, count - 1), 32);
      }
      refine(last, logits);
      right = count - 1;
    } else {
      since_.assign(kVocab, kTokens);
      for (int i = count - 1; i > 0; i--) since_[tokens[i]] = tree ? kBranch : static_cast<uint8_t>(i);
      for (int i = 0; i < how.seen_count; i++) since_[how.seen[i]] = 0;
      since_[tokens[0]] = 0;
      for (int i = 0; i < how.banned_count; i++) since_[how.banned[i]] = kBanned;
#pragma omp parallel for schedule(dynamic)
      for (int t = 0; t < count; t++) out[t] = draw(groups, t, &lane.y[size_t(t) * kDim], how, tokens, tree);
      require(std::all_of(out, out + count, [](int token) { return token >= 0; }), "the NPU returned invalid logits");
      if (tree) {
        for (int next = 1; next < count; next++)
          if (parents[next] == rows[right] && tokens[next] == out[rows[right]]) rows[++right] = next;
        for (int i = 1; i <= right; i++) out[i] = out[rows[i]];
        for (Layer& l : layers_)
          for (int h = 0; l.attention && h < kKv; h++)
            for (int i = 1; i <= right; i++)
              for (auto* list : {&l.keys, &l.values}) {
                float* at = &(*list)[(size_t(h) * span_ + position_) * kHead];
                if (rows[i] != i) std::memcpy(at + i * kHead, at + rows[i] * kHead, kHead * 4);
              }
      } else {
        while (right + 1 < count && out[right] == tokens[right + 1]) right++;
      }
    }
    kept = 0;
    for (auto& run : runs_)
      for (auto& part : run.parts)
        if (part.stage.op == kShortConv) keep_states(run, part, right + 1, position_, [&](int pair, int group, int t) {
          return &states_[(kept * kPairs + pair) * kState] + size_t(group * 2 + t / kCoreTokens) * kGroupFloats;
        }, tree ? rows : nullptr), kept++;
    lane.tree = nullptr;
    if (draft_file_ && featured_ == position_)
      for (int i = 0; i <= right; i++) keep_feature(lane, tree ? rows[i] : i, featured_++);
    position_ += right + 1;
    prompt_npu_.finish();
    times[0] += now() - begin;
    return right;
  }

  double times[3] = {}, test_error[kTests] = {};
  Checks checks;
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
      layer.keys.resize((size_t(kKv) * span_ + 8) * kHead);  // attend_batch() reads up to 5 more keys
      layer.values.resize(size_t(kKv) * span_ * kHead);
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
    layer.in_sums.read(layer.in), layer.out_sums.read(layer.out), layer.down_sums.read(layer.down);
    for (int i = 0; i < Prefill::kSamples; i++)
      for (const Rows* list : {&layer.gate, &layer.up}) {
        const uint8_t* row = (*list)[Prefill::sample(i)];
        layer.samples.insert(layer.samples.end(), row, row + kDim / 32 * 18);
        double square = 0;
        for (int b = 0; b < kDim / 32; b++) {
          float v[32];
          RowSums::unpack4(row + b * 18, v);
          for (float a : v) square += a * a;
        }
        layer.sample_size.push_back(std::sqrt(square / kDim));
      }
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
      head.stage.rounds = kVocab / 1024;
      head.stage.sub = 1;
      head.stage.round_chunks = kDim / 512;
      head.stage.sends = 2;
      run.parts.push_back(head);
    }
    const Shape& shape = shapes[run.shape];
    int chunks = kInitChunks, rounds = 0;
    for (auto& p : run.parts) {
      const Stage& s = p.stage;
      chunks += s.rounds * s.sub * s.round_chunks + s.groups * s.group_chunks;
      p.tail_chunk = chunks;
      chunks += s.tail;
      p.first_round = rounds;
      p.blocks_at = rounds + s.rounds * s.sends + s.before;
      rounds = p.blocks_at + s.blocks;
    }
    require(chunks == shape.chunks && rounds == shape.results, std::string("the stages do not match build.py: ") + shape.name);
    run.weights = npu_.buffer(kCores * stream_bytes(run.shape));
    run.data = run.weights.map<uint8_t*>();
    if (run.shape == kLast) head_sums_.start(kVocab, kDim);
#pragma omp parallel for schedule(static)
    for (int core = 0; core < kCores; core++) fill(run, core);
    if (run.shape == kLast) head_sums_.finish();
    run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    run.run = npu_.prepare(run.shape, run.weights);
    if (run.shape == kLast) run.short_run = npu_.prepare(kLastNoHead, run.weights);
  }
  void fill(Run& run, int core) {
    int at = kInitChunks;
    std::memset(run.chunk(core, 0), 0, kInitChunks * kChunkBytes);
    for (size_t i = 0; i < run.parts.size(); i++) {
      const Part& p = run.parts[i];
      const Stage& s = p.stage;
      for (int r = 0; r < s.rounds && s.sends == 2; r++) {  // the output layer
        std::vector<float> rows(size_t(64) * kDim);
        for (int i = 0; i < 64; i++) {
          const size_t at = size_t((r * 2 + i / kRows) * kCores + core) * kRows + i % kRows;
          row6(table_ + at * kRow6, &rows[size_t(i) * kDim]);
          for (int b = 0; b < kDim; b += 64) {               // what remains of the row with 2 bits
            uint8_t level[64];
            float v[64];
            const float scale = coarse(&rows[size_t(i) * kDim + b], level);
            for (int j = 0; j < 64; j++) v[j] = (level[j] - 1.5f) * scale;
            head_sums_.add(at, b, v, 64);
          }
        }
        for (int c = 0; c < s.round_chunks; c++) pack2(&rows[size_t(c) * 512], run.chunk(core, at++));
      }
      for (int r = 0; r < s.rounds && s.sends == 1; r++)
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

  // whole: the last run with the residual behind the last layer
  void build_prompt(int index, PromptRun& run, bool whole) {
    const Run& from = runs_[index];
    const int tapped = draft_file_ ? tap(index) : -1;
    run.shape = index == 0 ? kPromptFirst : index < kRuns - 1 ? (tapped < 0 ? kPromptMiddle : kTapMiddle) : whole ? (tapped < 0 ? kFollowLast : kTapFollowLast) : tapped < 0 ? kPromptLast : kTapPromptLast;
    run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
    run.data = run.weights.map<uint8_t*>();
    // The last run ends with the states of the last layer: a prompt needs no residual behind them. follow() does, for the output layer.
    const size_t parts = index < kRuns - 1 ? from.parts.size() : whole ? 5 : 3;
    int at = kInitPieces;
    for (size_t i = 0; i < parts; i++) {
      const Part& p = from.parts[i];
      const bool convolution = p.stage.op == kShortConv;
      run.steps.op[run.steps.count++] = convolution ? kStepConvolution : p.stage.op == kNothing ? kStepAttention : p.stage.gate ? kStepFeedForward : kStepOutput;
      if (convolution) run.states.push_back(at + kStateStride - 1);
      int next = at;
#pragma omp parallel for schedule(static)
      for (int pair = 0; pair < kPairs; pair++) {
        int end = fill_prompt(run, p, pair, at);
        if (tapped >= 0 && i == 1) {
          Stream s{run.data + run.offset(pair, 0), pair, end};
          s.square(taps_[tapped], 0, 4);
          std::vector<float> norm(p.next_norm, p.next_norm + kDim);
          s.tail(nullptr, 0, &norm);
          end = s.at;
        }
        if (pair == 0) next = end;
      }
      at = next;
      if (tapped >= 0 && i == 1) run.steps.op[run.steps.count++] = kStepTap;
    }
    require(at == shapes[run.shape].chunks, std::string("the steps do not match build.py: ") + shapes[run.shape].name);
    run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    run.run = prompt_npu_.prepare(run.shape, run.weights);
    run.other = prompt_npu_.prepare(run.shape, run.weights, 1);
  }
  // The output layer with 4 bits, as the products of attention steps. draw() computes the logits of the best tokens again.
  void build_head() {
    constexpr size_t kRow4 = kDim / 32 * 18;
    std::vector<uint8_t> small(kVocab * kRow4);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < kVocab; r++) {
      float row[kDim];
      row6(table_ + size_t(r) * kRow6, row);
      for (int b = 0; b < kDim / 32; b++) {
        const float* v = row + b * 32;
        uint8_t* out = &small[r * kRow4 + b * 18];
        float most = 0;
        for (int i = 0; i < 32; i++)
          if (std::abs(v[i]) > std::abs(most)) most = v[i];
        const float scale = most / -8, inverse = scale ? 1 / scale : 0;
        _mm_storeu_si16(out, _mm_cvtps_ph(_mm_set_ss(scale), 0));
        for (int i = 0; i < 16; i++) {
          const int low = std::min(15, int(v[i] * inverse + 8.5f)), high = std::min(15, int(v[i + 16] * inverse + 8.5f));
          out[2 + i] = uint8_t(low | high << 4);
        }
      }
    }
    Rows rows;
    for (int r = 0; r < kVocab; r++) rows.push_back(&small[r * kRow4]);
    guess_sums_.read(rows);
    for (int i = 0; i < kHeadRuns; i++) {
      PromptRun& run = head_runs_[i];
      run.shape = kFollowHead;
      run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
      run.data = run.weights.map<uint8_t*>();
      run.steps.count = kHeadSteps;
      std::fill_n(run.steps.op, kHeadSteps, int(kStepAttention));
#pragma omp parallel for schedule(static)
      for (int pair = 0; pair < kPairs; pair++) {
        int at = kInitPieces;
        for (int step = 0; step < kHeadSteps; step++)
          for (int part = 0; part < 2; part++)
            for (int c = 0; c < 8; c++)
              for (int g = part * 4; g < (part ? 7 : 4); g++)
                pack_piece(rows, size_t(((i * kHeadSteps + step) * 7 + g) * kPairs + pair) * kRows, c, run.data + run.offset(pair, at++));
      }
      run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      run.run = prompt_npu_.prepare(run.shape, run.weights, i);
    }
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
        std::memcpy(values->before, Tree().before, sizeof values->before);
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

  // Bring a part of the weights to the memory, where the NPU reads it. execute() has the fence.
  static void flush(const void* data, size_t bytes) {
    const char* end = static_cast<const char*>(data) + bytes;
    for (const char* line = reinterpret_cast<const char*>(reinterpret_cast<uintptr_t>(data) & ~uintptr_t(63)); line < end; line += 64) _mm_clflushopt(line);
  }

  // The inputs of one token. `set`: the cores that compute it.
  void send(Run& run, int set, const float* h, const float* x, int stages) {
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
      uint8_t* init = run.chunk(c, 2 * set);
      std::memcpy(init, &first, sizeof first);
      std::memcpy(init + kInitBody, h, kDim * 4);
      std::memcpy(init + kChunkBytes, object, kNarrowBytes);
      flush(init, sizeof first);
      flush(init + kInitBody, kDim * 4);
      flush(init + kChunkBytes, kNarrowBytes);
    }
    if (set > 0) return;
    // The second set always runs. Without a second token it computes something with what it finds.
    for (int c = 0; c < kCores; c++) {
      std::memcpy(run.chunk(c, 2), &first, sizeof first);
      flush(run.chunk(c, 2), sizeof first);
    }
    const int32_t slot = position_ % kConv;
    for (auto& p : run.parts)
      if (p.stage.op == kShortConv)
        for (int c = 0; c < kCores; c++) {
          uint8_t* at = run.chunk(c, p.tail_chunk) + kTailSlot;
          std::memcpy(at, &slot, 4);
          flush(at, 4);
        }
  }
  static void copy_rows(const Block* blocks, int rounds, float* y) {
    for (int i = 0; i < rounds * kCores; i++) std::memcpy(y + i * kRows, blocks[i].wide, kRows * 4);
  }
  // Store the new convolution states of a token and read back its residual.
  void receive(Run& run, int position, const Block* blocks, float* h) {
    const int slot = position % kConv;
    const Part* residual = nullptr;
    for (auto& p : run.parts) {
      if (p.stage.op == kResidual) residual = &p;
      if (p.stage.op != kShortConv) continue;
      for (int c = 0; c < kCores; c++) {
        auto* state = run.chunk(c, p.tail_chunk) + kTailState + slot * 512;
        for (int r = 0; r < 4; r++) std::memcpy(state + r * 128, blocks[(p.blocks_at + r) * kCores + c].wide, 128);
        flush(state, 512);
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

  struct Lane {  // a batch on its way through the layers
    const int* tokens = nullptr;
    int count = 0, position = 0, run = 0;
    bool active = false, done = false;  // done: the NPU has finished `run`
    const float* groups = nullptr;
    const Tree* tree = nullptr;         // of the guesses, if they branch
    Angles angles[kTokens];
    std::vector<float> h = std::vector<float>(kDim * kTokens), x = h, out = h, y = std::vector<float>(7 * 512 * kTokens), sum;  // sum: see add_tap()
  };
  // h and x are ordered like the output of spread().
  void give_inputs(PromptRun& run, const float* h, const float* x) {
    for (int pair = 0; pair < kPairs; pair++) {
      const size_t at = run.offset(pair, 0);
      std::memcpy(run.data + at, &run.steps, sizeof(Steps));
      for (int i = 0; i < kInitPieces; i++)  // h and x of the first core, then h and x of the second one: see run() in npu/prompt.cc
        std::memcpy(run.data + at + size_t(i) * kPieceBytes + kInitGroups, (i < 4 ? h : x) + size_t(pair * 4 + i % 4) * 2 * kGroupFloats, 2 * kGroupBytes);
      run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, size_t(kInitPieces) * kPieceBytes, at);
    }
  }
  // Everything that the next run of the batch needs from the host
  void prepare(Lane& lane) {
    Run& single = runs_[lane.run];
    PromptRun& run = prompt_runs_[lane.run];
    size_t convolution = 0;
    for (auto& p : single.parts)
      if (p.stage.op == kShortConv && convolution < run.states.size()) load_states(single, p, run, run.states[convolution++], lane.position, Tree());
    give_inputs(run, lane.h.data(), lane.x.data());
  }
  void embed(Lane& lane) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < kTokens; t++) {
      alignas(64) float row[kDim], normal[kDim];
      row6(table_ + size_t(lane.tokens[std::min(t, lane.count - 1)]) * kRow6, row);
      rms_norm(row, layers_[0].norm.data(), kDim, normal);
      spread(row, t, lane.h.data());
      spread(normal, t, lane.x.data());
      lane.angles[t] = rotation(lane.position + (lane.tree && t < lane.count ? lane.tree->depth[t] : t));
    }
  }
  // The work of the host behind a run: keep the states, compute the attention. Returns false behind the last layer.
  bool host_part(Lane& lane) {
    Run& single = runs_[lane.run];
    PromptRun& run = prompt_runs_[lane.run];
    int at = 0;
    if (draft_file_ && tap(lane.run) >= 0) add_tap(lane, lane.run, run.shape), at = 4;
    for (auto& p : single.parts)
      if (p.stage.op == kShortConv) {
        remember_states(single, p, lane.groups, run.shape, at, lane.count, lane.position);
        at += 4;
      }
    if (lane.run == kRuns - 1) {
      if (draft_file_ && featured_ == lane.position)
        for (int t = 0; t < lane.count; t++) keep_feature(lane, t, featured_++);
      return false;
    }
    attention(layers_[single.parts.back().layer], run.shape, at, lane);
    return true;
  }
  // Two batches at a time. The second one is one run behind the first one, and their runs alternate: while the NPU computes for one
  // batch, the host computes the attention of the other one and writes the inputs of its next run. Both batches use the same buffers for
  // the inputs. That is safe: the NPU never computes the run whose inputs are being written.
  void batches(const int* tokens, int count) {
    const double begin = now();
    int position = position_;
    const auto next = [&](Lane& lane) {
      lane.active = count > 0;
      if (!lane.active) return;
      lane.tokens = tokens, lane.count = std::min(count, kTokens), lane.position = position, lane.run = 0, lane.tree = nullptr;
      tokens += lane.count, count -= lane.count, position += lane.count;
      embed(lane), prepare(lane);
    };
    lanes_[0].done = lanes_[1].done = lanes_[1].active = false;
    next(lanes_[0]);
    for (int turn = 0; lanes_[0].active || lanes_[1].active; turn ^= 1) {
      Lane &lane = lanes_[turn], &other = lanes_[turn ^ 1];
      const int shape = lane.active ? prompt_runs_[lane.run].shape : 0;
      if (lane.active) prompt_npu_.start(shape, turn ? prompt_runs_[lane.run].other : prompt_runs_[lane.run].run, kSets, turn);
      if (other.done) {
        other.done = false;
        if (host_part(other)) other.run++, prepare(other);
        else other.active = false;
      }
      if (!other.active && (!lane.active || lane.run > 0)) next(other);
      if (!lane.active) continue;
      const double start = now();
      lane.groups = prompt_npu_.wait<float>(shape, kSets, turn);
      lane.done = true;
      times[1] += now() - start;
    }
    position_ = position;
    times[0] += now() - begin;
  }
  // Longer prompts, on the NPU with the attention. Its states are the last 6 tokens in order, for 8 rows each. The ring of a core holds
  // 7 tokens for its rows: 32 of every 512.
  void chunks(const int* tokens, int count) {
    const double begin = now();
    const auto copy_states = [&](bool back) {
      for (auto& run : runs_)
        for (auto& part : run.parts) {
          if (part.stage.op != kShortConv) continue;
          auto& states = chunk_states_[part.layer];
          states.resize(size_t(kConv - 1) * kDim);
          for (int c = 0; c < kCores; c++) {
            auto* ring = reinterpret_cast<float*>(run.chunk(c, part.tail_chunk) + kTailState);
            for (int k = 0; k < kConv - 1; k++)
              for (int e = 0; e < 16; e++) {
                float *a = ring + (position_ + 1 + k) % kConv * 128 + e * 8, *b = &states[((e / 4 * 64 + c * 4 + e % 4) * (kConv - 1) + k) * 8];
                std::memcpy(back ? a : b, back ? b : a, 32);
              }
            if (back) flush(ring, kRingFloats * 4);
          }
        }
    };
    copy_states(false);
    const bool featured = draft_file_ && featured_ == position_;
    if (featured) {
      if (late_from_ < late_to_) read_late();
      late_from_ = position_, late_to_ = featured_ = position_ + count;
      residuals_.resize(std::max(residuals_.size(), size_t((late_to_ + kTokens - 1) / kTokens - late_from_ / kTokens) * kDraftLayers * kDim * kTokens));
    }
    prefill_->run(tokens, count, position_, chunk_states_, [&](int token, float* row) { row6(table_ + size_t(token) * kRow6, row); },
                  [&](int position) { return rotation(position); }, [&](Layer& l, const float* y, int position, const Angles& a) { remember(l, y, position, a); },
                  [&](const Layer& l, const float* y, int position, int kv, const Angles& a, float* out) { attend(l, y, position, 1, kv, &a, out); },
                  [&](int layer, const float* h, int position, int first, int end) { if (featured) keep_residual(layer, h, position, first, end); }, featured);
    position_ += count;
    copy_states(true);
    times[1] += prefill_->waited;
    times[0] += now() - begin;
  }

  // ---------------------------------------------------------------- the output layer of follow()
  static constexpr int kEights = kVocab / 8;                 // 8 rows that follow each other
  static constexpr uint8_t kBanned = 255, kBranch = 254;     // kBranch: a guess, seen by the rows behind it
  // The residual behind the last layer, normalized: y as float32 for draw(), x for the output layer
  static void gather(const float* groups, int shape, int at, int t, float* row) {  // 2,048 values of a token
    for (int r = 0; r < 4; r++)
      for (int pair = 0; pair < kPairs; pair++)
        for (int e = 0; e < 4; e++) std::memcpy(row + (r * kPairs + pair) * kRows + e * 8, result(groups, shape, pair, at + r, t) + unit(t, e), 32);
  }
  void last_norm(int shape, int at, Lane& lane) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < kTokens; t++) {
      alignas(64) float row[kDim];
      gather(lane.groups, shape, at, t, row);
      float* normal = &lane.y[size_t(t) * kDim];
      rms_norm(row, norm_.data(), kDim, normal);
      spread(normal, t, lane.x.data());
    }
  }
  // 8 logits behind token t. row: in the results of one run
  static const float* eight(const float* groups, int row, int t) {
    return result(groups, kFollowHead, row / kRows % kPairs, row / 512, t) + unit(t, row / 8 % 4);
  }
  void highest(const float* groups, int run, int count) {    // tops_: the largest of 8 logits
    const int first = run * kHeadGroups * 512, rows = std::min(kVocab - first, kHeadGroups * 512);
#pragma omp parallel for schedule(static)
    for (int block = 0; block < rows / kRows; block++)
      for (int row = block * kRows; row < (block + 1) * kRows; row += 8)
        for (int t = 0; t < count; t++) {
          const __m256 v = _mm256_loadu_ps(eight(groups, row, t));
          const __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_max_ps(a, _mm_movehl_ps(a, a));
          tops_[size_t(t) * kEights + (first + row) / 8] = _mm_cvtss_f32(_mm_max_ss(b, _mm_movehdup_ps(b)));
        }
  }
  // A token behind token t, whose normalized residual is x. The 4-bit weights choose the candidates, their logits come from the 6-bit
  // weights of the file.
  int draw(const float* const* groups, int t, const float* x, const Sampling& how, const int* tokens, const Tree* tree) const {
    const auto seen = [&](int row) {
      if (since_[row] != kBranch) return since_[row] <= t;
      for (int r = 1; r <= t; r++)
        if (tokens[r] == row && tree->below[r] >> t & 1) return true;
      return false;
    };
    constexpr int kSpare = 14;                               // more candidates than top_k: the 4-bit weights may order them differently
    const auto weaken = [&](float v, int row) { return since_[row] == kBanned ? -INFINITY : !seen(row) ? v : v > 0 ? v / how.penalty : v * how.penalty; };
    const float* top = &tops_[size_t(t) * kEights];
    __m512 most = _mm512_set1_ps(-INFINITY);
    for (int i = 0; i < kEights; i += 16) most = _mm512_max_ps(most, _mm512_loadu_ps(top + i));
    const float best = _mm512_reduce_max_ps(most);
    if (!std::isfinite(best)) return -1;
    const size_t want = size_t(how.top_k) + kSpare;
    std::vector<std::pair<float, int>> list;
    for (float low = best - 4; list.size() < want; low -= 3) {
      list.clear();                                          // all rows from `low` on. The penalty raises no logit above `top`
      for (int i = 0; i < kEights; i += 16)
        for (unsigned k = _mm512_cmp_ps_mask(_mm512_loadu_ps(top + i), _mm512_set1_ps(low), _CMP_GE_OQ); k; k &= k - 1) {
          const int row = (i + static_cast<int>(_tzcnt_u32(k))) * 8, run = row / (kHeadGroups * 512);
          const float* v = eight(groups[run], row - run * kHeadGroups * 512, t);
          for (int j = 0; j < 8; j++)
            if (const float w = weaken(v[j], row + j); w >= low) list.emplace_back(w, row + j);
        }
    }
    const auto higher = std::greater<std::pair<float, int>>();
    std::nth_element(list.begin(), list.begin() + want - 1, list.end(), higher);
    list.resize(want);
    // Tokens that are far below the best one never come: do not compute them.
    const float floor = std::max_element(list.begin(), list.end())->first - 25 * how.temperature - 1;
    std::erase_if(list, [&](const auto& c) { return c.first < floor; });
    for (auto& c : list) c.first = weaken(dot6(table_ + size_t(c.second) * kRow6, x), c.second);
    std::sort(list.begin(), list.end(), higher);
    if (how.temperature == 0) return list[0].second;
    list.resize(std::min<size_t>(list.size(), how.top_k));
    double sum = 0;
    for (const auto& c : list) sum += std::exp((double(c.first) - list[0].first) / how.temperature);
    double left = how.numbers[tree ? tree->depth[t] : t] * sum;
    for (const auto& c : list)
      if ((left -= std::exp((double(c.first) - list[0].first) / how.temperature)) < 0) return c.second;
    return list.back().second;
  }

  // The attention of a layer. `at`: the first group of its inputs in the results. h and x become the inputs of the next run.
  void attention(Layer& l, int shape, int at, Lane& lane) {
    const double start = now();
    const int count = lane.count;
#pragma omp parallel
    {
#pragma omp for schedule(static)
      for (int t = 0; t < count; t++) {
        float* values = &lane.y[size_t(t) * 7 * 512];
        for (int r = 0; r < 7; r++)
          for (int pair = 0; pair < kPairs; pair++) {
            const float* g = result(lane.groups, shape, pair, at + r, t);
            for (int e = 0; e < 4; e++) std::memcpy(values + (r * kPairs + pair) * kRows + e * 8, g + unit(t, e), 32);
          }
        remember(l, values, lane.position + t, lane.angles[t]);
      }
#pragma omp for schedule(static)
      for (int pair = 0; pair < kPairs; pair++)
        for (int core = 0; core < 2; core++)
          for (int g = 0; g < 4; g++)
            std::memcpy(&lane.h[(size_t(pair * 2 + core) * 4 + g) * kGroupFloats], result(lane.groups, shape, pair, at + 7 + g, core * kCoreTokens), kGroupBytes);
#pragma omp for schedule(dynamic)
      for (int job = 0; job < kTokens / kLanes * (kHeads / 2); job++) {
        const int first = job / (kHeads / 2) * kLanes;
        if (first < count)
          attend_batch(l, &lane.y[size_t(first) * 7 * 512], lane.position + first, std::min(count - first, kLanes), job % (kHeads / 2) * 2, lane.angles + first,
                       &lane.out[size_t(first) * kDim], lane.tree);
      }
#pragma omp for schedule(static)
      for (int t = 0; t < count; t++) spread(&lane.out[size_t(t) * kDim], t, lane.x.data());
    }
    const int t = static_cast<int>(checks.next() % count);
    float h[kDim];
    gather(lane.groups, shape, at + 7, t, h);
    check(Checks::kPrompt, l.in_sums, h, l.norm.data(), &lane.y[size_t(t) * 7 * 512]);
    times[2] += now() - start;
  }
  // The last 6 convolution states before the batch, from the ring of the single token.
  void load_states(const Run& single, const Part& part, PromptRun& run, int piece, int position, const Tree& tree) {
    for (int pair = 0; pair < kPairs; pair++) {
      const auto* ring = reinterpret_cast<const float*>(single.chunk(pair, part.tail_chunk) + kTailState);
      for (int r = 0; r < 4; r++) {
        const size_t at = run.offset(pair, piece + r * kStateStride);
        auto* tail = reinterpret_cast<ConvolutionTail*>(run.data + at);
        for (int k = 0; k < kConv - 1; k++) std::memcpy(tail->state[k], ring + (position + 1 + k) % kConv * 128 + r * kRows, kRows * 4);
        std::memcpy(tail->before, tree.before, sizeof tail->before);
        run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE, sizeof tail->state + sizeof tail->before, at + offsetof(ConvolutionTail, state));
      }
    }
  }
  // Keep the convolution states of the last 6 tokens.
  void remember_states(Run& run, const Part& part, const float* groups, int shape, int group, int count, int position) {
    keep_states(run, part, count, position, [&](int pair, int g, int t) { return result(groups, shape, pair, group + g, t); });
  }
  // from(pair, group, token): where the states are, for the core of this token. rows: the token of each position, if they do not follow each other
  template <class F> static void keep_states(Run& run, const Part& part, int count, int position, F from, const int* rows = nullptr) {
    for (int c = 0; c < kPairs; c++) {
      auto* ring = reinterpret_cast<float*>(run.chunk(c, part.tail_chunk) + kTailState);
      for (int i = std::max(0, count - (kConv - 1)); i < count; i++) {
        const int t = rows ? rows[i] : i;
        for (int e = 0; e < 16; e++) std::memcpy(ring + (position + i) % kConv * 128 + e * 8, from(c, e / 4, t) + unit(t, e % 4), 32);
      }
      flush(ring, kRingFloats * 4);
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
  // y holds the queries, keys, values and gates of one token.
  void remember(Layer& l, const float* y, int position, const Angles& angles) const {
    const float *k = y + kDim, *v = k + kKv * kHead;
    for (int h = 0; h < kKv; h++) {
      float* key = &l.keys[(size_t(h) * span_ + position) * kHead];
      rms_norm(k + h * kHead, l.k_norm.data(), kHead, key);
      rotate(key, angles.cos[l.sliding], angles.sin[l.sliding]);
      std::memcpy(&l.values[(size_t(h) * span_ + position) * kHead], v + h * kHead, kHead * 4);
    }
  }
  // The query heads of one kv head read its keys and values together. y and out: 7 * 512 and 2,048 values for each token.
  void attend(const Layer& l, const float* y, int position, int count, int kv, const Angles* angles, float* out) const {
    constexpr int kQueries = kHeads / kKv, kBlock = 32;  // the keys or values of a block of positions stay in the first cache
    struct Token {
      int first, end;  // positions
      alignas(64) float q[kQueries][kHead], r[kQueries][kHead];
      float top[kQueries], sum[kQueries];
      float* score[kQueries];  // from `first` on
    } token[kSets];
    const float *keys = &l.keys[size_t(kv) * span_ * kHead], *values = &l.values[size_t(kv) * span_ * kHead];
    const size_t padded = (size_t(position) + count + 15) / 16 * 16;
    thread_local std::vector<float> scores;
    scores.resize(padded * kQueries * count);
    for (int s = 0; s < count; s++) {
      Token& k = token[s];
      k.end = position + s + 1;
      k.first = l.sliding ? std::max(0, k.end - kWindow) : 0;
      for (int j = 0; j < kQueries; j++) {
        rms_norm(y + s * 7 * 512 + (kv * kQueries + j) * kHead, l.q_norm.data(), kHead, k.q[j]);
        rotate(k.q[j], angles[s].cos[l.sliding], angles[s].sin[l.sliding]);
        k.score[j] = &scores[(s * kQueries + j) * padded];
        k.top[j] = -INFINITY;
        k.sum[j] = 0;
        std::fill_n(k.r[j], kHead, 0.f);
      }
    }
    const int end = position + count;
    for (int block = token[0].first; block < end; block += kBlock)
      for (int s = 0; s < count; s++) {
        Token& k = token[s];
        for (int p = std::max(block, k.first); p < std::min(block + kBlock, k.end); p++) {
          const float* key = keys + size_t(p) * kHead;
          __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
          for (int i = 0; i < kHead; i += 16) {
            const __m512 v = _mm512_loadu_ps(key + i);
            s0 = _mm512_fmadd_ps(_mm512_load_ps(k.q[0] + i), v, s0);
            s1 = _mm512_fmadd_ps(_mm512_load_ps(k.q[1] + i), v, s1);
            s2 = _mm512_fmadd_ps(_mm512_load_ps(k.q[2] + i), v, s2);
            s3 = _mm512_fmadd_ps(_mm512_load_ps(k.q[3] + i), v, s3);
          }
          const float sums[kQueries] = {_mm512_reduce_add_ps(s0), _mm512_reduce_add_ps(s1), _mm512_reduce_add_ps(s2), _mm512_reduce_add_ps(s3)};
          for (int j = 0; j < kQueries; j++) {
            const float v = k.score[j][p - k.first] = sums[j] * 0.0883883476f;  // 1 / sqrt(128)
            k.top[j] = std::max(k.top[j], v);
          }
        }
      }
    for (int s = 0; s < count; s++)
      for (int j = 0; j < kQueries; j++) {
        Token& k = token[s];
        for (int t = 0, n = k.end - k.first; t < n; t += 16) {
          const __mmask16 m = n - t >= 16 ? 0xffff : (1u << (n - t)) - 1;
          const __m512 e = _mm512_maskz_mov_ps(m, exp16(_mm512_sub_ps(_mm512_loadu_ps(k.score[j] + t), _mm512_set1_ps(k.top[j]))));
          _mm512_storeu_ps(k.score[j] + t, e);
          k.sum[j] += _mm512_reduce_add_ps(e);
        }
      }
    for (int block = token[0].first; block < end; block += kBlock)
      for (int s = 0; s < count; s++)
        for (int j = 0; j < kQueries; j++) {
          Token& k = token[s];
          __m512 v[8];
          for (int i = 0; i < 8; i++) v[i] = _mm512_load_ps(k.r[j] + i * 16);
          for (int p = std::max(block, k.first); p < std::min(block + kBlock, k.end); p++) {
            const __m512 w = _mm512_set1_ps(k.score[j][p - k.first]);
            for (int i = 0; i < 8; i++) v[i] = _mm512_fmadd_ps(w, _mm512_loadu_ps(values + size_t(p) * kHead + i * 16), v[i]);
          }
          for (int i = 0; i < 8; i++) _mm512_store_ps(k.r[j] + i * 16, v[i]);
        }
    for (int s = 0; s < count; s++)
      for (int j = 0; j < kQueries; j++) {
        const int head = kv * kQueries + j;
        const float gate = y[s * 7 * 512 + kDim + 2 * kKv * kHead + head];
        const __m512 scale = _mm512_set1_ps(1.f / (token[s].sum[j] * (1.f + std::exp(-gate))));
        for (int i = 0; i < kHead; i += 16) _mm512_storeu_ps(out + s * kDim + head * kHead + i, _mm512_mul_ps(_mm512_load_ps(token[s].r[j] + i), scale));
      }
  }

  // The tokens from `position` on that attend to position p, as a mask of vector lanes.
  static __mmask16 visible(const Layer& l, int p, int position, int count, const Tree* tree) {
    if (tree) {
      if (p >= position) return tree->below[p - position];
      if (!l.sliding || p >= position - kWindow + kCoreTokens) return static_cast<__mmask16>((1u << count) - 1);
      unsigned rows = 0;
      for (int t = 0; t < count; t++) rows |= unsigned(tree->depth[t] < p - position + kWindow) << t;
      return static_cast<__mmask16>(rows);
    }
    const int from = std::max(0, p - position), to = l.sliding ? std::min(count, p - position + kWindow) : count;
    return static_cast<__mmask16>(((1u << to) - 1) & ~((1u << from) - 1));
  }
  // attend() for up to 16 tokens and the query heads `head` and `head` + 1. Lane t of a vector belongs to token t.
  void attend_batch(const Layer& l, const float* y, int position, int count, int head, const Angles* angles, float* out, const Tree* tree) const {
    constexpr int kPair = 2, kKeys = 6, kBlock = 48;  // a block of keys or values fits the L1 cache
    const int first = l.sliding ? std::max(0, position + 1 - kWindow) : 0, n = position + count - first;
    const size_t base = (size_t(head / (kHeads / kKv)) * span_ + first) * kHead;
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
      for (int p = 0; p < n; p++) top = _mm512_mask_max_ps(top, visible(l, first + p, position, count, tree), top, _mm512_mul_ps(score[size_t(p) * kPair + h], scale));
      for (int p = 0; p < n; p++) {
        __m512& s = score[size_t(p) * kPair + h];
        s = _mm512_maskz_mov_ps(visible(l, first + p, position, count, tree), exp16(_mm512_fmsub_ps(s, scale, top)));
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
    std::vector<float> token(kDim), got(kDim), y;
    row6(table_ + kRow6, token.data());
    auto h = token, x = normal(h, layers_[0].norm);
    // The same token in the whole batch. The results of the first one are compared below. The states depend on no other token:
    // they are also compared for the first token of the second cores.
    for (int t = 0; t < kTokens; t++) {
      spread(h.data(), t, lanes_[0].h.data());
      spread(x.data(), t, lanes_[0].x.data());
    }
    give_inputs(prompt_runs_[0], lanes_[0].h.data(), lanes_[0].x.data());
    const float* groups = prompt_npu_.execute<float>(kPromptFirst, prompt_runs_[0].run);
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
    // The same token twice. The second one sees the convolution states of the first one.
    for (int s = 0; s < kSets; s++) send(runs_[0], s, h.data(), x.data(), static_cast<int>(runs_[0].parts.size()));
    const Block* blocks = npu_.execute<Block>(kFirst, runs_[0].run);
    std::vector<float> states[kLayers];
    for (int s = 0; s < kSets; s++, blocks += shapes[kFirst].results * kCores) {
      h = token;
      x = normal(h, layers_[0].norm);
      for (const Part& p : runs_[0].parts) {
        const Layer& l = layers_[p.layer];
        const Block* tail = blocks + p.blocks_at * kCores;
        got.resize(kDim);
        if (p.stage.op == kShortConv) {
          y = product(l.in, x);
          for (int i = 0; i < kDim; i++) {
            got[i] = y[i] * y[2 * kDim + i];
            x[i] = y[kDim + i] * (got[i] * l.conv[6 * kDim + i] + (s > 0 ? states[p.layer][i] * l.conv[5 * kDim + i] : 0.f));
          }
          y = got;
          copy_rows(tail, 4, got.data());
          compare(kTestConvIn, got.data(), y.data(), kDim);
          if (s == 0) {
            states[p.layer] = y;
            if (group == 0) compare_prompt(y, kCoreTokens);
            group += compare_prompt(y, 0);
          }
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
          if (s > 0) continue;
          group += compare_prompt(y, 0);
          compare_prompt(h, 0);
        }
      }
    }
    // The head uses the residual that the NPU returned.
    Run& last = runs_[kRuns - 1];
    std::vector<float> logits(kVocab);
    for (int s = 0; s < kSets; s++) send(last, s, h.data(), normal(h, norm_).data(), static_cast<int>(last.parts.size()));
    blocks = npu_.execute<Block>(kLast, last.run);
    std::vector<float> want;
    alignas(64) float row[kDim];
    uint8_t level[64];
    for (int s = 0; s < kSets; s++, blocks += shapes[kLast].results * kCores) {
      copy_rows(blocks + last.parts[4].blocks_at * kCores, 4, h.data());
      copy_rows(blocks + last.parts[5].first_round * kCores, kVocab / 512, logits.data());
      x = normal(h, norm_);
      std::vector<float> have;
      want.clear();
      for (int r = 0; r < kVocab; r += 61) {
        row6(table_ + size_t(r) * kRow6, row);
        double y = 0;
        for (int b = 0; b < kDim; b += 64) {
          const float scale = coarse(row + b, level);
          for (int i = 0; i < 64; i++) y += (level[i] - 1.5f) * scale * x[b + i];
        }
        want.push_back(static_cast<float>(y));
        have.push_back(logits[r]);
      }
      compare(kTestHead, have.data(), want.data(), have.size());
    }
    // The long way through all layers against the short one: the values of the last attention layer. The two ways round differently.
    constexpr int kCount = 96;
    int tokens[kCount];
    for (int i = 0; i < kCount; i++) tokens[i] = 1000 + i * 997;
    const Layer& deepest = layers_[kLayers - 2];
    reset();
    batches(tokens, kCount);
    const std::vector<float> values(deepest.values.begin(), deepest.values.begin() + kCount * kHead);
    reset();
    chunks(tokens, kCount);
    compare(kTestPrefill, deepest.values.data(), values.data(), values.size());
    // Rounding x to bfloat16 gives about 0.003.
    for (int i = 0; i < kTests; i++)
      require(test_error[i] < (i == kTestPrefill ? 0.1 : 1e-2), "NPU result " + std::to_string(i) + " differs from the reference: " + std::to_string(test_error[i]));
  }

#include "draft.h"
  int context_, span_, position_ = 0;  // span_: positions in the keys and values of a head, a multiple of 8
  const Block* second_ = nullptr;  // the output layer of the second token of the last step
  float second_h_[kDim];
  std::vector<int> chosen_;  // see refine()
  std::vector<float> exact_;
  Gguf file_;
  xrt::device device_;
  Npu npu_, prompt_npu_;
  const uint8_t* table_ = nullptr;
  std::vector<float> norm_;
  Layer layers_[kLayers];
  Run runs_[kRuns];
  PromptRun prompt_runs_[kRuns], follow_last_, head_runs_[kHeadRuns];
  double inv_freq_[2][64];
  Lane lanes_[2];
  std::vector<float> states_, tops_;     // see follow()
  std::vector<uint8_t> since_;           // the first token of a follow() for which a token counts as seen. kBanned: never comes
  std::vector<float> chunk_states_[kLayers];
  RowSums head_sums_, guess_sums_;
  std::unique_ptr<Prefill> prefill_;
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
API int lfm3_step(void* m, const int* tokens, int count, float* logits) {
  return guard([&] { static_cast<Model*>(m)->step(tokens, count, logits); return 0; }, -1);
}
API int lfm3_second(void* m, float* logits) {
  return guard([&] { static_cast<Model*>(m)->second(logits); return 0; }, -1);
}
API int lfm3_back(void* m) {
  return guard([&] { static_cast<Model*>(m)->back(); return 0; }, -1);
}
API int lfm3_prompt(void* m, const int* tokens, int count) {
  return guard([&] { static_cast<Model*>(m)->prompt(tokens, count); return 0; }, -1);
}
API int lfm3_last(void* m, const int* tokens, int count, float* logits) {
  return guard([&] { return static_cast<Model*>(m)->follow(tokens, count, nullptr, {nullptr, nullptr, 0, 0, 1, 0, 1, nullptr}, logits); }, -1);
}
API void* lfm3_open_draft(const char* path, const char* kernels, int context, int threads, const char* draft) {
  return guard([&]() -> void* { return new Model(path, kernels, context, threads, draft); }, nullptr);
}
API int lfm3_draft(void* m, int token, int most, int* tokens, int* parents, const int* banned, int banned_count) {
  return guard([&] { return static_cast<Model*>(m)->draft(token, most, tokens, parents, {banned, size_t(banned_count)}); }, -1);
}
API int lfm3_follow_tree(void* m, const int* tokens, const int* parents, int count, int* out, const int* seen, int seen_count, const int* banned, int banned_count,
                         int top_k, float temperature, float penalty, const double* numbers) {
  return guard([&] {
    return static_cast<Model*>(m)->follow(tokens, count, out, {seen, banned, seen_count, banned_count, top_k, temperature, penalty, numbers}, nullptr, parents);
  }, -1);
}
API int lfm3_follow(void* m, const int* tokens, int count, int* out, const int* seen, int seen_count, const int* banned, int banned_count, int top_k,
                    float temperature, float penalty, const double* numbers) {
  return guard([&] { return static_cast<Model*>(m)->follow(tokens, count, out, {seen, banned, seen_count, banned_count, top_k, temperature, penalty, numbers}); }, -1);
}
// total, NPU wait, attention on the host. Clears the counters.
API void lfm3_times(void* m, double* out) {
  auto& t = static_cast<Model*>(m)->times;
  std::copy_n(t, 3, out);
  std::fill_n(t, 3, 0.0);
}
API void lfm3_test(void* m, double* errors) { std::copy_n(static_cast<Model*>(m)->test_error, int(kTests), errors); }
