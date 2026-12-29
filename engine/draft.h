// The draft model (DFlash2): 5 layers that guess up to 15 tokens at once. Included in class Model.
// It reads the residuals behind 5 layers of the main model, and its own guesses: the last known token and 15 times <|pad|>.
// A block: x += conv1(W_out * attention(conv0(x))), x += conv1(W_down * silu(..) * ..(conv0(x))). See mix() in npu/prompt.cc for conv0, conv1.
// The NPU computes everything but the attention, on the cores with the first 16 tokens of a batch.
static constexpr int kDraftLayers = 5, kDraftFfn = kDraftBlocks * 512, kGuesses = kCoreTokens - 1, kChoices = 16, kRank = 256;
struct DraftLayer {
  Rows mix, in, out, ffn_mix, gate, up, down;                // used while packing
  std::vector<float> norm, ffn_norm, base, ffn_base;         // base: [end][token before][2,048]
  Layer cache;                                               // norms, keys and values of the attention
};
static int tap(int run) { return run == 1 ? 0 : run == 3 ? 1 : run == 5 ? 2 : run == 9 ? 3 : run == kRuns - 1 ? 4 : -1; }  // the layers 2, 6, 10, 18, 22

void load_draft(const std::string& path) {
  draft_file_ = std::make_unique<Gguf>(path, "dflash");
  const auto rows = [&](const std::string& name, uint64_t in, uint64_t out, Rows& list) {
    const auto& t = draft_file_->at(name, 2, {in, out});
    for (uint64_t r = 0; r < out; r++) list.push_back(t.data + r * (in / 32 * 18));
  };
  // The factors for the rows of a pair: 32 of the 512 results, [end][token before][8 times 16 rows]
  const auto factors = [&](const std::string& name) {
    Rows all, list;
    rows(name, kDim, 512, all);
    for (int pair = 0; pair < kPairs; pair++)
      for (int c = 0; c < 32; c++) list.push_back(all[c / 8 * 128 + (c % 8 / 2 * kPairs + pair) * 2 + c % 2]);
    return list;
  };
  for (int l = 0; l < kDraftLayers; l++) {
    DraftLayer& d = draft_[l];
    const std::string p = "blk." + std::to_string(l) + ".";
    d.norm = draft_file_->floats(p + "attn_norm.weight", {kDim});
    d.ffn_norm = draft_file_->floats(p + "ffn_norm.weight", {kDim});
    d.base = draft_file_->floats(p + "attn_conv_base", {kDim, 2, 2});
    d.ffn_base = draft_file_->floats(p + "ffn_conv_base", {kDim, 2, 2});
    d.mix = factors(p + "attn_conv_proj.weight");
    d.ffn_mix = factors(p + "ffn_conv_proj.weight");
    rows(p + "attn_q.weight", kDim, kDim, d.in);
    rows(p + "attn_k.weight", kDim, kKv * kHead, d.in);
    rows(p + "attn_v.weight", kDim, kKv * kHead, d.in);
    rows(p + "attn_output.weight", kDim, kDim, d.out);
    rows(p + "ffn_gate.weight", kDim, kDraftFfn, d.gate);
    rows(p + "ffn_up.weight", kDim, kDraftFfn, d.up);
    rows(p + "ffn_down.weight", kDraftFfn, kDim, d.down);
    d.cache.q_norm = draft_file_->floats(p + "attn_q_norm.weight", {kHead});
    d.cache.k_norm = draft_file_->floats(p + "attn_k_norm.weight", {kHead});
    d.cache.keys.resize((size_t(kKv) * span_ + 8) * kHead);
    d.cache.values.resize(size_t(kKv) * span_ * kHead);
  }
  Rows join;
  rows("fc.weight", kDraftLayers * kDim, kDim, join);
  for (int k = 0; k < kDraftLayers; k++)
    for (const uint8_t* row : join) taps_[k].push_back(row + k * (kDim / 32 * 18));
  feature_norm_ = draft_file_->floats("enc.output_norm.weight", {kDim});
  draft_norm_ = draft_file_->floats("output_norm.weight", {kDim});
  before_ = draft_file_->at("selector_predecessor.weight", 8, {kRank, kVocab}).data;
  after_ = draft_file_->at("selector_successor.weight", 8, {kRank, kVocab}).data;
  const uint8_t* hidden = draft_file_->at("selector_hidden.weight", 2, {kDim, kRank}).data;
  selector_.resize(size_t(kRank) * kDim);
  for (size_t i = 0; i < selector_.size(); i++) {            // Q4_0: a factor and 32 values, the first 16 in the low halves of the bytes
    const uint8_t* block = hidden + i / 32 * 18;
    selector_[i] = half(block) * ((block[2 + i % 16] >> (i % 32 / 16 * 4) & 15) - 8);
  }
  features_.resize(size_t(span_) * kDim);
}
static void selector_row(const uint8_t* table, int token, float* to) {  // Q8_0: a factor and 32 values
  const uint8_t* block = table + size_t(token) * (kRank / 32 * 34);
  for (int i = 0; i < kRank; i += 32, block += 34)
    for (int k = 0; k < 32; k += 16)
      _mm512_storeu_ps(to + i + k, _mm512_mul_ps(_mm512_set1_ps(half(block)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 2 + k))))));
}
static float dot(const float* a, const float* b, int count) {
  __m512 s[4] = {};
  for (int i = 0; i < count; i += 64)
    for (int k = 0; k < 4; k++) s[k] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + k * 16), _mm512_loadu_ps(b + i + k * 16), s[k]);
  return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s[0], s[1]), _mm512_add_ps(s[2], s[3])));
}

// The stream of a pair of cores
struct Stream {
  uint8_t* data;
  int pair, at;
  uint8_t* piece() { return data + size_t(at++) * kPieceBytes; }
  // `count` groups of rows from `group`, for the columns [512 * column, 512 * (column + 1))
  void products(std::initializer_list<const Rows*> lists, int group, int count, int column) {
    for (int half = 0; half < 2; half++)
      for (const Rows* rows : lists)
        for (int g = group; g < group + count; g++) pack_piece(*rows, size_t(g * kPairs + pair) * kRows, column * 2 + half, piece());
  }
  void square(const Rows& rows, int group, int count) {      // 2,048 columns
    for (int c = 0; c < 4; c++) products({&rows}, group, count, c);
  }
  void tail(const std::vector<float>* base, int end, const std::vector<float>* norm) {
    auto* t = reinterpret_cast<ResidualTail*>(piece());
    std::memset(t, 0, kPieceBytes);
    for (int r = 0; r < 4; r++) {
      const int row = (r * kPairs + pair) * kRows;
      for (int k = 0; base && k < 2; k++) std::memcpy(t->base[k][r], &(*base)[size_t(end * 2 + k) * kDim + row], kRows * 4);
      if (norm) std::memcpy(t->norm[r], norm->data() + row, kRows * 4);
    }
  }
};
// The runs go from one attention to the next: 0 to 4 end with the products before the attention of this layer, 5 is the rest of the last layer.
void build_draft(int index, PromptRun& run) {
  run.shape = index == 0 ? kDraftFirst : index == kDraftLayers ? kDraftLast : kDraftMiddle;
  run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
  run.data = run.weights.map<uint8_t*>();
  const auto step = [&](int op) { run.steps.op[run.steps.count++] = op; };
  if (index > 0) step(kStepMixOutput), step(kStepMixIn), step(kStepMixFeedForward);
  if (index < kDraftLayers) step(kStepMixIn), step(kStepAttention);
  int end = 0;
#pragma omp parallel for schedule(static)
  for (int pair = 0; pair < kPairs; pair++) {
    Stream s{run.data + run.offset(pair, 0), pair, kInitPieces};
    std::memset(s.data, 0, size_t(kInitPieces) * kPieceBytes);
    if (index > 0) {
      const DraftLayer& d = draft_[index - 1];
      s.square(d.out, 0, 4);
      s.tail(&d.base, 1, &d.ffn_norm);
      s.square(d.ffn_mix, 0, 1);
      s.tail(&d.ffn_base, 0, nullptr);
      for (int block = 0; block < kDraftBlocks; block++) {
        for (int c = 0; c < 4; c++) s.products({&d.gate, &d.up}, block, 1, c);
        if (block > 0) s.products({&d.down}, 0, 4, block - 1);
      }
      s.products({&d.down}, 0, 4, kDraftBlocks - 1);
      s.tail(&d.ffn_base, 1, index < kDraftLayers ? &draft_[index].norm : &draft_norm_);
    }
    if (index < kDraftLayers) {
      const DraftLayer& d = draft_[index];
      s.square(d.mix, 0, 1);
      s.tail(&d.base, 0, nullptr);
      s.square(d.in, 0, 4);
      s.square(d.in, 4, 3);
    }
    if (pair == 0) end = s.at;
  }
  require(end == shapes[run.shape].chunks, std::string("the steps do not match build.py: ") + shapes[run.shape].name);
  run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  run.run = prompt_npu_.prepare(run.shape, run.weights);
}
// Long prompts: the residuals come from class Prefill. A run multiplies those behind two of the layers, x and h, with their matrices.
void build_join(int index) {
  PromptRun& run = join_runs_[index];
  run.shape = kDraftJoin;
  run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
  run.data = run.weights.map<uint8_t*>();
  run.steps.count = 2;
  run.steps.op[0] = kStepAttention, run.steps.op[1] = kStepTap;
  const Rows none, &second = index * 2 + 1 < kDraftLayers ? taps_[index * 2 + 1] : none;
#pragma omp parallel for schedule(static)
  for (int pair = 0; pair < kPairs; pair++) {
    Stream s{run.data + run.offset(pair, 0), pair, kInitPieces};
    std::memset(s.data, 0, size_t(kInitPieces) * kPieceBytes);
    s.square(taps_[index * 2], 0, 4), s.square(none, 0, 3), s.square(second, 0, 4);
    s.tail(nullptr, 0, nullptr);
  }
  run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  run.run = prompt_npu_.prepare(run.shape, run.weights);
}
// A residual of Prefill, [16 of 8 tokens][256 of 8 rows] tiles -> the order of spread()
void keep_residual(int layer, const float* h, int position, int first, int end) {
  const int k = layer == 2 ? 0 : layer == 6 ? 1 : layer == 10 ? 2 : layer == 18 ? 3 : layer == 22 ? 4 : -1;
  if (k < 0) return;
  first += position, end += position;
#pragma omp parallel for schedule(static)
  for (int eight = first / 8; eight < (end + 7) / 8; eight++) {
    const float* from = h + size_t(eight - position / 8) * 256 * kUnitFloats;
    float* to = &residuals_[(size_t(eight / 4 - late_from_ / kTokens) * kDraftLayers + k) * kDim * kTokens];
    for (int r = 0; r < 256; r++)
      std::memcpy(to + (size_t(r / 4 % kPairs * 2 + eight % 4 / 2) * 4 + r / 64) * kGroupFloats + unit(eight % 2 * 8, r % 4), from + r * kUnitFloats, kUnitFloats * 4);
  }
}
// The features of the tokens from late_from_ to late_to_, which Prefill has read
void read_late() {
  Lane& lane = draft_lane_;
  lane.sum.resize(size_t(kTokens) * kDim);
  for (int block = late_from_ / kTokens; block * kTokens < late_to_; block++) {
    const float* from = &residuals_[size_t(block - late_from_ / kTokens) * kDraftLayers * kDim * kTokens];
    for (int i = 0; i < 3; i++) {
      const float* x = from + size_t(i * 2) * kDim * kTokens;
      give_inputs(join_runs_[i], i < 2 ? x + size_t(kDim) * kTokens : x, x);
      const float* groups = prompt_npu_.execute<float>(kDraftJoin, join_runs_[i].run);
#pragma omp parallel for schedule(static)
      for (int t = 0; t < kTokens; t++)
        for (int first = 0; first < (i < 2 ? 8 : 4); first += 7) {
          alignas(64) float row[kDim];
          gather(groups, kDraftJoin, first, t, row);
          float* sum = &lane.sum[size_t(t) * kDim];
          for (int j = 0; j < kDim; j += 16) _mm512_storeu_ps(sum + j, i + first == 0 ? _mm512_load_ps(row + j) : _mm512_add_ps(_mm512_loadu_ps(sum + j), _mm512_load_ps(row + j)));
        }
    }
    for (int t = 0; t < kTokens; t++)
      if (block * kTokens + t >= late_from_ && block * kTokens + t < late_to_) keep_feature(lane, t, block * kTokens + t);
  }
  late_from_ = late_to_ = 0;
}

// Keys and values of the known tokens for all layers
void build_context() {
  PromptRun& run = context_run_;
  run.shape = kDraftContext;
  run.weights = prompt_npu_.buffer(run.offset(kPairs, 0));
  run.data = run.weights.map<uint8_t*>();
  run.steps.count = 2;
  run.steps.op[0] = run.steps.op[1] = kStepAttention;
  Rows rows;
  for (const DraftLayer& d : draft_) rows.insert(rows.end(), d.in.begin() + kDim, d.in.end());
#pragma omp parallel for schedule(static)
  for (int pair = 0; pair < kPairs; pair++) {
    Stream s{run.data + run.offset(pair, 0), pair, kInitPieces};
    std::memset(s.data, 0, size_t(kInitPieces) * kPieceBytes);
    for (int step = 0; step < 2; step++) s.square(rows, step * 7, 4), s.square(rows, step * 7 + 4, 3);
  }
  run.weights.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  run.run = prompt_npu_.prepare(run.shape, run.weights);
}

Angles draft_rotation(int position) const {
  Angles a{};
  for (int i = 0; i < 64; i++) {
    const double angle = position * std::pow(1e6, -i / 64.0);
    a.cos[0][i] = static_cast<float>(std::cos(angle)), a.sin[0][i] = static_cast<float>(std::sin(angle));
  }
  return a;
}
// The products of a tapped residual are the first results of a run. The features are the normalized sum of 5 of them.
void add_tap(Lane& lane, int run, int shape) {
  lane.sum.resize(size_t(kTokens) * kDim);
  for (int t = 0; t < lane.count; t++) {
    alignas(64) float row[kDim];
    gather(lane.groups, shape, 0, t, row);
    float* sum = &lane.sum[size_t(t) * kDim];
    for (int i = 0; i < kDim; i += 16) _mm512_storeu_ps(sum + i, tap(run) == 0 ? _mm512_load_ps(row + i) : _mm512_add_ps(_mm512_loadu_ps(sum + i), _mm512_load_ps(row + i)));
  }
}
void keep_feature(const Lane& lane, int t, int position) { rms_norm(&lane.sum[size_t(t) * kDim], feature_norm_.data(), kDim, &features_[size_t(position) * kDim]); }

// The keys and values of the tokens that the main model has read since the last call
void read_context() {
  Lane& lane = draft_lane_;
  if (late_from_ < late_to_) read_late();
  while (known_ < position_) {
    const int count = std::min(position_ - known_, kTokens);
    std::fill(lane.x.begin(), lane.x.end(), 0.f);
    for (int t = 0; t < count; t++) spread(&features_[size_t(known_ + t) * kDim], t, lane.x.data());
    give_inputs(context_run_, lane.x.data(), lane.x.data());
    const float* groups = prompt_npu_.execute<float>(kDraftContext, context_run_.run);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < count; t++) {
      const Angles angles = draft_rotation(known_ + t);
      float y[2 * kDim];                                     // remember() wants the keys behind 2,048 queries
      for (int l = 0; l < kDraftLayers; l++) {
        for (int r = 0; r < 2; r++)
          for (int pair = 0; pair < kPairs; pair++)
            for (int e = 0; e < 4; e++) std::memcpy(y + kDim + (r * kPairs + pair) * kRows + e * 8, result(groups, kDraftContext, pair, l * 2 + r, t) + unit(t, e), 32);
        remember(draft_[l].cache, y, known_ + t, angles);
      }
    }
    known_ += count;
  }
}
void draft_attention(DraftLayer& d, int shape, Lane& lane) {
  static const Tree everyone = [] {
    Tree t;
    std::fill_n(t.below, kCoreTokens, __mmask16(0xffff));
    return t;
  }();
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (int t = 0; t < kCoreTokens; t++) {
      float* values = &lane.y[size_t(t) * 7 * 512];
      for (int r = 0; r < 6; r++)
        for (int pair = 0; pair < kPairs; pair++)
          for (int e = 0; e < 4; e++) std::memcpy(values + (r * kPairs + pair) * kRows + e * 8, result(lane.groups, shape, pair, r, t) + unit(t, e), 32);
      std::fill_n(values + kDim + 2 * kKv * kHead, kHeads, 100.f);  // open gates
      remember(d.cache, values, position_ + t, lane.angles[t]);
    }
#pragma omp for schedule(static)
    for (int pair = 0; pair < kPairs; pair++)
      for (int g = 0; g < 4; g++) std::memcpy(&lane.h[(size_t(pair * 2) * 4 + g) * kGroupFloats], result(lane.groups, shape, pair, 7 + g, 0), kGroupBytes);
#pragma omp for schedule(dynamic)
    for (int job = 0; job < kHeads / 2; job++) attend_batch(d.cache, lane.y.data(), position_, kCoreTokens, job * 2, lane.angles, lane.out.data(), &everyone);
#pragma omp for schedule(static)
    for (int t = 0; t < kCoreTokens; t++) spread(&lane.out[size_t(t) * kDim], t, lane.x.data());
  }
}
// The largest of 8 logits, and the sum of exp(logit), for the first 16 tokens
void scan(const float* groups, int run) {
  const int first = run * kHeadGroups * 512, rows = std::min(kVocab - first, kHeadGroups * 512);
#pragma omp parallel
  {
    __m512 sums[8] = {};
#pragma omp for schedule(static)
    for (int block = 0; block < rows / kRows; block++)
      for (int e = 0; e < 4; e++) {
        const float* p = result(groups, kFollowHead, block % kPairs, block / kPairs, 0) + unit(0, e);
        const int at = (first + block * kRows) / 8 + e;
        for (int t = 0; t < kCoreTokens; t += 2, p += 16) {
          const __m512 v = _mm512_loadu_ps(p);
          sums[t / 2] = _mm512_add_ps(sums[t / 2], exp16(v));
          tops_[size_t(t) * kEights + at] = largest(_mm512_castps512_ps256(v));
          tops_[size_t(t + 1) * kEights + at] = largest(_mm512_extractf32x8_ps(v, 1));
        }
      }
#pragma omp critical
    for (int t = 0; t < 8; t++) sum_[t * 2] += _mm512_mask_reduce_add_ps(0xff, sums[t]), sum_[t * 2 + 1] += _mm512_mask_reduce_add_ps(0xff00, sums[t]);
  }
}
static float largest(__m256 v) {
  const __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_max_ps(a, _mm_movehl_ps(a, a));
  return _mm_cvtss_f32(_mm_max_ss(b, _mm_movehdup_ps(b)));
}
// The 16 best tokens for guess d
void pick_tokens(const float* const* groups, int d, const float* x, std::span<const int> banned) {
  const int t = d + 1;
  const float* top = &tops_[size_t(t) * kEights];
  constexpr size_t kWant = kChoices + 6;
  float best[kEights / 16], low;                             // at least kWant logits are as high as the best ones of kWant blocks
  for (int i = 0; i < kEights; i += 16) best[i / 16] = _mm512_reduce_max_ps(_mm512_loadu_ps(top + i));
  std::nth_element(best, best + kWant - 1, best + kEights / 16, std::greater<float>());
  low = best[kWant - 1];
  std::vector<std::pair<float, int>> list;
  for (int i = 0; i < kEights; i += 16)
    for (unsigned k = _mm512_cmp_ps_mask(_mm512_loadu_ps(top + i), _mm512_set1_ps(low), _CMP_GE_OQ); k; k &= k - 1) {
      const int row = (i + static_cast<int>(_tzcnt_u32(k))) * 8, run = row / (kHeadGroups * 512);
      const float* v = eight(groups[run], row - run * kHeadGroups * 512, t);
      for (int j = 0; j < 8; j++)
        if (v[j] >= low) list.emplace_back(v[j], row + j);
    }
  choice_[d][0] = -1;
  if (list.size() < kWant) return;                           // the NPU returned invalid logits
  const auto higher = std::greater<std::pair<float, int>>();
  std::nth_element(list.begin(), list.begin() + kWant - 1, list.end(), higher);
  list.resize(kWant);
  for (auto& c : list) c.first = std::count(banned.begin(), banned.end(), c.second) ? -INFINITY : dot6(table_ + size_t(c.second) * kRow6, x);
  std::sort(list.begin(), list.end(), higher);
  double part = 0;
  for (int c = 0; c < kChoices; c++) choice_[d][c] = list[c].second, logit_[d][c] = list[c].first, part += std::exp(double(list[c].first));
  mass_[d] = static_cast<float>(std::min(0.0, std::log(part / sum_[t])));
}
// log(probability) of every choice for guess d behind every choice for the one before: logit + sum(before[k] * gate[k] * after[k])
void pick_scores(int d, const float* x) {
  alignas(64) float gate[kRank], after[kChoices][kRank], before[kRank];
  for (int k = 0; k < kRank; k++) gate[k] = dot(&selector_[size_t(k) * kDim], x, kDim);
  for (int c = 0; c < kChoices; c++) {
    selector_row(after_, choice_[d][c], after[c]);
    for (int k = 0; k < kRank; k++) after[c][k] *= gate[k];
  }
  for (int p = 0; p < (d ? kChoices : 1); p++) {
    selector_row(before_, d ? choice_[d - 1][p] : anchor_, before);
    float most = -INFINITY, sum = 0;
    for (int c = 0; c < kChoices; c++) most = std::max(most, score_[d][p][c] = logit_[d][c] + dot(before, after[c], kRank));
    for (float v : score_[d][p]) sum += std::exp(v - most);
    for (float& v : score_[d][p]) v += mass_[d] - most - std::log(sum);
  }
}
 public:
// Guess tokens behind `anchor`, the token that the main model reads next. parents[i]: the guess before guess i, or -1. The guesses with the
// highest probability of the whole branch come first. Returns how many there are.
// banned: tokens that must not be guessed, at most 6. The repetition penalty of follow() does not help here: with it, fewer guesses are right.
int draft(int anchor, int most, int* tokens, int* parents, std::span<const int> banned) {
  require(draft_file_ != nullptr, "no draft model");
  require(anchor >= 0 && anchor < kVocab, "token out of range");
  require(banned.size() <= 6, "too many banned tokens");      // see kWant
  if (most < 1 || featured_ != position_ || position_ + kCoreTokens > span_) return 0;
  read_context();
  anchor_ = anchor;
  Lane& lane = draft_lane_;
  if (start_h_.empty()) {                                    // the 15 guesses always start with the same values
    std::fill(lane.h.begin(), lane.h.end(), 0.f), std::fill(lane.x.begin(), lane.x.end(), 0.f);
    alignas(64) float row[kDim], normal[kDim];
    row6(table_ + size_t(kControl) * kRow6, row);
    rms_norm(row, draft_[0].norm.data(), kDim, normal);
    for (int t = 1; t < kCoreTokens; t++) spread(row, t, lane.h.data()), spread(normal, t, lane.x.data());
    start_h_ = lane.h, start_x_ = lane.x;
  }
  lane.h = start_h_, lane.x = start_x_;
  alignas(64) float row[kDim], normal[kDim];
  row6(table_ + size_t(anchor) * kRow6, row);
  rms_norm(row, draft_[0].norm.data(), kDim, normal);
  spread(row, 0, lane.h.data()), spread(normal, 0, lane.x.data());
  for (int t = 0; t < kCoreTokens; t++) lane.angles[t] = draft_rotation(position_ + t);
  for (int i = 0; i <= kDraftLayers; i++) {
    PromptRun& run = draft_runs_[i];
    give_inputs(run, lane.h.data(), lane.x.data());
    lane.groups = prompt_npu_.execute<float>(run.shape, run.run);
    if (i < kDraftLayers) draft_attention(draft_[i], run.shape, lane);
  }
#pragma omp parallel for schedule(static)
  for (int t = 1; t < kCoreTokens; t++) {
    alignas(64) float last[kDim];
    gather(lane.groups, kDraftLast, 0, t, last);
    float* x = &lane.y[size_t(t) * kDim];
    rms_norm(last, draft_norm_.data(), kDim, x);
    spread(x, t, lane.x.data());
  }
  for (auto& run : head_runs_) give_inputs(run, lane.h.data(), lane.x.data());
  tops_.resize(size_t(kTokens) * kEights);
  std::fill_n(sum_, kCoreTokens, 0.0);
  const float* groups[kHeadRuns];
  for (int i = 0; i < kHeadRuns; i++) {
    prompt_npu_.start(kFollowHead, head_runs_[i].run, kSets, i);
    if (i > 0) scan(groups[i - 1], i - 1);
    groups[i] = prompt_npu_.wait<float>(kFollowHead, kSets, i);
  }
  scan(groups[kHeadRuns - 1], kHeadRuns - 1);
#pragma omp parallel
  {
#pragma omp for schedule(static, 1)
    for (int d = 0; d < kGuesses; d++) pick_tokens(groups, d, &lane.y[size_t(d + 1) * kDim], banned);
#pragma omp for schedule(static, 1)
    for (int d = 0; d < kGuesses; d++)
      if (choice_[d][0] >= 0 && (d == 0 || choice_[d - 1][0] >= 0)) pick_scores(d, &lane.y[size_t(d + 1) * kDim]);
  }
  for (const auto& list : choice_) require(list[0] >= 0, "the NPU returned invalid logits");
  struct Node {
    float value;
    int depth, choice, parent;
    bool operator<(const Node& other) const { return value < other.value; }
  };
  std::vector<Node> heap;
  const auto grow = [&](int depth, int before, int parent, float value) {
    for (int c = 0; c < kChoices; c++) heap.push_back({value + score_[depth][before][c], depth, c, parent}), std::push_heap(heap.begin(), heap.end());
  };
  grow(0, 0, -1, 0);
  int count = 0;
  while (count < std::min(most, kGuesses)) {
    std::pop_heap(heap.begin(), heap.end());
    const Node node = heap.back();
    heap.pop_back();
    tokens[count] = choice_[node.depth][node.choice], parents[count] = node.parent;
    if (node.depth + 1 < kGuesses) grow(node.depth + 1, node.choice, count, node.value);
    count++;
  }
  return count;
}

 private:
std::unique_ptr<Gguf> draft_file_;
DraftLayer draft_[kDraftLayers];
Rows taps_[kDraftLayers];
PromptRun draft_runs_[kDraftLayers + 1], context_run_, join_runs_[3];
Lane draft_lane_;
std::vector<float> feature_norm_, draft_norm_, selector_, features_, start_h_, start_x_, residuals_;
int late_from_ = 0, late_to_ = 0;                            // residuals_: [32 tokens][layer], from the multiple of 32 before late_from_
const uint8_t *before_ = nullptr, *after_ = nullptr;           // in draft_file_
int known_ = 0, featured_ = 0, anchor_ = 0;                  // known_: positions with keys and values. featured_: positions with features
double sum_[kCoreTokens];
int choice_[kGuesses][kChoices];
float mass_[kGuesses], logit_[kGuesses][kChoices], score_[kGuesses][kChoices][kChoices];
