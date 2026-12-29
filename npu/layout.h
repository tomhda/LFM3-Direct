// Data layout shared by the NPU cores and the host.
#pragma once
#include <stdint.h>

// Two sets of 16 cores compute two tokens that follow each other. The two cores with the same rows receive one stream of 9,216-byte chunks:
//   for each token init (stage, residual) and init (x), then for each stage its weights and, if it has one, a tail chunk.
constexpr int kCores = 16, kChunkBytes = 9216;
constexpr int kSets = 2, kInitChunks = 2 * kSets;

// One stage: optional streamed rounds, then a plain matrix product, then the tail.
struct Stage {
  int32_t op;           // what the tail computes
  int32_t rounds;       // streamed part
  int32_t sub;          // products per round
  int32_t round_chunks; // chunks per product
  int32_t groups;       // plain part: products of 32 rows
  int32_t group_chunks;
  int32_t before;       // tail: 1 if the squared sums are exchanged first
  int32_t blocks;       // tail: blocks of 32 values sent per core
  int32_t gate;         // streamed part returns silu(a) * b as the next x
  int32_t wide;         // plain part reads x from the 7,680 buffer
  int32_t tail;         // 1 if a tail chunk follows; a stage without one is the last of its run
  int32_t stages;       // init only
  int32_t sends = 1;    // blocks of 32 rows that a core sends after each round. 2: the weights have 2 bits and the products 64 rows
  int32_t pad[3];
};
enum { kNothing, kResidual, kShortConv };

constexpr int kInitBody = 1024;                             // first init chunk: residual; the second one starts with x
constexpr int kTailSlot = 64;                               // tail: ring slot of the first token
constexpr int kTailPost = 128, kTailNorm = 1024;            // residual: 128 post norm weights, 2,048 norm weights
constexpr int kTailConv = 1024, kTailState = 1024 + 3584;   // convolution: [7][128] weights, [7][128] states

// x buffers. Sums are -136 * sum(32 inputs).
constexpr int kNarrowX = 256, kNarrowBytes = 256 + 4096;                     // sums[64], x[2048]
constexpr int kWideX = 1024, kWideBytes = 1024 + 15360;                      // sums[240], x[7680]

// One block travels to every core and to the host. 16 of them form one round, in core order.
struct Block {
  float sum;       // sum for the next x, or a squared sum
  float pad[15];
  float wide[32];  // float32 results
  uint16_t x[32];  // bfloat16 results
};
constexpr int kRoundBytes = kCores * sizeof(Block);
static_assert(sizeof(Stage) == 64 && sizeof(Block) == 256);

// Prompt processing (prompt.cc): 32 tokens at once. The two cores of a pair share the weights and take 16 tokens each.
// Every core keeps the values of its own rows only. A group is 32 rows of 16 tokens: [4][8 rows][2][8 tokens] in units of [8 tokens][8 rows].
constexpr int kTokens = 32, kCoreTokens = 16, kUnitFloats = 64;
constexpr int kGroupFloats = 8 * kUnitFloats, kGroupBytes = kGroupFloats * 4;
constexpr int kPartBytes = 16 * 72;          // a group as the sum of two bfp16 numbers: [2][8 tokens][4][8 rows][2]
constexpr int kPieceBytes = 4608;            // the stream of a pair consists of pieces

// 32 rows x 256 columns of a product. The 4-bit values are signed; a value has 8 rows and 8 columns.
struct Piece {
  uint16_t scale[4][8][8];                   // [8 rows][block of 32 columns][row], bfloat16
  uint8_t value[4][8][4][32];                // [8 rows][block of 32 columns][8 columns][8 rows of 8 values]
};
// A run starts with 8 pieces: the residual and x (float32), 4 groups for each core. The first one holds the list of the steps.
constexpr int kInitPieces = 8, kInitGroups = 512;  // offset of the two groups in a piece
struct Steps {
  int8_t one[64], one_exponent[8], exponent[8], pad[48];  // bfp16 numbers for the kernel: the identity, and the exponent of integers
  int32_t count, op[15];
};
// The last four are for the draft model and the values that it needs from this one: see Core in prompt.cc
enum { kStepConvolution, kStepOutput, kStepFeedForward, kStepAttention, kStepTap, kStepMixIn, kStepMixOutput, kStepMixFeedForward };
constexpr int kDraftBlocks = 6144 / 512;     // rounds of the feed-forward products of the draft model
// Pieces after the products of a step
struct ConvolutionTail {                     // one for 32 of the 128 rows of a pair
  float weight[7][32], state[6][32];         // state: the last 6 tokens before the batch, the oldest first
  // For each core and token, the 6 tokens before it: 0 to 5 are those before the 16 tokens of the core, 6 to 21 its own.
  uint8_t before[2][6][16];
};
struct ResidualTail {
  union {
    float post[4][32];                       // the norm of the products
    float base[2][4][32];                    // draft model: x = (base[0] + c0) * x + (base[1] + c1) * x of the token before.
  };                                         // c0 and c1 come from a product, one value for 16 rows
  float norm[4][32];                         // the next norm
};
static_assert(sizeof(Piece) == kPieceBytes && sizeof(Steps) == 192);

// Prefill (prefill.cc): 128 tokens at once, only products and attention. Its streams consist of pieces of the same size.
struct Plan {                                // the first piece of a step
  int32_t op, passes;                        // a pass: 1,024 rows, or 64 tokens of the attention
  int32_t blocks;                            // products: of 512 columns
  int32_t keys, first, window;               // attention: pieces of 32 keys; position of the first key minus that of the first token; 0: no window
  int32_t split;                             // products: 1: the two pairs of a column take different pieces of their stream
};
enum { kPlanRows, kPlanGated, kPlanAttention };
struct ColumnPiece {                         // 32 rows x 256 columns: 16 rows after the other 16, ordered by columns
  uint16_t scale[2][8][2][8];                // [16 rows][block of 32 columns][8 rows][row], bfloat16
  uint8_t value[2][32][2][8][4];             // [16 rows][8 columns][8 rows][column][8 rows], 4 bits with sign
};
constexpr int kResultBytes = 2304;           // a core returns 32 rows of 32 tokens, padded, or x of 32 columns and 64 tokens
static_assert(sizeof(ColumnPiece) == kPieceBytes);
