// The Muse-Glimmer GGUF container contract: metadata keys, tensor storage
// types and the graph constants llama.cpp's muse-glimmer model fixes in code.
// Own work (MIT). HIP-free; CPU-tested by muse_glimmer.gguf_files.
//
// Accepted values come from the header of unsloth/Muse-Glimmer-30B-GGUF @
// faa5b025c584459c13febfa5c59883516710ae39 Muse-Glimmer-30B-UD-Q4_K_XL.gguf
// and from llama.cpp b11719 (5aeac37a3) src/models/muse-glimmer.cpp
// (docs/MODEL-CONTRACTS.md, "GGUF graph").
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace muse_glimmer {

inline constexpr std::string_view kGgufArchitecture = "muse-glimmer";

// Storage types this engine computes on, with their ggml type codes. Every
// matrix is one of the four block formats; vectors (norm weights) are F32.
enum class QuantType : std::uint32_t {
  kF32 = 0,
  // The DFlash-2 Q4_0 drafter graph stores its 49 matrices this way; the
  // target models never do (gguf/hip/gguf_ops.hip refuses it there).
  kQ4_0 = 2,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
};

std::string_view QuantTypeName(QuantType type);
// True for the codes above; false for every other ggml type (refused).
bool IsAcceptedType(std::uint32_t ggml_type);
// The block formats the K-quant kernels take (everything but F32).
bool IsBlockType(QuantType type);
// Elements per block (1 for F32) and bytes per block (4 for F32).
std::size_t BlockElements(QuantType type);
std::size_t BlockBytes(QuantType type);
// Bytes of one row of `elements` values; 0 when not a whole number of blocks.
std::uint64_t RowBytes(QuantType type, std::uint64_t elements);

struct GgufTextConfig {
  std::size_t layers = 52;
  std::size_t hidden = 6656;
  std::size_t mlp = 19968;
  std::size_t heads = 32;
  std::size_t kv_heads = 2;
  std::size_t head_dim = 128;
  std::size_t vocab = 202048;
  std::size_t window = 2048;
  std::size_t train_context = 131072;
  float rms_eps = 1e-5F;  // attention.layer_norm_rms_epsilon
  // Not a GGUF key: llama.cpp's muse-glimmer graph fixes the post-attention
  // and post-FFN norm epsilon in code (muse-glimmer.cpp:63).
  float post_norm_eps = 1e-8F;
  float logit_scale = 0.19611613F;
  float softcap = 20.0F;  // 0 = no soft-cap (llama.cpp's optional key)
  float rope_theta = 500000.0F;
  float rope_theta_swa = 500000.0F;  // rope.freq_base_swa, else rope_theta
  // Per layer: sliding-window attention with RoPE (true) or full attention
  // with no position embedding (false). From sliding_window_pattern: a
  // scalar n marks layers with l % n < n - 1, an array lists every layer.
  std::vector<bool> sliding;
  std::int32_t bos = 200000;
  std::int32_t eos = 200001;
  std::int32_t eot = 200008;
  std::int32_t pad = 200018;
  bool add_bos = true;

  std::size_t q_width() const { return heads * head_dim; }
  std::size_t kv_width() const { return kv_heads * head_dim; }
  bool Sliding(std::size_t layer) const { return sliding.at(layer); }
  // RoPE runs on the sliding layers only (muse-glimmer.cpp:87-88).
  bool UsesRope(std::size_t layer) const { return Sliding(layer); }
  float RopeTheta(std::size_t layer) const {
    return Sliding(layer) ? rope_theta_swa : rope_theta;
  }
};

// Reads and validates every metadata key of a muse-glimmer GGUF. Throws
// std::invalid_argument naming the key for a missing key, a wrong type, an
// inconsistent value, or an unknown `muse-glimmer.*` key (a new key may mean
// a new graph). Keys under general.*, tokenizer.* and quantize.* that the
// graph does not read are accepted. A split file set is refused.
GgufTextConfig ParseGgufConfig(const gufo::core::GgufReader& reader);

// Throws std::invalid_argument unless `config` has the dimensions and
// constants of Muse-Glimmer-30B (plan section 0). Test models skip this.
void RequireOfficialConfig(const GgufTextConfig& config);

}  // namespace muse_glimmer
