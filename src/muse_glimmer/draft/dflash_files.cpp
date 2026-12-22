// Own work (MIT); see dflash_files.hpp for the specification followed.
#include "dflash_files.hpp"

#include <cmath>
#include <set>
#include <sstream>
#include <variant>

namespace muse_glimmer {
namespace {
namespace core = gufo::core;
using core::GgmlType;

struct Failure {
  std::string message;
};

[[noreturn]] void Fail(const std::string& message) {
  throw Failure{message};
}

std::uint32_t RequireU32(const core::GgufReader& reader,
                         const std::string& key) {
  const auto value = reader.GetMetadataUint32(key);
  if (!value)
    Fail("missing or mistyped metadata key '" + key + "'");
  return *value;
}

float RequireF32(const core::GgufReader& reader, const std::string& key) {
  const auto value = reader.GetMetadataFloat32(key);
  if (!value)
    Fail("missing or mistyped metadata key '" + key + "'");
  return *value;
}

// An integer array of any signedness (INT32 arrays arrive signed, BOOL arrays
// unsigned or signed, depending on the writer).
std::vector<std::int64_t> IntegerArray(const core::GgufReader& reader,
                                       const std::string& key) {
  const auto* meta = reader.FindMetadata(key);
  if (!meta)
    Fail("missing metadata key '" + key + "'");
  std::vector<std::int64_t> out;
  if (const auto* s = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    out = *s;
  } else if (const auto* u =
                 std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    for (const auto v : *u)
      out.push_back(static_cast<std::int64_t>(v));
  } else {
    Fail("metadata key '" + key + "' is not an integer array");
  }
  return out;
}

template<typename T>
void Expect(const std::string& key, T got, T want) {
  if (got != want) {
    std::ostringstream message;
    message << key << " is " << got << ", expected " << want;
    Fail(message.str());
  }
}

// Keys that would change the graph this package implements. The released file
// has none of them; a file that does is a different drafter.
void RefuseVariants(const core::GgufReader& reader, std::uint32_t head_dim) {
  static const char* const kAbsent[] = {
      "dflash.attention.scale",         "dflash.attention.value_scale",
      "dflash.embedding_scale",         "dflash.logit_scale",
      "dflash.final_logit_softcapping", "dflash.rope.dimension_sections",
      "dflash.hyper_connection.count",  "lilicorr.hidden_size",
      "lilicorr.candidate_topk",        "dflash.attention.q_lora_rank"};
  for (const char* key : kAbsent)
    if (reader.FindMetadata(key))
      Fail(std::string("unsupported DFlash variant: key '") + key +
           "' is present");
  if (const auto causal = reader.GetMetadataBool("dflash.attention.causal");
      causal && *causal)
    Fail("unsupported DFlash variant: dflash.attention.causal is true");
  if (const auto anchor = reader.GetMetadataBool("dflash.sample_from_anchor");
      anchor && !*anchor)
    Fail("unsupported DFlash variant: dflash.sample_from_anchor is false");
  if (const auto act = reader.GetMetadataString("dflash.hidden_activation");
      act && *act != "silu")
    Fail("unsupported DFlash variant: hidden activation '" + std::string(*act) +
         "'");
  if (const auto rot = reader.GetMetadataUint32("dflash.rope.dimension_count");
      rot && *rot != head_dim)
    Fail("unsupported DFlash variant: partial rotary dimension");
}

DflashConfig ReadConfig(const core::GgufReader& reader) {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "dflash")
    Fail("general.architecture is not 'dflash'");
  DflashConfig c;
  c.blocks = RequireU32(reader, "dflash.block_count");
  c.hidden = RequireU32(reader, "dflash.embedding_length");
  c.ffn = RequireU32(reader, "dflash.feed_forward_length");
  c.heads = RequireU32(reader, "dflash.attention.head_count");
  c.kv_heads = RequireU32(reader, "dflash.attention.head_count_kv");
  const auto key_length = RequireU32(reader, "dflash.attention.key_length");
  const auto value_length = RequireU32(reader, "dflash.attention.value_length");
  if (key_length != value_length)
    Fail("key_length differs from value_length");
  c.head_dim = key_length;
  c.rope_base = RequireF32(reader, "dflash.rope.freq_base");
  c.rms_eps = RequireF32(reader, "dflash.attention.layer_norm_rms_epsilon");
  c.block_size = RequireU32(reader, "dflash.block_size");
  c.sliding_window = RequireU32(reader, "dflash.attention.sliding_window");
  c.mask_token_id = RequireU32(reader, "tokenizer.ggml.mask_token_id");
  c.target_layers.clear();
  for (const auto v : IntegerArray(reader, "dflash.target_layers")) {
    if (v < 1)
      Fail(
          "dflash.target_layers holds a value below 1 (layer-input numbering)");
    c.target_layers.push_back(static_cast<std::uint32_t>(v));
  }
  const auto pattern =
      IntegerArray(reader, "dflash.attention.sliding_window_pattern");
  if (pattern.size() != c.blocks)
    Fail("sliding_window_pattern does not have one entry per block");
  for (const auto v : pattern)
    if (v == 0)
      Fail("a block without a sliding window is not supported");
  if (reader.FindMetadata("dflash.conv_kernel_size") ||
      reader.FindMetadata("dflash.conv_group_size") ||
      reader.FindMetadata("dflash.selector_rank") ||
      reader.FindMetadata("dflash.selector_top_k")) {
    c.dflash2 = true;
    const auto check = [&](const char* key, std::size_t value) {
      Expect<std::size_t>(key, RequireU32(reader, key), value);
    };
    check("dflash.conv_kernel_size", c.kTaps);
    check("dflash.conv_group_size", c.kGroup);
    check("dflash.selector_rank", c.kRank);
    check("dflash.selector_top_k", c.kTopK);
  }
  c.tensor_count = static_cast<std::size_t>(reader.GetTensorCount());
  RefuseVariants(reader, c.head_dim);
  return c;
}

void CheckConfig(const DflashConfig& got, const DflashConfig& want) {
  Expect<std::uint32_t>("dflash.block_count", got.blocks, want.blocks);
  Expect<std::uint32_t>("dflash.embedding_length", got.hidden, want.hidden);
  Expect<std::uint32_t>("dflash.feed_forward_length", got.ffn, want.ffn);
  Expect<std::uint32_t>("dflash.attention.head_count", got.heads, want.heads);
  Expect<std::uint32_t>("dflash.attention.head_count_kv", got.kv_heads,
                        want.kv_heads);
  Expect<std::uint32_t>("dflash.attention.key_length", got.head_dim,
                        want.head_dim);
  Expect<float>("dflash.rope.freq_base", got.rope_base, want.rope_base);
  Expect<float>("dflash.attention.layer_norm_rms_epsilon", got.rms_eps,
                want.rms_eps);
  Expect<std::uint32_t>("dflash.block_size", got.block_size, want.block_size);
  Expect<std::uint32_t>("dflash.attention.sliding_window", got.sliding_window,
                        want.sliding_window);
  Expect<std::uint32_t>("tokenizer.ggml.mask_token_id", got.mask_token_id,
                        want.mask_token_id);
  if (got.target_layers != want.target_layers)
    Fail("dflash.target_layers differ from the expected layer inputs");
  Expect<bool>("dflash2", got.dflash2, want.dflash2);
  Expect<std::size_t>("tensor count", got.tensor_count, want.tensor_count);
  // Consistency of the values themselves (they hold for any expectation).
  if (got.heads == 0 || got.kv_heads == 0 || got.heads % got.kv_heads != 0)
    Fail("head_count is not a multiple of head_count_kv");
  if (got.head_dim == 0 || got.head_dim % 2 != 0)
    Fail("head dimension must be even (NEOX rotary pairs)");
  if (got.block_size < 2)
    Fail("block_size below 2");
  if (got.target_layers.empty())
    Fail("no target layers");
  for (std::size_t i = 1; i < got.target_layers.size(); ++i)
    if (got.target_layers[i] <= got.target_layers[i - 1])
      Fail("target layers are not strictly increasing");
  if (got.hidden % 256 != 0 || got.ffn % 256 != 0 ||
      got.feature_width() % 256 != 0 || got.q_width() % 256 != 0)
    Fail("a contraction width is not a multiple of 256 (K-quant rows)");
}

// Unsloth's DFlash-2 Q8_0 export pads every rank to four. Never accept
// additional non-singleton dimensions, even for an equal element count.
template<class Dims>
bool HasRank(const Dims& dims, std::size_t rank, bool padded) {
  if (dims.size() == rank)
    return true;
  if (!padded || dims.size() != 4)
    return false;
  for (auto i = rank; i < dims.size(); ++i)
    if (dims[i] != 1)
      return false;
  return true;
}

// `quant` is the graph's quantized storage type (Q8_0 or Q4_0 in the
// DFlash-2 quantized graphs); GgmlType::kF32 marks a graph whose matrices
// are the K-quant formats instead.
DflashTensor BindTensor(const core::GgufReader& reader, const std::string& name,
                        std::uint64_t in, std::uint64_t out, bool is_matrix,
                        GgmlType quant, std::set<std::string>* seen) {
  const auto* info = reader.FindTensor(name);
  if (!info)
    Fail("missing tensor '" + name + "'");
  if (!seen->insert(name).second)
    Fail("tensor '" + name + "' is listed twice");
  const auto dims = info->dimensions;
  const bool quantized = quant != GgmlType::kF32;
  const bool shape_ok = HasRank(dims, is_matrix ? 2 : 1, quantized) &&
                        dims[0] == in &&
                        (!is_matrix || dims[1] == out);
  if (!shape_ok) {
    std::ostringstream message;
    message << "tensor '" << name << "' has shape [";
    for (std::size_t i = 0; i < dims.size(); ++i)
      message << (i ? ", " : "") << dims[i];
    message << "], expected [" << in;
    if (is_matrix)
      message << ", " << out;
    message << "]";
    Fail(message.str());
  }
  const bool matrix_type =
      quantized
          ? info->type == quant
          : info->type == GgmlType::kQ4_K || info->type == GgmlType::kQ6_K;
  if (is_matrix ? !matrix_type : info->type != GgmlType::kF32)
    Fail("tensor '" + name + "' has type " +
         std::string(core::ToString(info->type)) +
         (is_matrix
              ? (quantized ? ", expected " + std::string(core::ToString(quant))
                           : ", expected Q4_K or Q6_K")
              : ", expected F32"));
  if (!info->sized || info->data == nullptr)
    Fail("tensor '" + name + "' has no readable data");
  const std::size_t expected_bytes =
      is_matrix ? core::QuantizedRowBytes(info->type, in) * out : in * 4;
  if (expected_bytes == 0 || info->size_bytes != expected_bytes)
    Fail("tensor '" + name + "' has an unexpected byte size");
  DflashTensor tensor;
  tensor.type = info->type;
  tensor.in = in;
  tensor.out = is_matrix ? out : 1;
  tensor.data = info->data;
  tensor.bytes = info->size_bytes;
  return tensor;
}

}  // namespace

std::vector<std::uint32_t> DflashConfig::TapLayers() const {
  std::vector<std::uint32_t> layers;
  for (const auto id : target_layers)
    layers.push_back(id - 1);
  return layers;
}

std::unique_ptr<DflashFiles> DflashFiles::Open(
    const std::filesystem::path& file, std::string* error) {
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(file, &open_error);
  if (!reader) {
    if (error)
      *error = "cannot read the DFlash file: " + open_error;
    return nullptr;
  }
  DflashConfig expected;
  if (reader->FindMetadata("dflash.selector_rank")) {
    expected.dflash2 = true;
    expected.tensor_count = 81;
  }
  return Bind(std::move(reader), expected, error);
}

std::unique_ptr<DflashFiles> DflashFiles::OpenWithExpectation(
    const std::filesystem::path& file, const DflashConfig& expected,
    std::string* error) {
  std::string open_error;
  auto reader = core::GgufReader::OpenFile(file, &open_error);
  if (!reader) {
    if (error)
      *error = "cannot read the DFlash file: " + open_error;
    return nullptr;
  }
  return Bind(std::move(reader), expected, error);
}

std::unique_ptr<DflashFiles> DflashFiles::Bind(
    std::unique_ptr<core::GgufReader> reader, const DflashConfig& expected,
    std::string* error) {
  try {
    if (!reader)
      Fail("no reader");
    std::unique_ptr<DflashFiles> files(new DflashFiles());
    files->config_ = ReadConfig(*reader);
    const auto& c = files->config_;
    CheckConfig(c, expected);

    std::set<std::string> seen;
    const std::uint64_t h = c.hidden;
    // The quantized variants (Q8_0 and Q4_0) are confined to the DFlash-2
    // graph. Their 49 matrices include both selector codebooks and all
    // convolution projections; both exports pad every rank to four.
    const auto* fc = reader->FindTensor("fc.weight");
    const bool quantized =
        c.dflash2 && fc &&
        (fc->type == GgmlType::kQ8_0 || fc->type == GgmlType::kQ4_0);
    const auto quant = quantized ? fc->type : GgmlType::kF32;
    const auto extra = [&](const std::string& name, std::size_t in,
                           std::size_t out, bool base = false) {
      const auto* t = reader->FindTensor(name);
      const auto type =
          base ? GgmlType::kF32 : (quantized ? quant : GgmlType::kBF16);
      const auto bytes = !base && quantized
                             ? core::QuantizedRowBytes(type, in) * out
                             : in * out * (base ? 4 : 2);
      if (!t || !seen.insert(name).second || t->type != type || !t->sized ||
          !t->data || t->size_bytes != bytes ||
          !HasRank(t->dimensions, base ? 3U : 2U, quantized) ||
          t->dimensions[0] != in ||
          t->dimensions[1] != (base ? c.kTaps : out) ||
          (base && t->dimensions[2] != 2))
        Fail("missing or invalid DFlash-2 tensor '" + name + "'");
      return DflashTensor{type, in, out, t->data, bytes};
    };
    if (c.dflash2) {
      files->predecessor_ =
          extra("selector_predecessor.weight", c.kRank, c.kVocab);
      files->successor_ = extra("selector_successor.weight", c.kRank, c.kVocab);
      files->selector_hidden_ = extra("selector_hidden.weight", h, c.kRank);
    }
    files->fc_ =
        BindTensor(*reader, "fc.weight", c.feature_width(), h, true, quant,
                   &seen);
    files->enc_output_norm_ =
        BindTensor(*reader, "enc.output_norm.weight", h, 1, false, quant,
                   &seen);
    files->output_norm_ =
        BindTensor(*reader, "output_norm.weight", h, 1, false, quant, &seen);
    for (std::uint32_t b = 0; b < c.blocks; ++b) {
      const std::string p = "blk." + std::to_string(b) + ".";
      DflashBlock block;
      if (c.dflash2) {
        block.attn_conv_base =
            extra(p + "attn_conv_base", h, 2 * c.kTaps, true);
        block.ffn_conv_base = extra(p + "ffn_conv_base", h, 2 * c.kTaps, true);
        block.attn_conv_proj =
            extra(p + "attn_conv_proj.weight", h, c.dynamic_width());
        block.ffn_conv_proj =
            extra(p + "ffn_conv_proj.weight", h, c.dynamic_width());
      }
      block.attn_norm =
          BindTensor(*reader, p + "attn_norm.weight", h, 1, false, quant,
                     &seen);
      block.attn_q = BindTensor(*reader, p + "attn_q.weight", h, c.q_width(),
                                true, quant, &seen);
      block.attn_k = BindTensor(*reader, p + "attn_k.weight", h, c.kv_width(),
                                true, quant, &seen);
      block.attn_v = BindTensor(*reader, p + "attn_v.weight", h, c.kv_width(),
                                true, quant, &seen);
      block.attn_output = BindTensor(*reader, p + "attn_output.weight",
                                     c.q_width(), h, true, quant, &seen);
      block.attn_q_norm = BindTensor(*reader, p + "attn_q_norm.weight",
                                     c.head_dim, 1, false, quant, &seen);
      block.attn_k_norm = BindTensor(*reader, p + "attn_k_norm.weight",
                                     c.head_dim, 1, false, quant, &seen);
      block.ffn_norm =
          BindTensor(*reader, p + "ffn_norm.weight", h, 1, false, quant, &seen);
      block.ffn_gate =
          BindTensor(*reader, p + "ffn_gate.weight", h, c.ffn, true, quant,
                     &seen);
      block.ffn_up =
          BindTensor(*reader, p + "ffn_up.weight", h, c.ffn, true, quant,
                     &seen);
      block.ffn_down =
          BindTensor(*reader, p + "ffn_down.weight", c.ffn, h, true, quant,
                     &seen);
      files->blocks_.push_back(block);
    }
    // Nothing may be left over: a stray tensor is a different file.
    std::size_t total = 0;
    for (const auto& tensor : reader->GetTensors()) {
      if (!seen.count(std::string(tensor.name)))
        Fail("unexpected tensor '" + std::string(tensor.name) + "'");
      total += tensor.size_bytes;
    }
    files->tensor_bytes_ = total;
    files->reader_ = std::move(reader);
    return files;
  } catch (const Failure& failure) {
    if (error)
      *error = "DFlash drafter file: " + failure.message;
    return nullptr;
  }
}

}  // namespace muse_glimmer
