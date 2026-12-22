// Own work (MIT); see gguf_config.hpp.
#include "muse_glimmer/gguf/gguf_config.hpp"

#include <cmath>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>

#include "muse_glimmer/gguf/components.hpp"

namespace muse_glimmer {
namespace {

using gufo::core::GgufMetadataValue;
using gufo::core::GgufReader;

[[noreturn]] void Fail(const std::string& message) {
  throw std::invalid_argument("Muse-Glimmer GGUF: " + message);
}

std::string Prefixed(std::string_view key) {
  return std::string(kGgufArchitecture) + "." + std::string(key);
}

// The keys of the KV section, read from the header bytes. Gufo's reader has
// no key iterator; this walk only skips values and checks bounds.
class KeyWalker {
public:
  explicit KeyWalker(std::span<const std::byte> image) : image_(image) {}

  std::vector<std::string> Keys() {
    Need(24);
    if (std::memcmp(image_.data(), "GGUF", 4) != 0)
      Fail("not a GGUF file (magic)");
    position_ = 8;  // magic, version
    (void)U64();    // tensor count
    const auto count = U64();
    if (count > 1U << 20)
      Fail("implausible metadata count " + std::to_string(count));
    std::vector<std::string> keys;
    keys.reserve(count);
    for (std::uint64_t i = 0; i < count; ++i) {
      keys.push_back(String());
      SkipValue(U32(), 0);
    }
    return keys;
  }

private:
  void Need(std::uint64_t bytes) const {
    if (bytes > image_.size() || position_ > image_.size() - bytes)
      Fail("metadata runs past the end of the file");
  }
  std::uint64_t Read(std::size_t width) {
    Need(width);
    std::uint64_t value = 0;
    std::memcpy(&value, image_.data() + position_, width);  // little endian
    position_ += width;
    return value;
  }
  std::uint32_t U32() { return static_cast<std::uint32_t>(Read(4)); }
  std::uint64_t U64() { return Read(8); }
  std::string String() {
    const auto length = U64();
    Need(length);
    std::string text(reinterpret_cast<const char*>(image_.data() + position_),
                     static_cast<std::size_t>(length));
    position_ += length;
    return text;
  }
  void SkipValue(std::uint32_t type, int depth) {
    static constexpr std::size_t kWidth[] = {1, 1, 2, 2, 4, 4, 4,
                                             1, 0, 0, 8, 8, 8};
    if (type == 8) {  // string
      const auto length = U64();
      Need(length);
      position_ += length;
      return;
    }
    if (type == 9) {  // array
      if (depth > 0)
        Fail("nested metadata arrays are not supported");
      const auto element = U32();
      const auto count = U64();
      if (element == 8 || element == 9) {
        for (std::uint64_t i = 0; i < count; ++i)
          SkipValue(element, depth + 1);
        return;
      }
      if (element >= sizeof(kWidth) / sizeof(kWidth[0]) || !kWidth[element])
        Fail("unknown metadata array type " + std::to_string(element));
      if (count > image_.size() / kWidth[element])
        Fail("metadata array runs past the end of the file");
      Need(count * kWidth[element]);
      position_ += count * kWidth[element];
      return;
    }
    if (type >= sizeof(kWidth) / sizeof(kWidth[0]) || !kWidth[type])
      Fail("unknown metadata type " + std::to_string(type));
    Need(kWidth[type]);
    position_ += kWidth[type];
  }

  std::span<const std::byte> image_;
  std::uint64_t position_ = 0;
};

const GgufMetadataValue* Find(const GgufReader& reader, std::string_view key) {
  return reader.FindMetadata(key);
}

std::optional<std::uint64_t> Unsigned(const GgufReader& reader,
                                      std::string_view key) {
  const auto* value = Find(reader, key);
  if (!value)
    return std::nullopt;
  if (const auto* u = std::get_if<std::uint64_t>(&value->value))
    return *u;
  if (const auto* s = std::get_if<std::int64_t>(&value->value); s && *s >= 0)
    return static_cast<std::uint64_t>(*s);
  Fail(std::string(key) + " is not a non-negative integer");
}

std::uint64_t RequireUnsigned(const GgufReader& reader, std::string_view key,
                              std::uint64_t minimum = 1,
                              std::uint64_t maximum = 1U << 30) {
  const auto value = Unsigned(reader, key);
  if (!value)
    Fail("missing key " + std::string(key));
  if (*value < minimum || *value > maximum)
    Fail(std::string(key) + " = " + std::to_string(*value) +
         " is out of range");
  return *value;
}

std::optional<double> Float(const GgufReader& reader, std::string_view key) {
  const auto* value = Find(reader, key);
  if (!value)
    return std::nullopt;
  if (const auto* d = std::get_if<double>(&value->value))
    return *d;
  Fail(std::string(key) + " is not a float");
}

float RequireFloat(const GgufReader& reader, std::string_view key) {
  const auto value = Float(reader, key);
  if (!value)
    Fail("missing key " + std::string(key));
  if (!std::isfinite(*value))
    Fail(std::string(key) + " is not finite");
  return static_cast<float>(*value);
}

std::optional<std::string> Text(const GgufReader& reader,
                                std::string_view key) {
  const auto* value = Find(reader, key);
  if (!value)
    return std::nullopt;
  if (const auto* s = std::get_if<std::string_view>(&value->value))
    return std::string(*s);
  Fail(std::string(key) + " is not a string");
}

std::optional<bool> Bool(const GgufReader& reader, std::string_view key) {
  const auto* value = Find(reader, key);
  if (!value)
    return std::nullopt;
  if (const auto* b = std::get_if<bool>(&value->value))
    return *b;
  Fail(std::string(key) + " is not a bool");
}

std::size_t ArrayLength(const GgufReader& reader, std::string_view key) {
  const auto* value = Find(reader, key);
  if (!value)
    Fail("missing key " + std::string(key));
  return std::visit(
      [&](const auto& v) -> std::size_t {
        using T = std::decay_t<decltype(v)>;
        if constexpr (requires { v.size(); } &&
                      !std::is_same_v<T, std::string_view>)
          return v.size();
        else
          Fail(std::string(key) + " is not an array");
      },
      value->value);
}

// sliding_window_pattern: a scalar n (layers with l % n < n - 1 slide, as
// llama.cpp's set_swa_pattern without dense_first; llama-hparams.cpp:14-15)
// or one bool per layer (what the b11719 converter writes;
// conversion/muse_glimmer.py:51 and llama-model.cpp:3906).
std::vector<bool> SlidingPattern(const GgufReader& reader, std::size_t layers) {
  const auto key = Prefixed("attention.sliding_window_pattern");
  std::vector<bool> sliding(layers);
  const auto* value = Find(reader, key);
  std::uint64_t n = 4;  // llama_model_muse_glimmer::load_arch_hparams default
  if (value) {
    if (const auto* u = std::get_if<std::uint64_t>(&value->value)) {
      n = *u;
    } else if (const auto* a =
                   std::get_if<std::vector<std::uint64_t>>(&value->value)) {
      if (a->size() != layers)
        Fail(key + " has " + std::to_string(a->size()) + " entries for " +
             std::to_string(layers) + " layers");
      for (std::size_t l = 0; l < layers; ++l) {
        if ((*a)[l] > 1)
          Fail(key + " entry " + std::to_string(l) + " is not a bool");
        sliding[l] = (*a)[l] != 0;
      }
      return sliding;
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&value->value)) {
      if (s->size() != layers)
        Fail(key + " has " + std::to_string(s->size()) + " entries for " +
             std::to_string(layers) + " layers");
      for (std::size_t l = 0; l < layers; ++l) {
        if ((*s)[l] != 0 && (*s)[l] != 1)
          Fail(key + " entry " + std::to_string(l) + " is not a bool");
        sliding[l] = (*s)[l] != 0;
      }
      return sliding;
    } else {
      Fail(key + " is neither an integer nor a bool array");
    }
  }
  if (n > layers)
    Fail(key + " = " + std::to_string(n) + " exceeds the layer count");
  for (std::size_t l = 0; l < layers; ++l)
    sliding[l] = n == 0 || (l % n < n - 1);
  return sliding;
}

bool StartsWith(std::string_view text, std::string_view prefix) {
  return text.substr(0, prefix.size()) == prefix;
}

// Keys llama.cpp's muse-glimmer loader reads (llama_model_base plus
// muse-glimmer.cpp:3-19). Anything else under "muse-glimmer." is refused.
constexpr std::string_view kModelKeys[] = {
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "vocab_size",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.layer_norm_rms_epsilon",
    "attention.sliding_window",
    "attention.sliding_window_pattern",
    "rope.freq_base",
    "rope.freq_base_swa",
    "rope.dimension_count",
    "final_logit_softcapping",
    "logit_scale",
};

bool Near(float value, double expected, double relative) {
  return std::fabs(static_cast<double>(value) - expected) <=
         relative * std::fabs(expected);
}

}  // namespace

std::string_view QuantTypeName(QuantType type) {
  switch (type) {
    case QuantType::kF32:
      return "F32";
    case QuantType::kQ4_0:
      return "Q4_0";
    case QuantType::kQ8_0:
      return "Q8_0";
    case QuantType::kQ4_K:
      return "Q4_K";
    case QuantType::kQ5_K:
      return "Q5_K";
    case QuantType::kQ6_K:
      return "Q6_K";
  }
  return "unknown";
}

bool IsAcceptedType(std::uint32_t ggml_type) {
  switch (static_cast<QuantType>(ggml_type)) {
    case QuantType::kF32:
    case QuantType::kQ4_0:
    case QuantType::kQ8_0:
    case QuantType::kQ4_K:
    case QuantType::kQ5_K:
    case QuantType::kQ6_K:
      return true;
  }
  return false;
}

bool IsBlockType(QuantType type) {
  return type != QuantType::kF32;
}

std::size_t BlockElements(QuantType type) {
  switch (type) {
    case QuantType::kF32:
      return 1;
    case QuantType::kQ4_0:
    case QuantType::kQ8_0:
      return 32;
    case QuantType::kQ4_K:
    case QuantType::kQ5_K:
    case QuantType::kQ6_K:
      return 256;
  }
  return 0;
}

std::size_t BlockBytes(QuantType type) {
  switch (type) {
    case QuantType::kF32:
      return 4;
    case QuantType::kQ4_0:
      // sizeof(__half) + 16 packed nibbles: the binary16 scale and the
      // sixteen bytes holding two four-bit codes each.
      return 18;
    case QuantType::kQ8_0:
      return 34;
    case QuantType::kQ4_K:
      return 144;
    case QuantType::kQ5_K:
      return 176;
    case QuantType::kQ6_K:
      return 210;
  }
  return 0;
}

std::uint64_t RowBytes(QuantType type, std::uint64_t elements) {
  const auto block = BlockElements(type);
  if (!block || elements % block)
    return 0;
  return elements / block * BlockBytes(type);
}

GgufTextConfig ParseGgufConfig(const GgufReader& reader) {
  if (reader.GetMappedRegions().size() != 1 || !reader.GetData())
    Fail("split GGUF file sets are not supported; give the single file");
  const auto architecture = Text(reader, "general.architecture");
  if (!architecture)
    Fail("missing key general.architecture");
  if (*architecture != kGgufArchitecture)
    Fail("general.architecture is '" + *architecture + "', expected '" +
         std::string(kGgufArchitecture) + "'");

  // Every key present must be one this extension knows or one that cannot
  // change the graph.
  KeyWalker walker(std::span(static_cast<const std::byte*>(reader.GetData()),
                             reader.GetSize()));
  for (const auto& key : walker.Keys()) {
    if (StartsWith(key, "general.") || StartsWith(key, "tokenizer.") ||
        StartsWith(key, "quantize.") || StartsWith(key, "atomic."))
      continue;
    if (StartsWith(key, std::string(kGgufArchitecture) + ".")) {
      const auto rest =
          std::string_view(key).substr(kGgufArchitecture.size() + 1);
      bool known = false;
      for (const auto k : kModelKeys)
        known = known || k == rest;
      if (!known)
        Fail("unknown key " + key + " (a new key may mean a new graph)");
      continue;
    }
    Fail("unexpected key " + key);
  }

  if (const auto version = Unsigned(reader, "general.quantization_version");
      version && *version != 2)
    Fail("general.quantization_version " + std::to_string(*version) +
         " is not 2");
  if (const auto type = Text(reader, "general.type"); type && *type != "model")
    Fail("general.type is '" + *type + "', expected 'model'");

  GgufTextConfig c;
  c.layers = RequireUnsigned(reader, Prefixed("block_count"), 1, 1024);
  c.train_context = RequireUnsigned(reader, Prefixed("context_length"));
  c.hidden = RequireUnsigned(reader, Prefixed("embedding_length"));
  c.mlp = RequireUnsigned(reader, Prefixed("feed_forward_length"));
  c.heads = RequireUnsigned(reader, Prefixed("attention.head_count"), 1, 1024);
  c.kv_heads =
      RequireUnsigned(reader, Prefixed("attention.head_count_kv"), 1, 1024);
  c.head_dim =
      RequireUnsigned(reader, Prefixed("attention.key_length"), 2, 1024);
  if (RequireUnsigned(reader, Prefixed("attention.value_length"), 2, 1024) !=
      c.head_dim)
    Fail("attention.value_length differs from attention.key_length");
  if (c.head_dim % 2)
    Fail("attention.key_length must be even (RoPE pairs)");
  if (c.heads % c.kv_heads)
    Fail("attention.head_count is not a multiple of head_count_kv");
  if (const auto rot = Unsigned(reader, Prefixed("rope.dimension_count"));
      rot && *rot != c.head_dim)
    Fail("rope.dimension_count " + std::to_string(*rot) +
         " differs from the head size (partial RoPE is not implemented)");
  c.rms_eps =
      RequireFloat(reader, Prefixed("attention.layer_norm_rms_epsilon"));
  if (!(c.rms_eps > 0.0F && c.rms_eps < 1e-2F))
    Fail("attention.layer_norm_rms_epsilon out of range");
  c.window = RequireUnsigned(reader, Prefixed("attention.sliding_window"));
  c.rope_theta = RequireFloat(reader, Prefixed("rope.freq_base"));
  c.rope_theta_swa = c.rope_theta;
  if (const auto swa = Float(reader, Prefixed("rope.freq_base_swa")))
    c.rope_theta_swa = static_cast<float>(*swa);
  if (!(c.rope_theta > 1.0F) || !(c.rope_theta_swa > 1.0F))
    Fail("rope.freq_base out of range");
  c.logit_scale = RequireFloat(reader, Prefixed("logit_scale"));
  c.softcap = 0.0F;
  if (const auto cap = Float(reader, Prefixed("final_logit_softcapping")))
    c.softcap = static_cast<float>(*cap);
  if (c.softcap < 0.0F)
    Fail("final_logit_softcapping is negative");
  c.sliding = SlidingPattern(reader, c.layers);

  // Tokenizer: the vocabulary size and the special ids the session uses.
  const auto model = Text(reader, "tokenizer.ggml.model");
  if (!model || *model != "gpt2")
    Fail("tokenizer.ggml.model must be 'gpt2'");
  c.vocab = ArrayLength(reader, "tokenizer.ggml.tokens");
  if (c.vocab == 0)
    Fail("tokenizer.ggml.tokens is empty");
  if (Find(reader, "tokenizer.ggml.token_type") &&
      ArrayLength(reader, "tokenizer.ggml.token_type") != c.vocab)
    Fail("tokenizer.ggml.token_type length differs from the vocabulary");
  if (const auto v = Unsigned(reader, Prefixed("vocab_size"));
      v && *v != c.vocab)
    Fail("vocab_size differs from tokenizer.ggml.tokens");
  const auto id = [&](std::string_view key, std::int32_t fallback) {
    const auto value = Unsigned(reader, key);
    if (!value)
      return fallback;
    if (*value >= c.vocab)
      Fail(std::string(key) + " is outside the vocabulary");
    return static_cast<std::int32_t>(*value);
  };
  c.bos = id("tokenizer.ggml.bos_token_id", -1);
  c.eos = id("tokenizer.ggml.eos_token_id", -1);
  c.eot = id("tokenizer.ggml.eot_token_id", -1);
  c.pad = id("tokenizer.ggml.padding_token_id", -1);
  c.add_bos = Bool(reader, "tokenizer.ggml.add_bos_token").value_or(false);
  return c;
}

void RequireOfficialConfig(const GgufTextConfig& c) {
  const auto check = [](bool ok, const std::string& what) {
    if (!ok)
      Fail(what + " is not Muse-Glimmer-30B's");
  };
  check(c.layers == 52, "block_count " + std::to_string(c.layers));
  check(c.hidden == 6656, "embedding_length " + std::to_string(c.hidden));
  check(c.mlp == 19968, "feed_forward_length " + std::to_string(c.mlp));
  check(c.heads == 32, "attention.head_count " + std::to_string(c.heads));
  check(c.kv_heads == 2,
        "attention.head_count_kv " + std::to_string(c.kv_heads));
  check(c.head_dim == 128,
        "attention.key_length " + std::to_string(c.head_dim));
  check(c.vocab == 202048, "vocabulary size " + std::to_string(c.vocab));
  check(c.window == 2048,
        "attention.sliding_window " + std::to_string(c.window));
  if (c.train_context == gguf::kContext15)
    check(c.pad == 200018, "1.5 padding token id");
  check(c.train_context == 131072 || c.train_context == gguf::kContext15,
        "context_length " + std::to_string(c.train_context));
  check(c.rms_eps == 1e-5F, "attention.layer_norm_rms_epsilon");
  check(c.rope_theta == 500000.0F && c.rope_theta_swa == 500000.0F,
        "rope.freq_base");
  check(c.softcap == 20.0F, "final_logit_softcapping");
  check(Near(c.logit_scale, 0.19611613513818404, 1e-6), "logit_scale");
  bool pattern = c.sliding.size() == 52;
  for (std::size_t l = 0; pattern && l < 52; ++l)
    pattern = c.sliding[l] == (l % 4 != 3);
  check(pattern, "sliding_window_pattern");
  check(c.bos == 200000 && c.eos == 200001 && c.eot == 200008,
        "special token ids");
}

}  // namespace muse_glimmer
