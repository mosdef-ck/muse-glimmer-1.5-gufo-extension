// Muse-Glimmer text engine interface. Own work (MIT). HIP-free: the device
// engine, the test-only CPU reference engine, the session, the lens and the
// tests all code against this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace muse_glimmer {

inline constexpr std::size_t kLayerCount = 52;

// Tap contract. Tap `l` in [0, 51] is the residual stream after decoder layer
// `l` (after both residual adds of that layer, before the next layer), equal to
// transformers `hidden_states[l + 1]`. The final norm is not applied. Rows are
// delivered to the host as FP32 of width hidden (6656). The device
// synchronises only at layers whose mask bit is set.
enum class TapRows : std::uint8_t {
  kLast,  // only the last appended position
  kAll,   // every appended position, in order
};

struct TapRequest {
  std::uint64_t layer_mask = 0;  // bit l set: tap layer l (52 bits used)
  TapRows rows = TapRows::kLast;

  bool Wants(std::size_t layer) const { return (layer_mask >> layer) & 1U; }
  bool Any() const { return layer_mask != 0; }
};

// One tapped layer: `values` holds rows x hidden floats, row-major.
struct TapLayer {
  std::size_t layer = 0;
  std::vector<float> values;
};

// Optional device destination for kAll taps. Only offered by an observer
// paired with a compatible engine. Append writes [row][layer][hidden] in
// ascending layer order and releases the loan before returning.
struct DeviceTapBuffer {
  float* data = nullptr;
  std::size_t elements = 0;
};

// Filled by Append in ascending layer order, one entry per requested layer
// unless the caller supplied device storage, in which case layers stays empty.
struct TapOutput {
  std::size_t rows = 0;    // 1 for TapRows::kLast, else the appended count
  std::size_t hidden = 0;  // row width
  std::vector<TapLayer> layers;
  DeviceTapBuffer device;
};

// Replaces the input row of one appended token: the FP32 `row` (width hidden)
// is used as-is in place of that token's embedding after the embedding scale
// norm, so it enters layer 0 exactly as an embedded token would. `index` is
// the position within the ids of this Append call (0-based), not absolute.
struct EmbeddingOverride {
  std::size_t index = 0;
  std::span<const float> row;
};

struct AppendOptions {
  std::span<const EmbeddingOverride> overrides;
  TapRequest taps;  // taps.Any() false: nothing is read back
};

struct TopEntry {
  std::int32_t id = 0;
  float probability = 0.0F;
};

class Engine {
public:
  virtual ~Engine() = default;

  // Forgets every position: length() becomes 0.
  virtual void Reset() = 0;

  // Appends tokens at position length(), updating the cache and logits. Throws
  // std::length_error if length() + ids.size() > context_limit(), and
  // std::invalid_argument for an id outside the vocabulary, an override index
  // outside ids, or a row of the wrong width. `taps` may be null only when
  // options.taps.Any() is false.
  virtual void Append(std::span<const std::int32_t> ids,
                      const AppendOptions& options, TapOutput* taps) = 0;

  // Drops positions >= n (n <= length()); later Appends continue at n.
  // Logits and taps of the dropped positions are no longer available.
  virtual void Truncate(std::size_t n) = 0;

  // True when Truncate(n) leaves the K/V cache coherent for the Appends
  // that follow. A linear cache keeps every position it ever wrote, so the
  // default accepts any truncation; a sliding-window ring engine answers
  // for the depth its ring slack allows, and the session replays from 0
  // when it says no.
  virtual bool CanTruncate(std::size_t) const {
    return true;
  }

  // True when an append of `rows` tokens will take the engine's wide fast
  // prefill path rather than small-chunk device tap borrowing.
  virtual bool FastPrefillRows(std::size_t) const {
    return false;
  }

  // FP32 logits of the last appended position, vocab (202048) values, after
  // final norm, head, output multiplier and softcap. Requires length() > 0.
  virtual std::vector<float> LastLogits() = 0;

  // Logits of every row of the most recent Append, row-major, rows x vocab.
  virtual std::vector<float> AllLogits() = 0;

  // Optional greedy readout of AllLogits, restricted to the first
  // valid_vocab entries (zero means all). Lowest index wins ties. Return
  // false to request the ordinary host readout instead.
  virtual bool TryArgmaxRows(std::span<std::int32_t>, std::size_t) {
    return false;
  }

  // Head read-out for external FP32 residual rows (for example a lens
  // output): final norm, head, output multiplier, softcap, softmax. `rows`
  // holds count x hidden floats; returns, per row, the `k` highest
  // probabilities in descending order (lowest id first on ties).
  virtual std::vector<std::vector<TopEntry>> HeadReadout(
      std::span<const float> rows, std::size_t count, std::size_t k) = 0;

  // The lens read-out: as HeadReadout, except that the output multiplier and
  // the soft-cap are evaluated in FP32 on the head's output, z = cap *
  // tanh(multiplier * head / cap), the Jacobian lens card's formula as its
  // reference computes it. HeadReadout instead rounds every step of the
  // soft-cap to BF16, as the model's own forward does; near z = 5 to 10 that
  // step is 0.03 to 0.06 and turns close lens candidates into exact ties.
  // Engines whose soft-cap is already FP32 (the CPU reference) use the
  // default.
  virtual std::vector<std::vector<TopEntry>> LensHeadReadout(
      std::span<const float> rows, std::size_t count, std::size_t k) {
    return HeadReadout(rows, count, k);
  }

  virtual std::size_t ContextLimit() const = 0;
  virtual std::size_t Length() const = 0;
};

}  // namespace muse_glimmer
