// Own work (MIT); see drafter_source.hpp.
#include "muse_glimmer/gguf/drafter_source.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "muse_glimmer/gguf/gguf_plan.hpp"

namespace muse_glimmer::gguf {

DrafterSource::DrafterSource(std::unique_ptr<Drafter> drafter, DraftHost* host)
    : owned_(std::move(drafter)), drafter_(owned_.get()), host_(host) {
  if (!drafter_ || !host_)
    throw std::invalid_argument("Muse-Glimmer drafter source without drafter");
}

DrafterSource::DrafterSource(Drafter& drafter, DraftHost& host)
    : drafter_(&drafter), host_(&host) {}

std::uint64_t DrafterSource::WantedLayers() const {
  std::uint64_t mask = 0;
  for (const auto layer : kDrafterTapLayers)
    mask |= std::uint64_t{1} << layer;
  return mask;
}

DeviceTapBuffer DrafterSource::BorrowPrefillTaps(Engine& engine,
                                                 std::size_t& rows) {
  // A pending speculative suffix owns the scratch until committed. For
  // prefill, consume complete chunks immediately on the drafter stream --
  // unless the GGUF engine's fast prefill route will handle this chunk
  // (clamping rows to kChunkRows=64 would defeat fast_min_rows=96).
  if (held_rows_ || rows <= kHoldRows || engine.FastPrefillRows(rows))
    return {};
  const auto chunk = std::min(rows, gguf_plan::kChunkRows);
  auto buffer = drafter_->BorrowTaps(engine, chunk);
  if (buffer.data)
    rows = chunk;
  return buffer;
}

DeviceTapBuffer DrafterSource::BorrowTaps(Engine& engine, std::size_t rows) {
  // An append without a preceding Propose (for example Consume) must
  // preserve any unflushed block until the append succeeds.
  if (held_rows_ || rows > kHoldRows)
    return {};
  return drafter_->BorrowTaps(engine, rows);
}

void DrafterSource::OnRows(std::size_t first_position, const TapOutput& taps) {
  // Rows of all five layers, [row][layer][hidden].
  const std::size_t hidden = taps.hidden, rows = taps.rows;
  if (taps.device.data) {
    if (held_rows_ || rows > gguf_plan::kChunkRows ||
        taps.device.elements != rows * 5 * hidden)
      throw std::logic_error("Muse-Glimmer invalid device taps");
    if (rows > kHoldRows) {
      drafter_->AppendDeviceContext(rows,
                                    static_cast<std::uint32_t>(first_position));
      return;
    }
    held_device_ = true;
    held_first_ = first_position;
    held_rows_ = rows;
    return;
  }
  if (taps.layers.size() != 5)
    throw std::logic_error("Muse-Glimmer drafter taps: five layers expected");
  Flush();
  std::vector<float> packed(rows * 5 * hidden);
  for (std::size_t k = 0; k < 5; ++k)
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(taps.layers[k].values.data() + r * hidden, hidden,
                  packed.data() + (r * 5 + k) * hidden);
  if (rows > kHoldRows) {
    drafter_->AppendContext(packed, static_cast<std::uint32_t>(first_position));
    return;
  }
  held_ = std::move(packed);
  held_device_ = false;
  held_first_ = first_position;
  held_rows_ = rows;
  hidden_ = hidden;
}

void DrafterSource::OnTruncate(std::size_t n) {
  if (held_rows_ && n >= held_first_) {
    // Only held positions go: the drafter itself holds n or fewer.
    const auto keep = std::min(held_rows_, n - held_first_);
    if (!held_device_)
      held_.resize(keep * 5 * hidden_);
    held_rows_ = keep;
    return;
  }
  held_.clear();
  held_device_ = false;
  held_rows_ = 0;
  drafter_->Truncate(static_cast<std::uint32_t>(n));
}

void DrafterSource::Flush() {
  if (!held_rows_)
    return;
  // Cleared first: a failed append must not be retried with the same rows.
  const auto first = static_cast<std::uint32_t>(held_first_);
  const auto count = std::exchange(held_rows_, 0);
  if (std::exchange(held_device_, false)) {
    drafter_->AppendDeviceContext(count, first);
    return;
  }
  auto rows = std::move(held_);
  held_.clear();
  drafter_->AppendContext(rows, first);
}

std::uint32_t DrafterSource::MaxProposals() const {
  return static_cast<std::uint32_t>(drafter_->BlockSize() - 1);
}

std::vector<std::int32_t> DrafterSource::Propose(std::int32_t anchor,
                                                 std::size_t position,
                                                 std::size_t n) {
  Flush();
  const auto ids =
      drafter_->Propose(anchor, static_cast<std::uint32_t>(position),
                        static_cast<std::uint32_t>(n), *host_);
  return std::vector<std::int32_t>(ids.begin(), ids.end());
}

}  // namespace muse_glimmer::gguf
