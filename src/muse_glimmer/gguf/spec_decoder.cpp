// Own work (MIT); see spec_decoder.hpp.
#include "muse_glimmer/gguf/spec_decoder.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "muse_glimmer/gguf/draft_options.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"

namespace muse_glimmer::gguf {
namespace s = gufo::sampling;

SpecDecoder::SpecDecoder(Session& session, DraftSource* drafter,
                         StepConfig config)
    : session_(session), drafter_(drafter), config_(config) {}

std::size_t SpecDecoder::PublishedLength() const {
  return session_.Length() + (pending_ ? 1 : 0);
}

void SpecDecoder::Consume(const CancelCheck& cancelled) {
  if (!pending_)
    return;
  const auto token = *pending_;
  // Restoring the frontier appends the pending token and keeps its logits.
  const std::int32_t ids[1] = {token};
  try {
    (void)session_.AppendBlock(ids, cancelled);
  } catch (...) {
    pending_.reset();
    throw;
  }
  pending_.reset();
}

StepOutput SpecDecoder::Step(std::size_t max_tokens, s::SamplerState& sampler,
                             const CancelCheck& cancelled) {
  if (max_tokens == 0)
    throw std::invalid_argument("Muse-Glimmer decode step of no tokens");
  StepOutput out;
  s::SamplerState working = sampler;
  const auto is_stop = [&](std::int32_t id) { return session_.IsStop(id); };
  const auto publish = [&](Selection pick) {
    working.Accept(static_cast<s::TokenId>(pick.token));
    out.selections.push_back(std::move(pick));
  };
  try {
    // 1. The pending token: published by an earlier step, or selected now.
    if (!pending_) {
      const auto logits = session_.Logits();
      auto pick = SelectToken(logits, config_.valid_vocab, working, is_stop,
                              config_.stop_at_eos);
      if (pick.stop) {
        out.stop = true;
        out.terminal_logprobs = std::move(pick.logprobs);
        sampler.CopyDrawStateFrom(working);
        return out;
      }
      const auto token = pick.token;
      publish(std::move(pick));
      pending_ = token;
      if (out.selections.size() >= max_tokens) {
        sampler.CopyDrawStateFrom(working);
        return out;
      }
    }

    // 2. Draft after the pending token. The step may still publish
    // `budget` tokens and a block of n proposals publishes up to n + 1.
    const std::size_t budget = max_tokens - out.selections.size();
    const std::size_t length = session_.Length();
    const std::size_t limit = session_.ContextLimit();
    if (length >= limit) {
      // The token just published is not lost: the request ends cleanly at the
      // next step, as the undrafted loop ends at its next advance.
      if (!out.selections.empty()) {
        sampler.CopyDrawStateFrom(working);
        return out;
      }
      throw ContextLimitError(
          "Muse-Glimmer context of " + std::to_string(limit) +
          " tokens is full (raise --muse-ctx, at most " +
          std::to_string(gguf_plan::kMaxContext) + ")");
    }
    std::size_t n = 0;
    if (drafter_ && config_.draft_max > 0)
      n = std::min({config_.draft_max,
                    static_cast<std::size_t>(drafter_->MaxProposals()),
                    budget - 1, limit - length - 1});
    if (adaptive_ && last_accepted_)  // M4: --muse-draft-adaptive
      n = std::min(n, AdaptiveDraftLimit(config_.draft_max, *last_accepted_));
    // M4: a drafted round is one Propose and one target pass (the verify
    // append), whose rows also give the logits after the last accepted token.
    const bool profiled = profile_ && n > 0;
    if (profiled)
      profile_->BeginRound();
    const std::size_t published_before = out.selections.size();
    const std::int32_t anchor = *pending_;
    std::vector<std::int32_t> block{anchor};
    if (n > 0) {
      std::vector<std::int32_t> drafts;
      try {
        drafts = drafter_->Propose(anchor, length, n);
      } catch (...) {
        // Propose may have consumed held taps before a draft KV append
        // failed. The target prefix is then unsafe to reuse on its own.
        session_.Reset();
        throw;
      }
      if (drafts.size() > n)
        drafts.resize(n);
      block.insert(block.end(), drafts.begin(), drafts.end());
      ++out.draft_rounds;
      out.draft_tokens += block.size() - 1;
    }
    const std::size_t proposals = block.size() - 1;

    // 3. Only unmodified greedy verification can consume IDs directly.
    // With no constraints, budget or penalties CanSelectArgmax is
    // independent of the token, and also checks for a pending sample.
    std::array<std::int32_t, kMaxDraftTokens + 1> ids;
    std::span<std::int32_t> predictions;
    if (proposals && block.size() <= ids.size() && !working.config().logprobs &&
        working.config().can_use_unmodified_argmax() &&
        working.CanSelectArgmax(0))
      predictions = std::span(ids).first(block.size());
    const auto logits = session_.AppendBlock(block, cancelled, predictions,
                                             config_.valid_vocab);
    const std::size_t vocab = logits.size() / block.size();
    std::size_t keep = length + 1;  // rows kept: the pending token's own
    pending_.reset();
    for (std::size_t row = 0; row <= proposals; ++row) {
      Selection pick;
      if (!predictions.empty() && logits.empty()) {
        pick.token = predictions[row];
        pick.stop = config_.stop_at_eos && is_stop(pick.token);
      } else {
        const std::span<const float> row_logits(logits.data() + row * vocab,
                                                vocab);
        pick = SelectToken(row_logits, config_.valid_vocab, working, is_stop,
                           config_.stop_at_eos);
      }
      if (pick.stop) {
        out.stop = true;
        out.terminal_logprobs = std::move(pick.logprobs);
        break;
      }
      const auto token = pick.token;
      publish(std::move(pick));
      const bool matches = row < proposals && token == block[row + 1];
      const bool full = out.selections.size() >= max_tokens;
      if (matches && !full) {
        ++keep;
        ++out.draft_accepted_tokens;
        continue;
      }
      if (matches)
        ++out.draft_accepted_tokens;
      // Rows beyond `keep` are dropped; `token` becomes the pending token.
      pending_ = token;
      break;
    }
    if (!out.stop && !pending_)
      throw std::logic_error("Muse-Glimmer speculative step lost its token");
    // Accepted rows stay; a full acceptance keeps the whole block.
    if (out.stop || keep < session_.Length())
      session_.TruncateTo(keep);
    if (proposals > 0)
      last_accepted_ = out.draft_accepted_tokens;
    if (profiled)
      profile_->EndRound(block.size(),
                         out.selections.size() - published_before);
  } catch (...) {
    pending_.reset();
    if (profile_)
      profile_->CancelRound();
    throw;
  }
  sampler.CopyDrawStateFrom(working);
  return out;
}

}  // namespace muse_glimmer::gguf
