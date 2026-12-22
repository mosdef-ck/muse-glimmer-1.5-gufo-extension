// Adapted and modified for Muse-Glimmer from the Apache-2.0 Granite extension
// by way of mecattaf/hy-memory-gufo-extension 8f420cae (src/hymemory/runner.cpp
// and session.cpp, Apache-2.0, same author; MIT here). Changes: the device
// calls go through muse_glimmer::Engine and Session (prefix reuse by
// truncation instead of host-restored cache rows), so the cache adapter keeps
// no checkpoints; the image prompt context follows granite bbb2157d. See
// UPSTREAM.md.
#include "runner.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <mutex>
#include <stdexcept>

#include "config.hpp"
#include "engine_factory.hpp"
#include "generation.hpp"
#include "gguf/components.hpp"
#include "gguf/draft_options.hpp"
#include "gguf/gguf_plan.hpp"
#include "gguf/runner_seams.hpp"
#include "gguf/spec_decoder.hpp"
#include "image_hook.hpp"
#include "model_files.hpp"
#include "recipient.hpp"
#include "runner_options.hpp"
#include "session.hpp"
#include "tokenizer.hpp"
#include "tool_dialect.hpp"
#include "vision/gguf_hook.hpp"

namespace muse_glimmer {
namespace e = gufo::ext;
namespace c = gufo::cache;
namespace s = gufo::sampling;
namespace {
using Token = e::TextRunnerToken;

constexpr const char* kStateAbi = "muse-glimmer-bf16-v1";
constexpr std::size_t kStateBytesPerToken =
    kLayerCount * 2 * 2 * 128 * sizeof(std::uint16_t);  // K and V, 2 heads
// The RAM prompt-cache claim: never filled (see ResourceClaim).
constexpr std::size_t kRamCacheFloor = std::size_t{16} << 20U;

std::vector<std::int32_t> CheckedIds(std::span<const Token> tokens,
                                     std::size_t vocabulary) {
  std::vector<std::int32_t> ids;
  ids.reserve(tokens.size());
  for (const auto id : tokens) {
    if (id >= vocabulary)
      throw std::invalid_argument("invalid Muse-Glimmer token ID");
    ids.push_back(static_cast<std::int32_t>(id));
  }
  return ids;
}

std::vector<Token> CheckedTokens(const std::vector<std::int32_t>& ids,
                                 std::size_t vocabulary) {
  std::vector<Token> result;
  result.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= vocabulary)
      throw std::invalid_argument("invalid Muse-Glimmer token ID");
    result.push_back(static_cast<Token>(id));
  }
  return result;
}

// A text-only 1.5 chat needs the recipient reader too. Raw prompts have
// no context and always emit the unmodified token pieces.
struct ChatContext final : e::TextPromptContext {
  std::vector<PromptRow> rows;
  bool TokenizationIndependent() const override { return rows.empty(); }
};

// The one execution slot. The engine holds the KV state; the host cache sees
// an empty slot at every request and Session reuses by content.
// Speculative decoding of the GGUF provider: the drafter and the block size.
// Empty for the BF16 provider, whose decoding is unchanged.
struct Speculation {
  std::shared_ptr<gguf::DraftSource> drafter;
  std::size_t draft_max = 0;
  std::size_t valid_vocab = 0;
  bool adaptive = false;  // --muse-draft-adaptive (package M4)
  bool Enabled() const { return drafter && draft_max > 0; }
};

class MuseSlot final : public c::Slot {
public:
  MuseSlot(std::shared_ptr<Engine> engine, std::vector<std::int32_t> stop_ids,
           std::atomic<int>& live, const Speculation& speculation)
      : engine_(std::move(engine)),
        session(*engine_, std::move(stop_ids)),
        live_(live) {
    if (speculation.Enabled()) {
      drafter = speculation.drafter;
      session.SetObserver(drafter.get());
      spec = std::make_unique<gguf::SpecDecoder>(
          session, drafter.get(),
          gguf::StepConfig{speculation.draft_max, speculation.valid_vocab,
                           true});
      spec->SetAdaptive(speculation.adaptive);
    }
  }
  ~MuseSlot() override {
    session.SetObserver(nullptr);
    --live_;
  }
  bool IsValid() const noexcept override { return true; }

  std::shared_ptr<Engine> engine_;
  std::shared_ptr<gguf::DraftSource> drafter;
  Session session;
  std::unique_ptr<gguf::SpecDecoder> spec;
  std::size_t prompt_tokens = 0;

private:
  std::atomic<int>& live_;
};

constexpr std::size_t kMetadataBytes = 16;

// Declares one private component and no rows: the host never captures or
// restores model state (continuation is false and the runner has no prefix
// reuse in the host's sense), so every transfer is refused.
class MuseAdapter final : public c::Adapter {
public:
  MuseAdapter(std::shared_ptr<Engine> engine,
              std::vector<std::int32_t> stop_ids, c::Identity identity,
              Speculation speculation)
      : engine_(std::move(engine)),
        stop_ids_(std::move(stop_ids)),
        identity_(std::move(identity)),
        speculation_(std::move(speculation)),
        components_{
            {{1}, 1, c::ComponentKind::kPrivateState, 0, 0, kMetadataBytes}} {}

  std::vector<c::BackingClass> BackingPlan(std::size_t ram) const override {
    // Same bounded pinned-backing geometry as the other text extensions; the
    // pool exists because the resource provider requires a plan.
    constexpr std::size_t page = 65536, metadata_per_block = 1024,
                          header = 4096;
    const auto payload = ram > (4U << 20U) ? (ram - (4U << 20U)) / 10 * 9 : 0;
    const auto blocks =
        payload > header ? (payload - header) / (page + metadata_per_block) : 0;
    return blocks
               ? std::vector<c::BackingClass>{{page, blocks,
                                               header +
                                                   blocks * metadata_per_block}}
               : std::vector<c::BackingClass>{};
  }
  c::Capabilities GetCapabilities() const override { return {}; }
  std::span<const c::ComponentDescriptor> Components() const override {
    return components_;
  }
  c::Identity CompatibilityIdentity() const override { return identity_; }
  std::unique_ptr<c::Slot> CreateSlot(c::MutationGuard&) override {
    if (live_.fetch_add(1) != 0) {
      --live_;
      throw std::logic_error(
          "Muse-Glimmer serves one session (use --sessions 1)");
    }
    return std::make_unique<MuseSlot>(engine_, stop_ids_, live_, speculation_);
  }
  // The host always sees an empty slot: reuse is the session's own business.
  std::vector<c::ComponentPosition> Positions(const c::Slot&) const override {
    return {{components_[0].id, 0}};
  }
  std::vector<c::Rows> PlanPrefill(const c::Slot&, c::Rows first,
                                   c::Rows end) const override {
    if (first > end)
      throw std::invalid_argument("invalid Muse-Glimmer prefill range");
    return first < end ? std::vector<c::Rows>{end} : std::vector<c::Rows>{};
  }
  void BeginRestore(c::Slot&, std::span<const c::ComponentPosition>) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CapturePrivate(const c::Slot&, c::ComponentId,
                               std::span<std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CopyRowsOut(const c::Slot&, c::ComponentId, c::Rows, c::Rows,
                            std::span<std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion CopyRowsIn(c::Slot&, c::ComponentId, c::Rows, c::Rows,
                           std::span<const std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  c::Completion LoadPrivate(c::Slot&, c::ComponentId,
                            std::span<const std::byte>, c::Stream&) override {
    throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  bool Validate(c::Slot&, std::span<const c::ComponentPosition>) override {
    return false;
  }
  // The slot is always ready for a cold prefill: Session compares content, so
  // keeping the engine's history here is correct and keeps prefix reuse.
  bool Invalidate(c::Slot&) noexcept override { return true; }

private:
  std::shared_ptr<Engine> engine_;
  std::vector<std::int32_t> stop_ids_;
  c::Identity identity_;
  Speculation speculation_;
  std::vector<c::ComponentDescriptor> components_;
  std::atomic<int> live_{0};
};

struct RunnerState final : e::TextRunnerState {
  RunnerState(MuseSlot& value, std::size_t state_bytes)
      : slot(value), bytes_per_token(state_bytes) {}
  void Invalidate() noexcept override {
    // Nothing to discard: the next prefill reuses what still matches. A
    // pending speculative token belongs to the request that is over.
    if (slot.spec)
      slot.spec->Reset();
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  e::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    return {.per_request_state_bytes =
                slot.engine_->ContextLimit() * bytes_per_token,
            .temporary_scratch_bytes = std::nullopt};
  }
  MuseSlot& slot;
  std::size_t bytes_per_token = 0;
  CancellationCheck cancelled;
  std::shared_ptr<const ChatContext> chat;
  RecipientPrefix recipient;
};
RunnerState& State(e::TextRunnerState& state) {
  return dynamic_cast<RunnerState&>(state);
}
const RunnerState& State(const e::TextRunnerState& state) {
  return dynamic_cast<const RunnerState&>(state);
}

std::uint64_t Digest(const std::vector<PromptRow>& rows) {
  std::uint64_t hash = 1469598103934665603ULL;
  const auto mix = [&](const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= p[i];
      hash *= 1099511628211ULL;
    }
  };
  for (const auto& row : rows) {
    mix(&row.index, sizeof(row.index));
    mix(row.row.data(), row.row.size() * sizeof(float));
  }
  return hash;
}

// What differs between the two providers' runners; everything else (session,
// cache adapter, scheduling) is shared and unchanged.
struct RunnerSetup {
  std::string model_id;
  bool muse15 = false;
  bool tools_enabled = false;
  std::string state_abi;
  std::size_t vocabulary = 0;  // engine vocabulary rows
  std::vector<std::int32_t> stop_ids;
  s::TextSamplingDefaults sampling;
  std::size_t weight_bytes = 0;  // resident weights (and drafter) claimed
  std::size_t identity_bytes = 0;
  std::string identity_extra;
  std::size_t target_state_bytes_per_token = kStateBytesPerToken;
  std::size_t drafter_state_bytes_per_token = 0;
  // The ceiling quoted in Fit()'s error: kBF16MaxContext for the BF16
  // safetensors runner, kMaxContext (1048576) for the GGUF runner.
  std::size_t max_context = kMaxContext;
  std::size_t StateBytesPerToken() const {
    return target_state_bytes_per_token + drafter_state_bytes_per_token;
  }
  std::shared_ptr<const ImageHook> image_hook;
  std::string image_error;
  Speculation speculation;
};

class Runner final : public e::HipTextModelRunner {
public:
  Runner(std::unique_ptr<ModelFiles> files,
         std::unique_ptr<Tokenizer> tokenizer, std::shared_ptr<Engine> engine,
         std::size_t context, RunnerSetup setup)
      : files_(std::move(files)),
        engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        context_(context),
        max_context_(setup.max_context),
        vocabulary_(setup.vocabulary),
        setup_(std::move(setup)),
        spec_enabled_(setup_.speculation.Enabled()) {
    if (tokenizer_->VocabularySize() > vocabulary_)
      throw std::invalid_argument(
          "Muse-Glimmer tokenizer exceeds checkpoint vocabulary");
    stop_ids_ = setup_.stop_ids;
    image_hook_ = setup_.image_hook;
    image_error_ = setup_.image_error;
    const auto material = setup_.state_abi +
                          "\nctx=" + std::to_string(context_) +
                          "\nbytes=" + std::to_string(setup_.identity_bytes) +
                          setup_.identity_extra + "\n";
    identity_.assign(material.begin(), material.end());
  }

  e::TextRunnerDescriptor Descriptor() const override {
    return {.model_id = setup_.model_id,
            .state_abi = setup_.state_abi,
            .max_context = static_cast<std::uint32_t>(context_),
            .capabilities = {.supports_vision = image_hook_ != nullptr,
                             .incremental_prefill = false,
                             .final_token_advance_required = true,
                             .incremental_text_is_exact = true,
                             .multi_token_decode = spec_enabled_,
                             .prefix_reuse = false,
                             .prefill_alignment = context_},
            .sampling_defaults = setup_.sampling,
            .scheduling = {context_, 1, 1}};
  }
  e::TextRunnerResourceClaim ResourceClaim() const override {
    const auto weights = setup_.weight_bytes;
    const auto state = context_ * setup_.StateBytesPerToken();
    // Nothing is ever captured (prefix_reuse is false, every transfer is
    // refused), so the RAM prompt cache holds nothing. With a zero claim,
    // Gufo 0.41.0 refuses the load whenever its RAM cache is on: `gufo serve
    // llm` without `--cache-ram-bytes off`, and always `gufo prompt` and
    // `gufo chat`, which have no such option. A small fixed claim keeps that
    // admission satisfied at the cost of kRamCacheFloor of host memory.
    return {.resident_weights_bytes = weights,
            .state_capacity_bytes = std::nullopt,
            .per_request_state_bytes = state,
            .temporary_scratch_bytes = std::size_t{1} << 30U,
            .retained_snapshot_capacity_bytes = kRamCacheFloor,
            .retained_snapshot_ceiling_bytes = kRamCacheFloor,
            .requires_device_runtime_lock = true,
            .prompt_state_bytes_per_token = setup_.target_state_bytes_per_token,
            .prompt_admission_budget_bytes = std::nullopt,
            .prompt_admission_available_bytes = {},
            .demand_mapped_state_bytes = std::nullopt};
  }
  std::vector<e::TextExecutionPlan> SupportedPlans() const override {
    return {{e::TextExecutionPlanKind::kSerial, 1}};
  }
  std::string ToolDialectId() const override {
    if (setup_.tools_enabled)
      return std::string(kAtemToolDialectId);
    return e::HipTextModelRunner::ToolDialectId();
  }
  std::shared_ptr<const s::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<s::ConstraintVocabulary>(
        tokenizer_->VocabularySize(), [&](std::uint32_t id) {
          return s::ConstraintVocabulary::Piece{
              tokenizer_->Pieces().at(id),
              std::find(stop_ids_.begin(), stop_ids_.end(),
                        static_cast<std::int32_t>(id)) != stop_ids_.end()};
        });
  }
  // Normalize the opening space in RecipientPrefix for both host parsers.
  // Include the complete recipient switch so the assistant header stays
  // out of the user's answer. Preserve the 1.0 output contract.
  ReasoningMarkup ReasoningDelimiters() const override {
    if (setup_.muse15)
      return {std::string(RecipientPrefix::kSelf),
              std::string(RecipientPrefix::kClose)};
    return e::HipTextModelRunner::ReasoningDelimiters();
  }
  std::optional<ReasoningMarkup> ReasoningGrammarMarkers(
      const e::ChatRequest& request) const override {
    if (!setup_.muse15)
      return e::HipTextModelRunner::ReasoningGrammarMarkers(request);
    // The grammar consumes raw token pieces, including the space in " to".
    auto markers = ReasoningDelimiters();
    markers.open.insert(0, 1, ' ');
    return markers;
  }

  std::uint32_t VocabularySize() const override {
    return tokenizer_->VocabularySize();
  }
  std::vector<Token> Tokenize(std::string_view text) const override {
    return CheckedTokens(tokenizer_->Encode(text, false), vocabulary_);
  }

  // Text prompts. Requests the model path does not serve are refused with a
  // clear message before any device work.
  std::optional<std::vector<Token>> RenderAndTokenize(
      const e::ChatRequest& request) const override {
    RefuseUnsupported(request);
    for (const auto& message : request.messages)
      if (!message.images.empty())
        throw std::invalid_argument(
            "Muse-Glimmer image prompts are prepared through PreparePrompt");
    return Fit(CheckedTokens(
        tokenizer_->Encode(
            tokenizer_->RenderChat(request, true, {}, setup_.tools_enabled),
            false),
        vocabulary_));
  }
  std::optional<e::TextPreparedPrompt> PreparePrompt(
      const e::ChatRequest& request) const override {
    RefuseUnsupported(request);
    const bool has_images =
        std::any_of(request.messages.begin(), request.messages.end(),
                    [](const auto& m) { return !m.images.empty(); });
    if (!has_images) {
      auto tokens = RenderAndTokenize(request);
      return e::TextPreparedPrompt{
          std::move(*tokens),
          setup_.muse15 ? std::make_shared<ChatContext>() : nullptr};
    }
    if (!image_hook_)
      throw std::invalid_argument(
          image_error_.empty() ? "Muse-Glimmer image input is not available"
                               : image_error_);
    const auto rendered = tokenizer_->Encode(
        tokenizer_->RenderChat(request, true, {}, setup_.tools_enabled),
        false);
    auto prompt = image_hook_->Prepare(request, rendered, context_);
    auto tokens = Fit(CheckedTokens(prompt.ids, vocabulary_));
    auto context = std::make_shared<ChatContext>();
    context->rows = std::move(prompt.rows);
    const auto digest = Digest(context->rows);
    for (unsigned i = 0; i < 8; ++i)
      context->cache_identity.push_back((digest >> (i * 8)) & 255U);
    return e::TextPreparedPrompt{std::move(tokens), std::move(context)};
  }
  std::optional<std::size_t> CountPromptTokens(
      const e::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  std::optional<std::string> RenderPrompt(
      const e::ChatRequest& request) const override {
    RefuseUnsupported(request);
    return tokenizer_->RenderChat(request, true, {}, setup_.tools_enabled);
  }
  void SetPromptContext(
      e::TextRunnerState& state,
      std::shared_ptr<const e::TextPromptContext> context) const override {
    if (!context) {
      State(state).chat.reset();
      return;
    }
    auto chat = std::dynamic_pointer_cast<const ChatContext>(context);
    if (!chat)
      throw std::invalid_argument("not a Muse-Glimmer prompt context");
    State(state).chat = std::move(chat);
  }
  std::string Decode(std::span<const Token> tokens) const override {
    return tokenizer_->Decode(
        std::vector<std::int32_t>(tokens.begin(), tokens.end()), false);
  }

  std::unique_ptr<e::ComponentCacheResources> CreateComponentCacheResources(
      c::ResourceLedger& ledger, std::size_t) const override {
    return Resources(ledger, 1);
  }
  std::unique_ptr<e::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      c::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    if (sessions != 1)
      throw std::invalid_argument(
          "Muse-Glimmer serves one session (use --sessions 1)");
    return Resources(ledger, sessions);
  }
  std::unique_ptr<e::TextRunnerState> BindComponentState(
      c::Adapter&, c::Slot& slot) const override {
    return std::make_unique<RunnerState>(dynamic_cast<MuseSlot&>(slot),
                                         setup_.StateBytesPerToken());
  }
  // The host calls this after every restore and after every cold start, with
  // the position it restored. Nothing is ever restored here (every transfer is
  // refused), so the only position it can report is 0: the slot is then cold
  // for the host, and Session keeps or truncates the engine's history by
  // content on the next prefill.
  void ReconcileComponentState(e::TextRunnerState&,
                               std::size_t position) const override {
    if (position != 0)
      throw std::logic_error("Muse-Glimmer keeps no restorable cache state");
  }
  bool HasDecodeFrontier(const e::TextRunnerState& value) const override {
    const auto& slot = State(value).slot;
    return slot.session.HasFrontier() || (slot.spec && slot.spec->HasPending());
  }
  bool CanContinue(const e::TextRunnerState&, std::size_t) const override {
    return false;
  }
  std::size_t CheckpointPosition(
      const e::TextRunnerState& value) const override {
    return State(value).slot.session.Length();
  }

  e::TextPrefillStep Prefill(e::TextRunnerState& value,
                             std::span<const Token> prompt, std::size_t offset,
                             std::size_t budget) const override {
    auto& state = State(value);
    if (offset != 0 || prompt.empty() || budget < prompt.size() ||
        prompt.size() > context_)
      throw std::invalid_argument(
          "Muse-Glimmer requires whole-prompt prefill within the configured "
          "context");
    Prompt request;
    request.ids = CheckedIds(prompt, vocabulary_);
    if (state.chat) {
      request.rows = state.chat->rows;
      for (const auto& row : request.rows)
        if (row.index >= prompt.size())
          throw std::invalid_argument("Muse-Glimmer image row outside prompt");
    }
    std::lock_guard lock(execution_mutex_);
    const auto cancelled = [&state] {
      return state.cancelled && state.cancelled();
    };
    if (state.slot.spec)
      state.slot.spec->Reset();  // a new prompt: no pending token survives
    state.recipient = RecipientPrefix(setup_.muse15 && state.chat,
                                      setup_.tools_enabled);
    const auto stats = state.slot.session.Prefill(request, cancelled);
    state.slot.prompt_tokens = prompt.size();
    // The public runner interface (TextPrefillStep, the usage block) has no
    // field for rows kept from an earlier request, so the host reports none
    // as cached: one log line per request says what the session did.
    std::fprintf(stderr,
                 "muse_glimmer: prefill prompt_tokens=%zu reused=%zu "
                 "appended=%zu\n",
                 prompt.size(), stats.reused, stats.appended);
    return {prompt.size(), true};
  }
  e::TextDecodeSelection SelectNext(e::TextRunnerState& value,
                                    s::SamplerState& sampler) const override {
    auto& state = State(value);
    std::lock_guard lock(execution_mutex_);
    if (state.slot.spec && state.slot.spec->HasPending())
      state.slot.spec->Consume(
          [&state] { return state.cancelled && state.cancelled(); });
    const auto logits = state.slot.session.Logits();
    const auto pick = SelectToken(
        logits, tokenizer_->VocabularySize(), sampler,
        [&](std::int32_t id) { return state.slot.session.IsStop(id); },
        value.stop_at_eos());
    return {.stop = pick.stop,
            .token = static_cast<Token>(pick.token),
            .piece = pick.stop ? std::string{}
                               : state.recipient.Preview(
                                     tokenizer_->Pieces().at(pick.token)),
            .logprobs = pick.logprobs};
  }
  void Advance(e::TextRunnerState& value, Token token) const override {
    auto& state = State(value);
    if (token >= vocabulary_)
      throw std::invalid_argument(
          "Muse-Glimmer decode token outside vocabulary");
    std::lock_guard lock(execution_mutex_);
    state.slot.session.Advance(static_cast<std::int32_t>(token), [&state] {
      return state.cancelled && state.cancelled();
    });
    if (state.recipient.pending() || state.recipient.enabled())
      (void)state.recipient.Push(tokenizer_->Pieces().at(token));
  }
  std::string HeldText(const e::TextRunnerState& value,
                       std::optional<Token> unadvanced) const override {
    auto prefix = State(value).recipient;
    if (prefix.pending() && unadvanced)
      (void)prefix.Push(tokenizer_->Pieces().at(*unadvanced));
    return prefix.held();
  }

  // Speculative decoding (GGUF provider with a drafter): the host calls this
  // instead of SelectNext/Advance because the descriptor says
  // multi_token_decode.
  e::TextDecodeStep DecodeStep(e::TextRunnerState& value,
                               std::size_t max_tokens,
                               s::SamplerState& sampler) const override {
    auto& state = State(value);
    if (!state.slot.spec)
      return e::HipTextModelRunner::DecodeStep(value, max_tokens, sampler);
    std::lock_guard lock(execution_mutex_);
    state.slot.spec->SetStopAtEos(state.stop_at_eos());
    auto out = state.slot.spec->Step(max_tokens, sampler, [&state] {
      return state.cancelled && state.cancelled();
    });
    e::TextDecodeStep step;
    step.stop = out.stop;
    step.terminal_logprobs = std::move(out.terminal_logprobs);
    step.draft_rounds = out.draft_rounds;
    step.draft_tokens = out.draft_tokens;
    step.draft_accepted_tokens = out.draft_accepted_tokens;
    for (auto& pick : out.selections)
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<Token>(pick.token),
           .piece = state.recipient.Push(tokenizer_->Pieces().at(pick.token)),
           .logprobs = std::move(pick.logprobs)});
    return step;
  }

private:
  void RefuseUnsupported(const e::ChatRequest& request) const {
    // Gufo budgets require a single opener token. The first token " to"
    // is shared by reasoning and direct answers.
    if (setup_.muse15 && request.reasoning.budget_tokens)
      throw std::invalid_argument(
          "Muse-Glimmer 1.5 does not support a reasoning token budget. "
          "Use reasoning_effort to set the reasoning level.");
    if (!setup_.tools_enabled) {
      const char* reason =
          setup_.muse15
              ? "Muse-Glimmer tool calling is disabled (--muse-tools=false)"
              : "Muse-Glimmer does not support tool calling in this release";
      if (!request.tools.empty() || !request.forced_tool_name.empty() ||
          request.tool_choice == e::ChatRequest::ToolChoice::kRequired)
        throw std::invalid_argument(reason);
      for (const auto& message : request.messages)
        if (!message.tool_calls.empty() ||
            message.role == e::ChatRole::kTool ||
            !message.tool_call_id.empty())
          throw std::invalid_argument(reason);
    }
  }
  std::vector<Token> Fit(std::vector<Token> tokens) const {
    if (tokens.empty() || tokens.size() > context_)
      throw std::invalid_argument(
          "Muse-Glimmer prompt does not fit the configured context of " +
          std::to_string(context_) + " tokens (raise --muse-ctx, at most " +
          std::to_string(max_context_) + ")");
    return tokens;
  }
  std::unique_ptr<e::ComponentCacheResources> Resources(
      c::ResourceLedger& ledger, std::size_t sessions) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return e::HostSnapshotCeilingBytes(); };
    const auto transfers = gufo::hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[muse_glimmer cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<MuseAdapter>(engine_, stop_ids_, identity_,
                                      setup_.speculation),
        ledger, std::move(hooks));
  }

  std::unique_ptr<ModelFiles> files_;  // null for the GGUF provider
  std::shared_ptr<Engine> engine_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::size_t context_;
  std::size_t max_context_;
  std::size_t vocabulary_;
  RunnerSetup setup_;
  bool spec_enabled_;
  std::vector<std::int32_t> stop_ids_;
  std::shared_ptr<const ImageHook> image_hook_;
  std::string image_error_;
  c::Identity identity_;
  mutable std::mutex execution_mutex_;
};
}  // namespace

namespace {

// Resident weight bytes of the BF16 checkpoint as the released runner counted
// them (unchanged).
std::size_t Bf16WeightBytes(const ModelFiles& files) {
  std::size_t weights = 0;
  for (const auto role : {Role::kEmbedTokens, Role::kFinalNorm, Role::kLmHead})
    weights += files.Find(role).bytes;
  for (std::size_t layer = 0; layer < kLayerCount; ++layer)
    for (const auto role :
         {Role::kInputNorm, Role::kQProj, Role::kKProj, Role::kVProj,
          Role::kAttnGate, Role::kOProj, Role::kPostAttnNorm, Role::kPreFfNorm,
          Role::kGateProj, Role::kUpProj, Role::kDownProj, Role::kPostFfNorm})
      weights += files.Find(role, static_cast<int>(layer)).bytes;
  return weights;
}

}  // namespace

std::shared_ptr<e::TextModelRunner> CreateRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  try {
    // Refuse unsupported controls before opening files or touching the device.
    if (options.enable_yarn)
      throw std::invalid_argument("Muse-Glimmer does not implement YaRN");
    if (const auto* packed =
            e::FindOption<bool>(options.provider_options, "--muse-q4-kv");
        packed && *packed)
      throw std::invalid_argument("--muse-q4-kv requires a 1.5 GGUF");
    if (const auto* w4a8 =
            e::FindOption<bool>(options.provider_options, "--muse-w4a8");
        w4a8 && *w4a8)
      throw std::invalid_argument("--muse-w4a8 requires a 1.5 INT4 GGUF");
    if (options.speculative.backend != e::TextSpeculativeBackend::kDisabled)
      throw std::invalid_argument(
          "Muse-Glimmer has no drafter in this release (no --speculative)");
    if (options.session_count != 1)
      throw std::invalid_argument(
          "Muse-Glimmer serves one session (use --sessions 1)");
    std::optional<std::int64_t> muse_ctx;
    if (const auto* value =
            e::FindOption<std::int64_t>(options.provider_options, "--muse-ctx"))
      muse_ctx = *value;
    const auto context = ResolveContext(muse_ctx, options.max_context);
    // The BF16 safetensors engine is measured only to 32768 positions
    // (hip/upload_plan.hpp kMaxContext, mirrored as kBF16MaxContext because
    // that header cannot join this translation unit). The 1048576 ceiling
    // belongs to the GGUF engine and its DFlash-2 drafter.
    if (context > kBF16MaxContext)
      throw std::invalid_argument(
          "Muse-Glimmer BF16 context of " + std::to_string(context) +
          " exceeds the safetensors engine's ceiling of " +
          std::to_string(kBF16MaxContext) +
          " (the larger context is for the GGUF engine; set --muse-ctx)");
    auto files = std::make_unique<ModelFiles>(options.model_path);
    if (context > files->config().text.max_positions)
      throw std::invalid_argument(
          "Muse-Glimmer context exceeds model configuration");
    std::string engine_error;
    std::shared_ptr<Engine> engine(
        CreateEngine(*files, context, &engine_error));
    if (!engine)
      throw std::runtime_error(engine_error.empty()
                                   ? "Muse-Glimmer engine could not be created"
                                   : engine_error);
    RunnerSetup setup;
    setup.max_context = kBF16MaxContext;
    setup.muse15 = files->config().text.IsV15();
    const auto* muse_tools =
        e::FindOption<bool>(options.provider_options, "--muse-tools");
    if (!setup.muse15 && muse_tools && *muse_tools)
      throw std::invalid_argument("--muse-tools requires Muse-Glimmer 1.5");
    setup.tools_enabled = setup.muse15 && (!muse_tools || *muse_tools);
    setup.model_id = setup.muse15 ? "muse-glimmer-1.5-30b" : "muse-glimmer-30b";
    setup.state_abi = kStateAbi;
    setup.vocabulary = files->config().text.vocab;
    for (const auto id : files->generation().eos)
      setup.stop_ids.push_back(static_cast<std::int32_t>(id));
    setup.sampling = SamplingDefaultsFor(files->generation());
    setup.weight_bytes = Bf16WeightBytes(*files);
    setup.identity_bytes = files->total_tensor_bytes();
    // Both BF16 releases have exactly the same inventory and byte count.
    if (setup.muse15)
      setup.identity_extra = "\nrelease=1.5";
    auto tokenizer = std::make_unique<Tokenizer>(options.model_path);
    std::string image_error;
    setup.image_hook = CreateImageHook(*files, *engine, &image_error);
    setup.image_error = std::move(image_error);
    return std::make_shared<Runner>(std::move(files), std::move(tokenizer),
                                    std::move(engine), context,
                                    std::move(setup));
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

// The quantized model (provider muse_legacy_gguf, release 0.3.0).
std::shared_ptr<e::TextModelRunner> CreateGgufRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  try {
    if (options.enable_yarn)
      throw std::invalid_argument("Muse-Glimmer does not implement YaRN");
    if (options.session_count != 1)
      throw std::invalid_argument(
          "Muse-Glimmer serves one session (use --sessions 1)");
    const auto text = [&](const char* name) -> std::optional<std::string> {
      if (const auto* value =
              e::FindOption<std::string>(options.provider_options, name))
        return *value;
      return std::nullopt;
    };
    std::optional<std::int64_t> muse_ctx, draft_max;
    if (const auto* value =
            e::FindOption<std::int64_t>(options.provider_options, "--muse-ctx"))
      muse_ctx = *value;
    if (const auto* value = e::FindOption<std::int64_t>(
            options.provider_options, "--muse-draft-max"))
      draft_max = *value;
    const auto* packed =
        e::FindOption<bool>(options.provider_options, "--muse-q4-kv");
    const auto* w4a8 =
        e::FindOption<bool>(options.provider_options, "--muse-w4a8");
    const auto* adaptive =
        e::FindOption<bool>(options.provider_options, "--muse-draft-adaptive");
    const auto* muse_tools =
        e::FindOption<bool>(options.provider_options, "--muse-tools");
    // Phase B: the fast prefill route reads appends of at least 96 rows
    // through BF16 hipBLASLt products (prefill_fast.hpp); with the BF16
    // output plans it is the GGUF engine's default. --muse-prefill exact
    // keeps the exact K-quant route.
    PrefillRoute prefill = PrefillRoute::kFast;
    if (const auto route = text("--muse-prefill")) {
      if (*route == "exact")
        prefill = PrefillRoute::kExact;
      else if (*route != "fast")
        throw std::invalid_argument(
            "--muse-prefill must be exact or fast, not '" + *route + "'");
    }
    const auto context = ResolveContext(muse_ctx, options.max_context);

    gguf::ComponentRequest request;
    request.model_path = options.model_path;
    request.dflash = text("--muse-dflash");
    request.mmproj = text("--muse-mmproj");
    request.tokenizer = text("--muse-tokenizer");
    // The host's own --dflash-model (backend dflash2) names the drafter too.
    if (!request.dflash &&
        options.speculative.backend == e::TextSpeculativeBackend::kDFlash &&
        !options.speculative.draft_model_path.empty())
      request.dflash = options.speculative.draft_model_path;
    request.discover_dflash =
        gguf::RequestedDraftTokens(options.speculative, draft_max) != 0;
    auto components = gguf::Discover(request);
    if (context > components.model.context_length &&
        components.model.context_length != 0)
      throw std::invalid_argument(
          "Muse-Glimmer context exceeds the model's context length");
    const auto draft = gguf::ResolveDraft(options.speculative, draft_max,
                                          request.dflash.has_value(),
                                          components.dflash.has_value());

    auto tokenizer = std::make_unique<Tokenizer>(
        components.tokenizer_dir,
        GgufTokenizerSource{components.model.chat_template,
                            components.model.bos_id,
                            components.model.stop_ids});
    if (tokenizer->VocabularySize() > components.model.vocabulary)
      throw std::invalid_argument(
          "Muse-Glimmer tokenizer exceeds the GGUF vocabulary");

    std::string seam_error;
    // Phase A: past 64K positions the 1.5 target's K/V is the claim's
    // unbounded growth; unless --muse-q4-kv was given explicitly (true or
    // false), switch the global layers to the packed Q4 layout on their own
    // at that size.
    const bool auto_q4_kv =
        packed == nullptr && context > 65536 &&
        components.model.context_length == gguf::kContext15;
    const bool q4_kv = (packed && *packed) || auto_q4_kv;
    std::shared_ptr<Engine> engine(gguf::MakeEngine(
        components, context, &seam_error,
        {.w4a8 = w4a8 && *w4a8, .q4_kv = q4_kv, .prefill = prefill}));
    if (!engine)
      throw std::runtime_error(seam_error.empty()
                                   ? "Muse-Glimmer engine could not be created"
                                   : seam_error);
    RunnerSetup setup;
    setup.model_id = components.model.model_id;
    setup.state_abi = "muse-glimmer-gguf-f16kv-v1";
    if (q4_kv) {
      setup.state_abi = "muse-glimmer-gguf-globalq4-v1";
      setup.target_state_bytes_per_token = gguf_plan::kMixedKvBytesPerToken;
    }
    setup.vocabulary = components.model.vocabulary;
    setup.stop_ids = components.model.stop_ids;
    // The sampling defaults are those of the model's generation_config.json
    // (temperature 1.0, top_p 0.95, top_k 64), which the GGUF does not carry.
    setup.sampling = SamplingDefaultsFor(GenerationConfig{});
    // Image input: the BF16 tower fed from a matching projector GGUF (null,
    // with the reason in image_error, without the file or in a text-only
    // build).
    if (components.mmproj) {
      std::string image_error;
      setup.image_hook = CreateGgufImageHook(*components.mmproj, &image_error);
      setup.image_error = std::move(image_error);
    } else {
      setup.image_error =
          "Muse-Glimmer image input needs the vision projector "
          "beside the model or supplied with --muse-mmproj";
    }
    setup.weight_bytes =
        static_cast<std::size_t>(components.model.tensor_bytes);
    setup.identity_bytes =
        static_cast<std::size_t>(components.model.tensor_bytes);
    setup.muse15 = components.model.context_length == gguf::kContext15;
    if (!setup.muse15 && muse_tools && *muse_tools)
      throw std::invalid_argument("--muse-tools requires Muse-Glimmer 1.5");
    setup.tools_enabled = setup.muse15 && (!muse_tools || *muse_tools);
    if (setup.muse15)
      setup.identity_extra = "\nrelease=1.5";
    if (w4a8 && *w4a8)
      setup.identity_extra += "\nactivations=int8";
    if (components.dflash) {
      std::uint64_t drafter_state = 0;
      std::shared_ptr<gguf::DraftSource> drafter(gguf::MakeDrafter(
          components, *engine, context, &drafter_state, &seam_error));
      if (!drafter)
        throw std::runtime_error(
            seam_error.empty() ? "Muse-Glimmer drafter could not be created"
                               : seam_error);
      setup.speculation.drafter = std::move(drafter);
      setup.speculation.draft_max = draft.max_tokens;
      setup.speculation.adaptive = adaptive && *adaptive;
      setup.speculation.valid_vocab = tokenizer->VocabularySize();
      setup.weight_bytes += static_cast<std::size_t>(components.dflash_bytes);
      setup.drafter_state_bytes_per_token =
          static_cast<std::size_t>(drafter_state);
      setup.identity_extra += "\ndraft=" + std::to_string(draft.max_tokens);
    }
    return std::make_shared<Runner>(nullptr, std::move(tokenizer),
                                    std::move(engine), context,
                                    std::move(setup));
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

}  // namespace muse_glimmer
