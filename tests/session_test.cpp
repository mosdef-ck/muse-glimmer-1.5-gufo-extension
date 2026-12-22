// Own work (MIT). muse_glimmer.session: prefix reuse by truncation, stop ids,
// cancellation, context limits and the host sampler, on CPU against a scripted
// fake engine that implements engine.hpp. (The CPU reference engine of package
// P3 can replace the fake on integration; the contract checked here is the
// engine interface, not any numerics.)
#include "muse_glimmer/session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/config.hpp"
#include "muse_glimmer/engine.hpp"
#include "muse_glimmer/generation.hpp"
#include "muse_glimmer/recipient.hpp"
#include "muse_glimmer/runner_options.hpp"
#include "muse_glimmer/tool_dialect.hpp"

namespace {
using namespace muse_glimmer;
namespace s = gufo::sampling;

constexpr std::size_t kVocab = 300;
constexpr std::int32_t kEos = 200001 % 300;     // not used as real ids here
constexpr std::int32_t kStopA = 7, kStopB = 9;  // stand-ins for 200001 / 200008

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Scripted engine: the "next token" after a history is a pure function of the
// last token and the length, so any wrong reuse changes the answer. A script
// may override the choice per absolute position.
class FakeEngine final : public Engine {
public:
  explicit FakeEngine(std::size_t limit) : limit_(limit) {}

  void Reset() override {
    ids_.clear();
    ++resets;
  }
  void Append(std::span<const std::int32_t> ids, const AppendOptions& options,
              TapOutput*) override {
    if (ids_.size() + ids.size() > limit_)
      throw std::length_error("fake engine context");
    for (const auto& o : options.overrides) {
      if (o.index >= ids.size() || o.row.size() != kHidden)
        throw std::invalid_argument("fake engine override");
      override_positions.push_back(ids_.size() + o.index);
    }
    appends.push_back({ids_.size(), ids.size()});
    ids_.insert(ids_.end(), ids.begin(), ids.end());
  }
  void Truncate(std::size_t n) override {
    if (n > ids_.size())
      throw std::invalid_argument("fake engine truncate");
    ids_.resize(n);
    truncates.push_back(n);
  }
  std::vector<float> LastLogits() override {
    Require(!ids_.empty(), "logits on an empty engine");
    std::vector<float> logits(kVocab, 0.0F);
    const auto pos = ids_.size();
    std::int32_t next =
        static_cast<std::int32_t>((ids_.back() * 31 + pos) % 50) + 20;
    const auto it = script.find(pos);
    if (it != script.end())
      next = it->second;
    logits[static_cast<std::size_t>(next)] = 10.0F;
    return logits;
  }
  std::vector<float> AllLogits() override { return {}; }
  std::vector<std::vector<TopEntry>> HeadReadout(std::span<const float>,
                                                 std::size_t,
                                                 std::size_t) override {
    return {};
  }
  std::size_t ContextLimit() const override { return limit_; }
  std::size_t Length() const override { return ids_.size(); }

  static constexpr std::size_t kHidden = 6656;
  struct Call {
    std::size_t at, count;
  };
  std::vector<Call> appends;
  std::vector<std::size_t> truncates;
  std::vector<std::size_t> override_positions;
  std::size_t resets = 0;
  std::map<std::size_t, std::int32_t> script;  // length -> next token

private:
  std::size_t limit_;
  std::vector<std::int32_t> ids_;
};

Prompt Text(std::initializer_list<std::int32_t> ids) {
  Prompt prompt;
  prompt.ids.assign(ids);
  return prompt;
}

s::SamplerState Greedy() {
  return s::SamplerState(s::SamplingConfig{});
}

void TestReuse() {
  FakeEngine engine(256);
  Session session(engine, {kStopA, kStopB}, 4);

  // Cold prompt of 10 tokens: chunks of 4, 4, 2.
  auto stats =
      session.Prefill(Text({1, 2, 3, 4, 5, 6, 7 + 100, 8, 9 + 100, 10}), {});
  Require(stats.reused == 0 && stats.appended == 10, "cold prefill counts");
  Require(engine.appends.size() == 3 && engine.appends[0].count == 4 &&
              engine.appends[2].at == 8 && engine.appends[2].count == 2,
          "cold prefill is chunked at the current length");
  Require(engine.Length() == 10 && session.Length() == 10,
          "length after prefill");

  // The identical prompt again: all but the last token is reused.
  engine.appends.clear();
  stats = session.Prefill(Text({1, 2, 3, 4, 5, 6, 107, 8, 109, 10}), {});
  Require(stats.reused == 9 && stats.appended == 1,
          "identical prompt reuses n-1");
  Require(engine.truncates.back() == 9 && engine.appends.size() == 1 &&
              engine.appends[0].at == 9,
          "identical prompt truncates one and appends the last token");

  // A longer prompt that extends the history: no truncation, only the tail.
  engine.truncates.clear();
  engine.appends.clear();
  stats =
      session.Prefill(Text({1, 2, 3, 4, 5, 6, 107, 8, 109, 10, 11, 12}), {});
  Require(stats.reused == 10 && stats.appended == 2,
          "extension reuses the history");
  Require(engine.truncates.empty() && engine.appends.size() == 1 &&
              engine.appends[0].at == 10,
          "extension appends at the end only");

  // A prompt diverging at position 5: truncate there.
  engine.truncates.clear();
  engine.appends.clear();
  stats = session.Prefill(Text({1, 2, 3, 4, 5, 99, 107}), {});
  Require(stats.reused == 5 && stats.appended == 2,
          "divergence reuses the prefix");
  Require(engine.truncates == std::vector<std::size_t>{5},
          "divergence truncates");
  Require(engine.Length() == 7, "engine length after divergence");

  // A disjoint prompt resets.
  const auto resets = engine.resets;
  stats = session.Prefill(Text({50, 51}), {});
  Require(stats.reused == 0 && engine.resets == resets + 1,
          "disjoint prompt resets");
  Require(engine.Length() == 2, "engine length after reset");

  // Generated tokens stay in the history and are reusable by the next turn.
  auto sampler = Greedy();
  GenerationOptions go;
  go.max_tokens = 3;
  go.valid_vocab = kVocab;
  const auto generated = Generate(session, sampler, go, {}, {});
  Require(
      generated.tokens.size() == 3 && generated.finish == FinishReason::kLength,
      "length finish");
  // The last output token is not advanced: history = prompt + 2 generated.
  Require(session.Length() == 4, "history ends at the last computed token");
  Prompt next = Text({50, 51});
  next.ids.push_back(generated.tokens[0]);
  next.ids.push_back(generated.tokens[1]);
  next.ids.push_back(77);
  engine.appends.clear();
  stats = session.Prefill(next, {});
  Require(stats.reused == 4 && stats.appended == 1,
          "next turn reuses generated tokens");
}

void TestStopIds() {
  for (const auto stop : {kStopA, kStopB}) {
    FakeEngine engine(64);
    Session session(engine, {kStopA, kStopB});
    session.Prefill(Text({3, 4, 5}), {});
    // After the third generated token the script selects the stop id.
    engine.script[3 + 2] = stop;
    auto sampler = Greedy();
    GenerationOptions go;
    go.max_tokens = 16;
    go.valid_vocab = kVocab;
    std::vector<std::int32_t> seen;
    const auto result = Generate(session, sampler, go, {}, [&](std::int32_t t) {
      seen.push_back(t);
      return true;
    });
    Require(result.finish == FinishReason::kStop, "stop id finishes");
    Require(result.tokens.size() == 2 && seen == result.tokens,
            "stop id is not part of the output");
    Require(std::find(result.tokens.begin(), result.tokens.end(), stop) ==
                result.tokens.end(),
            "stop token excluded");
  }
  // stop_at_eos false: the stop id is an ordinary token.
  FakeEngine engine(64);
  Session session(engine, {kStopA, kStopB});
  session.Prefill(Text({3, 4, 5}), {});
  engine.script[3] = kStopA;
  auto sampler = Greedy();
  GenerationOptions go;
  go.max_tokens = 2;
  go.valid_vocab = kVocab;
  go.stop_at_eos = false;
  const auto result = Generate(session, sampler, go, {}, {});
  Require(result.tokens.size() == 2 && result.tokens[0] == kStopA &&
              result.finish == FinishReason::kLength,
          "stop ids are ordinary when stop_at_eos is off");
  (void)kEos;
}

void TestCancellation() {
  {
    FakeEngine engine(64);
    Session session(engine, {kStopA});
    session.Prefill(Text({3, 4, 5}), {});
    auto sampler = Greedy();
    GenerationOptions go;
    go.max_tokens = 50;
    go.valid_vocab = kVocab;
    std::size_t checks = 0;
    const auto result =
        Generate(session, sampler, go, [&] { return ++checks > 4; }, {});
    Require(result.finish == FinishReason::kCancelled, "cancel finish");
    Require(!result.tokens.empty() && result.tokens.size() < 50,
            "cancel between tokens");
    // History is consistent: a following prefill of the same text reuses it.
    const auto stats = session.Prefill(Text({3, 4, 5, 6}), {});
    Require(stats.reused == 3 && stats.appended == 1,
            "cancelled run keeps a valid history");
  }
  {
    // Cancel between prefill chunks: the first chunk is computed, the rest not.
    FakeEngine engine(64);
    Session session(engine, {kStopA}, 3);
    std::size_t checks = 0;
    bool cancelled = false;
    try {
      session.Prefill(Text({1, 2, 3, 4, 5, 6, 7, 8}),
                      [&] { return ++checks > 1; });
    } catch (const CancelledError&) {
      cancelled = true;
    }
    Require(cancelled, "prefill cancellation throws CancelledError");
    Require(engine.Length() == 3 && !session.HasFrontier(),
            "only the first chunk was computed and no frontier is claimed");
    // The next request resumes from the computed chunk.
    const auto stats = session.Prefill(Text({1, 2, 3, 4, 5, 6, 7, 8}), {});
    Require(stats.reused == 3 && stats.appended == 5,
            "resume after a cancelled prefill");
  }
  {
    // on_token returning false cancels too.
    FakeEngine engine(64);
    Session session(engine, {kStopA});
    session.Prefill(Text({3}), {});
    auto sampler = Greedy();
    GenerationOptions go;
    go.max_tokens = 10;
    go.valid_vocab = kVocab;
    const auto result =
        Generate(session, sampler, go, {}, [](std::int32_t) { return false; });
    Require(
        result.finish == FinishReason::kCancelled && result.tokens.size() == 1,
        "callback cancellation");
  }
}

void TestLimits() {
  FakeEngine engine(8);
  Session session(engine, {kStopA});
  bool refused = false;
  try {
    session.Prefill(Text({1, 2, 3, 4, 5, 6, 7, 8, 9}), {});
  } catch (const ContextLimitError& error) {
    refused =
        std::string(error.what()).find("does not fit") != std::string::npos;
  }
  Require(refused, "a prompt over the limit is refused with a clear message");
  Require(engine.appends.empty(), "an oversized prompt touches nothing");

  bool empty_refused = false;
  try {
    session.Prefill(Prompt{}, {});
  } catch (const std::invalid_argument&) {
    empty_refused = true;
  }
  Require(empty_refused, "an empty prompt is refused");

  // Generation fills the context: finish reason context, tokens returned.
  session.Prefill(Text({1, 2, 3, 4, 5, 6}), {});
  auto sampler = Greedy();
  GenerationOptions go;
  go.max_tokens = 20;
  go.valid_vocab = kVocab;
  const auto result = Generate(session, sampler, go, {}, {});
  Require(result.finish == FinishReason::kContext, "context finish");
  Require(result.tokens.size() == 3 && session.Length() == 8,
          "generation stops when the context is full");
  bool advanced = false;
  try {
    session.Advance(1, {});
  } catch (const ContextLimitError& error) {
    advanced = std::string(error.what()).find("is full") != std::string::npos;
  }
  Require(advanced, "advance past the limit is refused with a clear message");
}

void TestRows() {
  FakeEngine engine(64);
  Session session(engine, {kStopA}, 4);
  const std::vector<float> a(FakeEngine::kHidden, 0.5F),
      b(FakeEngine::kHidden, 0.25F);
  Prompt image = Text({1, 2, 90, 90, 90, 3, 4, 5});
  image.rows = {{2, a}, {3, a}, {4, a}};
  auto stats = session.Prefill(image, {});
  Require(stats.appended == 8, "image prompt appended");
  Require((engine.override_positions == std::vector<std::size_t>{2, 3, 4}),
          "override indices are relative to each chunk and land on the right "
          "positions");

  // Same ids and rows: reuse. Different rows at position 3: reuse stops there.
  Prompt same = image;
  stats = session.Prefill(same, {});
  Require(stats.reused == 7, "same image reuses");
  Prompt changed = image;
  changed.rows[1].row = b;
  stats = session.Prefill(changed, {});
  Require(stats.reused == 3 && stats.appended == 5,
          "a different image row ends the shared prefix");
  Prompt plain = Text({1, 2, 90, 90, 90, 3, 4, 5});
  stats = session.Prefill(plain, {});
  Require(stats.reused == 2, "plain tokens never match an embedding override");

  bool bad = false;
  Prompt unordered = image;
  std::swap(unordered.rows[0], unordered.rows[1]);
  try {
    session.Prefill(unordered, {});
  } catch (const std::invalid_argument&) {
    bad = true;
  }
  Require(bad, "unordered rows are refused");
}

void TestSelection() {
  const auto is_stop = [](std::int32_t id) {
    return id == kStopA || id == kStopB;
  };
  std::vector<float> logits(kVocab, 0.0F);
  logits[40] = 5.0F;
  logits[12] = 5.0F;  // tie: the lowest index wins
  {
    auto sampler = Greedy();
    const auto pick = SelectToken(logits, kVocab, sampler, is_stop, true);
    Require(pick.token == 12 && !pick.stop,
            "greedy takes the lowest-index argmax");
  }
  {
    // Only ids below valid_vocab are candidates.
    std::vector<float> wide(kVocab, 0.0F);
    wide[250] = 9.0F;
    wide[3] = 1.0F;
    auto sampler = Greedy();
    const auto pick = SelectToken(wide, 100, sampler, is_stop, true);
    Require(pick.token == 3,
            "padding ids beyond the tokenizer are never chosen");
  }
  {
    std::vector<float> stop(kVocab, 0.0F);
    stop[kStopB] = 4.0F;
    auto sampler = Greedy();
    Require(SelectToken(stop, kVocab, sampler, is_stop, true).stop,
            "stop id selected");
    Require(!SelectToken(stop, kVocab, sampler, is_stop, false).stop,
            "stop_at_eos off");
  }
  {
    // The model's own defaults through the host sampler: a peaked distribution
    // still returns the peak, and the same seed repeats.
    GenerationConfig generation;
    const auto defaults = SamplingDefaultsFor(generation);
    s::SamplingConfig config;
    config.temperature = *defaults.thinking_unspecified.temperature;
    config.top_p = *defaults.thinking_unspecified.top_p;
    config.top_k = *defaults.thinking_unspecified.top_k;
    config.seed = 1234;
    Require(config.temperature == 1.0F && config.top_k == 64 &&
                std::abs(config.top_p - 0.95F) < 1e-6F,
            "model sampling defaults");
    std::vector<float> peak(kVocab, 0.0F);
    peak[77] = 60.0F;
    s::SamplerState one(config), two(config);
    Require(SelectToken(peak, kVocab, one, is_stop, true).token == 77 &&
                SelectToken(peak, kVocab, two, is_stop, true).token == 77,
            "defaults pick a dominant token");
  }
  {
    // Seeded sampling is reproducible and respects top_k.
    s::SamplingConfig config;
    config.temperature = 1.0F;
    config.top_k = 2;
    config.seed = 5;
    std::vector<float> flat(kVocab, 0.0F);
    flat[10] = 3.0F;
    flat[11] = 3.0F;
    std::vector<std::int32_t> first, second;
    s::SamplerState one(config), two(config);
    for (int i = 0; i < 20; ++i) {
      first.push_back(SelectToken(flat, kVocab, one, is_stop, true).token);
      second.push_back(SelectToken(flat, kVocab, two, is_stop, true).token);
    }
    Require(first == second, "a seeded sampler repeats");
    Require(std::all_of(first.begin(), first.end(),
                        [](std::int32_t t) { return t == 10 || t == 11; }),
            "top_k 2 keeps the two candidates");
  }
}

void TestRecipientPrefix() {
  // Tokenizer pieces from the 1.5 req-multiturn fixture. Ordinary
  // selection previews and then advances. A draft step commits directly.
  for (const bool preview : {false, true}) {
    RecipientPrefix prefix(true);
    const auto feed = [&](std::string_view piece) {
      if (!preview)
        return prefix.Push(piece);
      auto out = prefix.Preview(piece);
      Require(out == prefix.Preview(piece), "selection is repeatable");
      Require(out == prefix.Push(piece), "selection matches advance");
      return out;
    };
    Require(feed(" to").empty() && feed("=user").empty() &&
                prefix.held() == " to=user",
            "a truncated header can still be published");
    Require(feed("<|message|>").empty() && prefix.held().empty() &&
                feed("Hello!") == "Hello!",
            "a direct answer starts at its first content byte");
    Require(feed(" to=user<|message|>") == " to=user<|message|>",
            "later headers in content are literal");
    prefix = RecipientPrefix(true);
    Require(feed(" to").empty() && feed("=self").empty() &&
                feed("<|message|>") == RecipientPrefix::kSelf &&
                feed(RecipientPrefix::kClose) == RecipientPrefix::kClose,
            "the host sees the complete reasoning delimiters");
    prefix = RecipientPrefix(true);
    Require(feed(" to").empty() && feed("day") == " today",
            "a mismatched prefix retains its space");
    prefix = RecipientPrefix(true);
    Require(feed("to=user<|message|> hello") == " hello",
            "a piece spanning the header preserves content whitespace");
    prefix = RecipientPrefix();
    Require(feed(" to=self<|message|>") == " to=self<|message|>",
            "raw prompts and 1.0 bypass recipient parsing");
  }
}

void TestRecipientPrefixTools() {
  // Thought -> tool call closes reasoning cleanly and exposes <atem:...>
  {
    RecipientPrefix prefix(true, true);
    std::string acc;
    for (std::string_view p :
         {" to=self<|message|>", "Thinking...", "<|eom|>",
          "<|start|>assistant to=", "lookup<|message|>",
          "<atem:function_calls>\n<atem:invoke name=\"lookup\">\n"
          "<atem:parameter name=\"q\">hi</atem:parameter>\n</atem:invoke>\n"
          "</atem:function_calls>"}) {
      acc += prefix.Push(p);
    }
    acc += prefix.held();
    Require(acc.starts_with(RecipientPrefix::kSelf),
            "tools mode emits thought opener");
    Require(acc.find(RecipientPrefix::kClose) != std::string::npos,
            "tools mode closes thought before tool call");
    Require(acc.find("to=lookup<|message|>") == std::string::npos,
            "tools mode strips recipient header before tool block");
    Require(acc.find("<atem:function_calls>") != std::string::npos,
            "tools mode preserves atem block");
  }
  // Direct tool call -> parallel second tool call without thought
  {
    RecipientPrefix prefix(true, true);
    std::string acc;
    for (std::string_view p :
         {" to=tool_a<|message|>",
          "<atem:function_calls><atem:invoke name=\"tool_a\"></atem:invoke></atem:function_calls>",
          "<|eom|><|start|>assistant to=tool_b<|message|>",
          "<atem:function_calls><atem:invoke name=\"tool_b\"></atem:invoke></atem:function_calls>"}) {
      acc += prefix.Push(p);
    }
    acc += prefix.held();
    Require(acc.find("to=tool_a") == std::string::npos &&
                acc.find("to=tool_b") == std::string::npos,
            "parallel tool headers are stripped cleanly");
    Require(acc.find("name=\"tool_a\"") != std::string::npos &&
                acc.find("name=\"tool_b\"") != std::string::npos,
            "both parallel atem calls are preserved");
  }
}

void TestAtemToolScanner() {
  using muse_glimmer::ScanAtemToolCalls;
  const std::vector<std::string_view> markers{"<atem:function_calls>",
                                              "<atem:invoke"};
  {
    const std::string_view text =
        "<atem:function_calls>\n"
        "<atem:invoke name=\"read_file\">\n"
        "<atem:parameter name=\"path\">/etc/hosts</atem:parameter>\n"
        "<atem:parameter name=\"limit\">42</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>\n"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"echo\">\n"
        "<atem:parameter name=\"msg\">a &amp; b</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls>";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanAtemToolCalls(text, markers, &calls, &spans, false);
    Require(calls.size() == 2 && spans.size() == 2,
            "two complete atem blocks scanned");
    Require(calls[0].complete && calls[0].valid &&
                calls[0].name == "read_file" && calls[0].arguments.size() == 2,
            "first call parsed cleanly");
    Require(calls[0].arguments[0].name == "path" &&
                calls[0].arguments[0].value == "/etc/hosts" &&
                calls[0].arguments[0].is_string,
            "first argument verbatim");
    Require(calls[0].arguments[1].name == "limit" &&
                calls[0].arguments[1].value == "42" &&
                calls[0].arguments[1].is_string,
            "numeric scalar kept as raw string for host schema coercion");
    Require(calls[1].complete && calls[1].valid && calls[1].name == "echo",
            "second parallel call parsed cleanly");
  }
  {
    const std::string_view partial_text =
        "<atem:function_calls>\n"
        "<atem:invoke name=\"search\">\n"
        "<atem:parameter name=\"q\">hello</atem:pa";
    std::vector<gufo::ext::ScannedToolCall> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanAtemToolCalls(partial_text, markers, &calls, &spans, true);
    Require(calls.size() == 1 && !calls[0].complete && calls[0].valid &&
                calls[0].unfinished.has_value() &&
                calls[0].unfinished->name == "q" &&
                calls[0].unfinished->value == "hello",
            "partial scanner holds partial closer suffix cleanly");
  }
}

void TestOptions() {
  static_assert(kBF16MaxContext == 32768,
                "the BF16 ceiling mirrors hip/upload_plan.hpp kMaxContext");
  static_assert(kMaxContext == 1048576, "the GGUF ceiling is the native 1M");
  Require(ResolveContext(std::nullopt, 0) == 8192, "default context 8192");
  Require(ResolveContext(std::nullopt, 4096) == 4096, "host context request");
  Require(ResolveContext(16384, 4096) == 16384, "--muse-ctx wins");
  Require(ResolveContext(32768, 0) == 32768, "the BF16 ceiling is accepted");
  Require(ResolveContext(1048576, 0) == 1048576,
          "the native 1M context is accepted");
  for (const std::int64_t bad :
       {std::int64_t{0}, std::int64_t{-1}, std::int64_t{1048577},
        std::int64_t{2097152}}) {
    bool refused = false;
    try {
      ResolveContext(bad, 0);
    } catch (const std::invalid_argument& error) {
      refused =
          std::string(error.what()).find("--muse-ctx") != std::string::npos;
    }
    Require(refused, "context " + std::to_string(bad) + " is refused");
  }
  bool host_refused = false;
  try {
    ResolveContext(std::nullopt, 2097152);
  } catch (const std::invalid_argument&) {
    host_refused = true;
  }
  Require(host_refused, "a host context over the maximum is refused");
}

}  // namespace

int main() {
  try {
    TestReuse();
    TestStopIds();
    TestCancellation();
    TestLimits();
    TestRows();
    TestSelection();
    TestRecipientPrefix();
    TestRecipientPrefixTools();
    TestAtemToolScanner();
    TestOptions();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.session FAILED: " << error.what() << "\n";
    return 1;
  }
  std::cout << "muse_glimmer.session passed\n";
  return 0;
}
