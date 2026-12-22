// muse_glimmer.gpu.dflash_tiny (own work, MIT): the device DFlash drafter
// (src/muse_glimmer/draft/hip/) on the tiny drafter fixture of package Q4
// (tests/fixtures/tiny_dflash/) against the test-only FP32 CPU reference
// drafter (draft/dflash_reference.cpp) and its torch capture, then gate D1 on
// the tiny pair (Q3's tiny K-quant target, tests/fixtures/tiny/tiny_q4.gguf,
// with the tiny drafter) through the speculation loop. Written and compiled
// in the code round; it runs only on a gfx1151 device (labels gpu,
// RESOURCE_LOCK muse_glimmer_gpu).
//
// Part 1 (always): for FP32 and binary16 device K/V, scenarios A to E of the
// reference test: proposals equal the CPU reference; hidden rows (output_norm
// of block rows 1..n) within relative L2 1e-4 of the reference and of the
// capture with FP32 K/V (binary16: reported, gated at 1e-2); Propose leaves
// the state unchanged (bitwise); a chunked context (7 + 1 + 12 rows) gives the
// bits of one 20-row append; Truncate then re-append gives the bits of a fresh
// context; misuse is refused.
// Part 2 (D1 tiny pair, when Q3's fixture is present): the GGUF engine with
// the device drafter (binary16 K/V, production settings) through Speculator at
// draft maxima 1, 2 and 3 (block size 4) gives the greedy ids of the undrafted
// loop on three prompts; with FP32 device K/V the device drafter and the CPU
// reference drafter on the same engine give the same ids and the same
// counters (rounds, drafted, accepted), i.e. the same proposals in every round.
// Exit 0: both parts pass; 1: a failure; 77: part 1 passed and Q3's tiny
// target is absent (part 2 not run; printed).
//
//   gpu_dflash_tiny_test <tiny_dflash fixture dir> <tiny target fixture dir>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/dflash_reference.hpp"
#include "muse_glimmer/draft/hip/draft_ops.hpp"
#include "muse_glimmer/draft/hip/hip_drafter.hpp"
#include "muse_glimmer/draft/speculation.hpp"
#include "muse_glimmer/draft/verification.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/hip/native_ops.hpp"
#include "muse_glimmer/hip/numerics.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/tiny_dflash_host.hpp"

namespace {
namespace fs = std::filesystem;
namespace s = gufo::sampling;
using namespace muse_glimmer;
using namespace muse_glimmer::testing;

constexpr double kGateFp32 = 1e-4;
constexpr double kGateF16 = 1e-2;
int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

double RelL2(std::span<const float> got, std::span<const float> want) {
  if (got.size() != want.size() || want.empty())
    return INFINITY;
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    num += d * d;
    den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

bool SameBits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool Throws(const std::function<void()>& call) {
  try {
    call();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

DflashConfig TinyConfig() {
  DflashConfig c;
  c.blocks = 2;
  c.hidden = 256;
  c.ffn = 512;
  c.heads = 2;
  c.kv_heads = 1;
  c.head_dim = 128;
  c.block_size = 4;
  c.sliding_window = 8;
  c.mask_token_id = 7;
  c.target_layers = {2, 6};
  c.tensor_count = 25;
  return c;
}

struct Scenario {
  const char* name;
  std::uint32_t context;
  TokenId anchor;
  std::uint32_t n;
};
constexpr Scenario kA{"A", 20, 11, 3}, kB{"B", 20, 300, 1}, kC{"C", 5, 9, 3},
    kD{"D", 13, 300, 2}, kE{"E", 9, 1, 3};

struct Outcome {
  std::vector<TokenId> ids;
  std::vector<float> hidden;
};

template<typename D>
Outcome Run(D& drafter, DraftHost& host, const Scenario& sc) {
  Outcome out;
  out.ids = drafter.Propose(sc.anchor, sc.context, sc.n, host);
  out.hidden = drafter.LastHidden();
  return out;
}

void Compare(const Outcome& device, const Outcome& reference,
             const Safetensors& capture, const Scenario& sc, bool fp32,
             const std::string& label) {
  const double gate = fp32 ? kGateFp32 : kGateF16;
  const double vs_ref = RelL2(device.hidden, reference.hidden);
  const double vs_capture =
      RelL2(device.hidden, capture.Floats(std::string("hidden.") + sc.name));
  const auto want = capture.Ints(std::string("proposals.") + sc.name);
  const bool ids_ref = device.ids == reference.ids;
  const bool ids_capture =
      std::vector<TokenId>(want.begin(), want.end()) == device.ids;
  std::printf(
      "  %-8s %-34s hidden rel L2 vs reference %.3e, vs capture %.3e, "
      "proposals %s\n",
      fp32 ? "FP32" : "binary16", label.c_str(), vs_ref, vs_capture,
      ids_ref && ids_capture ? "equal" : "DIFFERENT");
  Expect(vs_ref <= gate && vs_capture <= gate,
         label + (fp32 ? " FP32" : " binary16") + ": hidden above " +
             std::to_string(gate));
  Expect(ids_ref && ids_capture, label + ": proposals differ");
}

HipDrafterOptions Options(bool fp32, std::size_t context) {
  HipDrafterOptions o;
  o.context = context;
  o.kv_fp32 = fp32;
  return o;
}

// Part 1: device drafter against the CPU reference on the tiny host.
void PartOne(const DflashFiles& files, const Safetensors& capture) {
  TinyDraftHost host;
  const std::size_t layers = files.config().target_layers.size();
  DflashReference ref(files, 64);
  ref.AppendContext(TinyFeatures(0, 20, layers), 0);
  const auto ref_a = Run(ref, host, kA);
  const auto ref_b = Run(ref, host, kB);
  DflashReference ref_short(files, 64);
  ref_short.AppendContext(TinyFeatures(0, 5, layers), 0);
  const auto ref_c = Run(ref_short, host, kC);
  DflashReference ref_edge(files, 64);
  ref_edge.AppendContext(TinyFeatures(0, 9, layers), 0);
  const auto ref_e = Run(ref_edge, host, kE);
  ref.Truncate(13);
  const auto ref_d = Run(ref, host, kD);

  for (const bool fp32 : {true, false}) {
    auto dev = HipDrafter::Open(files, Options(fp32, 64));
    dev->AppendContext(TinyFeatures(0, 20, layers), 0);
    Expect(dev->ContextLength() == 20, "context length after 20 rows");
    const auto a = Run(*dev, host, kA);
    Compare(a, ref_a, capture, kA, fp32, "A: 20 context rows, n 3");
    Compare(Run(*dev, host, kB), ref_b, capture, kB, fp32,
            "B: same context, n 1");
    const auto again = Run(*dev, host, kA);
    Expect(SameBits(again.hidden, a.hidden) && again.ids == a.ids,
           "Propose changed the state");

    auto chunked = HipDrafter::Open(files, Options(fp32, 64));
    chunked->AppendContext(TinyFeatures(0, 7, layers), 0);
    chunked->AppendContext(TinyFeatures(7, 1, layers), 7);
    chunked->AppendContext(TinyFeatures(8, 12, layers), 8);
    const auto c = Run(*chunked, host, kA);
    Expect(SameBits(c.hidden, a.hidden) && c.ids == a.ids,
           "chunked context differs from one append (bits)");

    dev->Truncate(13);
    Expect(dev->ContextLength() == 13, "length after Truncate(13)");
    Compare(Run(*dev, host, kD), ref_d, capture, kD, fp32,
            "D: truncated to 13, n 2");
    dev->AppendContext(TinyFeatures(13, 7, layers), 13);
    const auto re = Run(*dev, host, kA);
    Expect(SameBits(re.hidden, a.hidden) && re.ids == a.ids,
           "truncate then re-append differs from fresh (bits)");

    auto short_ctx = HipDrafter::Open(files, Options(fp32, 64));
    short_ctx->AppendContext(TinyFeatures(0, 5, layers), 0);
    Compare(Run(*short_ctx, host, kC), ref_c, capture, kC, fp32,
            "C: 5 rows, window not engaged");
    auto edge = HipDrafter::Open(files, Options(fp32, 64));
    edge->AppendContext(TinyFeatures(0, 9, layers), 0);
    Compare(Run(*edge, host, kE), ref_e, capture, kE, fp32,
            "E: 9 rows, window edge");
    std::printf("  %-8s state, chunking and truncation checked bitwise\n",
                fp32 ? "FP32" : "binary16");
  }

  auto r = HipDrafter::Open(files, Options(false, 24));
  r->AppendContext(TinyFeatures(0, 4, layers), 0);
  Expect(Throws([&] { r->AppendContext(TinyFeatures(0, 1, layers), 0); }),
         "wrong first_position accepted");
  Expect(Throws([&] { r->AppendContext(std::vector<float>(100), 4); }),
         "wrong row size accepted");
  Expect(Throws([&] { r->AppendContext(TinyFeatures(4, 21, layers), 4); }),
         "context limit not enforced");
  Expect(Throws([&] { r->Truncate(5); }), "Truncate past the length accepted");
  Expect(Throws([&] { (void)r->Propose(1, 3, 2, host); }),
         "Propose at a position other than the length accepted");
  Expect(Throws([&] { (void)r->Propose(1, 4, 0, host); }), "n = 0 accepted");
  Expect(Throws([&] { (void)r->Propose(1, 4, 4, host); }),
         "n above block size - 1 accepted");
  Expect(Throws([&] { (void)r->Propose(5000, 4, 2, host); }),
         "anchor outside the vocabulary accepted");
  Expect(r->BlockSize() == 4, "block size");
  const auto& claim = r->report().claim;
  std::printf(
      "  memory claim (context 24, binary16): %llu bytes, %llu per "
      "position\n",
      static_cast<unsigned long long>(claim.Total()),
      static_cast<unsigned long long>(claim.per_position));
}

// The engine's raw embedding rows and head for both drafters, so the CPU
// reference reads what the device drafter reads (DraftEmbedding::kRaw).
class RawHost final : public DraftHost {
public:
  explicit RawHost(GgufEngine& engine) : engine_(engine) {}
  std::vector<float> EmbedRows(std::span<const TokenId> ids) override {
    return engine_.RawEmbedRows(ids);
  }
  std::vector<TokenId> HeadArgmax(std::span<const float> rows,
                                  std::size_t n) override {
    return engine_.HeadArgmax(rows, n);
  }

private:
  GgufEngine& engine_;
};

struct LoopResult {
  std::vector<std::int32_t> ids;
  SpeculationCounters counters;
};

LoopResult Loop(GgufEngine& engine, Drafter* drafter, DraftHost* host,
                const std::vector<std::uint32_t>& taps,
                const std::vector<std::int32_t>& prompt, std::size_t draft_max,
                std::size_t tokens) {
  SpeculationOptions options;
  options.draft_max = draft_max;
  Speculator spec(engine, drafter, host, taps, {}, options);
  Prompt p;
  p.ids = prompt;
  spec.Prefill(p, {});
  s::SamplingConfig greedy;
  s::SamplerState sampler(greedy);
  GenerationOptions generation;
  generation.max_tokens = tokens;
  generation.stop_at_eos = false;
  const auto result = spec.Generate(sampler, generation, {}, {});
  return {result.tokens, spec.counters()};
}

// Part 2: D1 on the tiny pair. Returns false when the target is absent.
bool PartTwo(const DflashFiles& draft_files, const fs::path& tiny_dir) {
  const auto gguf = tiny_dir / "tiny_q4.gguf";
  if (!fs::exists(gguf)) {
    std::cout << "SKIPPED: D1 on the tiny pair: " << gguf.filename().string()
              << " (package Q3) is absent\n";
    return false;
  }
  GgufOpenOptions open;
  open.require_official = false;
  const auto files = OpenGgufFiles(gguf, open);
  constexpr std::size_t kContext = 128;
  GgufEngineOptions engine_options;
  engine_options.context = kContext;
  auto engine = GgufEngine::Open(files, engine_options);
  Expect(engine->config().hidden == draft_files.config().hidden,
         "tiny target and tiny drafter widths differ");
  // The target's regular gather and DFlash-2's implicit IDs must agree,
  // including the last vocabulary row and the largest draft block.
  const auto& table = engine->DraftEmbedding();
  for (const std::size_t rows : {2, 5, 9, 16}) {
    std::vector<TokenId> ids(rows, static_cast<TokenId>(table.rows - 1));
    ids.front() = 0;
    const auto expected = engine->RawEmbedRows(ids);
    native::DeviceBuffer buffer(expected.size() * sizeof(float));
    gguf_ops::GatherDraftRows(table, 0, ids.back(),
                              static_cast<float*>(buffer.data()), rows,
                              nullptr);
    std::vector<float> actual(expected.size());
    native::Check(hipMemcpy(actual.data(), buffer.data(), buffer.size(),
                            hipMemcpyDeviceToHost),
                  "read DFlash-2 embedding gather");
    Expect(actual == expected, "DFlash-2 direct embeddings");
  }
  RawHost raw(*engine);
  auto device = HipDrafter::Open(draft_files, Options(false, kContext));
  auto device32 = HipDrafter::Open(draft_files, Options(true, kContext));
  DflashReference reference(draft_files, kContext);
  const auto taps = draft_files.config().TapLayers();
  const std::size_t vocab = engine->config().vocab;

  std::vector<std::vector<std::int32_t>> prompts;
  prompts.push_back({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  {
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < 24; ++i)
      ids.push_back(static_cast<std::int32_t>(
          SplitMix64(0xD1 + i) % (vocab > 16 ? vocab - 16 : vocab)));
    prompts.push_back(ids);
  }
  prompts.push_back({300, 301, 302});
  constexpr std::size_t kTokens = 40;
  std::uint64_t rounds = 0, drafted = 0, accepted = 0;
  for (std::size_t p = 0; p < prompts.size(); ++p) {
    const auto plain =
        Loop(*engine, nullptr, nullptr, taps, prompts[p], 0, kTokens);
    for (const std::size_t max :
         {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
      const auto drafted_run = Loop(*engine, device.get(), engine.get(), taps,
                                    prompts[p], max, kTokens);
      Expect(drafted_run.ids == plain.ids,
             "D1 tiny: prompt " + std::to_string(p) + " draft max " +
                 std::to_string(max) + ": drafted ids differ from undrafted");
      rounds += drafted_run.counters.rounds;
      drafted += drafted_run.counters.drafted;
      accepted += drafted_run.counters.accepted;
      const auto dev32 =
          Loop(*engine, device32.get(), &raw, taps, prompts[p], max, kTokens);
      const auto cpu =
          Loop(*engine, &reference, &raw, taps, prompts[p], max, kTokens);
      Expect(dev32.ids == plain.ids && cpu.ids == plain.ids,
             "D1 tiny (FP32 drafter / CPU reference): ids differ");
      Expect(dev32.counters.rounds == cpu.counters.rounds &&
                 dev32.counters.drafted == cpu.counters.drafted &&
                 dev32.counters.accepted == cpu.counters.accepted,
             "device (FP32 K/V) and CPU reference drafters proposed "
             "differently: prompt " +
                 std::to_string(p) + " max " + std::to_string(max) +
                 " accepted " + std::to_string(dev32.counters.accepted) +
                 " vs " + std::to_string(cpu.counters.accepted));
    }
  }
  std::printf(
      "D1 tiny pair: %zu prompts x maxima 1..3 x %zu tokens: drafted ids equal "
      "undrafted; binary16 drafter rounds %llu, drafted %llu, accepted %llu\n",
      prompts.size(), kTokens, static_cast<unsigned long long>(rounds),
      static_cast<unsigned long long>(drafted),
      static_cast<unsigned long long>(accepted));
  return true;
}

// Small integers make every intermediate dot exactly representable. Cover
// several wave tiles, a partial last block, and both coefficient schedules.
void TestProjectionTiles() {
  constexpr unsigned width = 96, outputs = 72;
  std::vector<float> x(16 * width);
  std::vector<numerics::Bf16> w(outputs * width);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<float>(i % 19) - 9;
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = numerics::RoundBf16(static_cast<float>(i % 13) - 6);
  native::DeviceBuffer input, weights, output(16 * outputs * sizeof(float));
  input.Upload(std::as_bytes(std::span(x)));
  weights.Upload(std::as_bytes(std::span(w)));
  for (const unsigned rows : {5, 8, 16}) {
    draft_ops::Bf16Projection(weights.data(), static_cast<float*>(input.data()),
                              static_cast<float*>(output.data()), rows, width,
                              outputs, nullptr);
    std::vector<float> got(rows * outputs), expected(rows * outputs);
    native::Check(hipMemcpy(got.data(), output.data(),
                            got.size() * sizeof(float), hipMemcpyDeviceToHost),
                  "read DFlash-2 projection");
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned col = 0; col < outputs; ++col)
        for (unsigned j = 0; j < width; ++j)
          expected[r * outputs + col] +=
              x[r * width + j] * numerics::ReadBf16(w[col * width + j]);
    Expect(got == expected, "DFlash-2 projection rows " + std::to_string(rows));
  }
}

// DFlash-2's extra operators, independent of the model files. A nontrivial
// one-hot projection produces the per-group filter coefficients. Check both
// sides of a branch and the left edge of the proposal block.
void TestDflash2Ops() {
  TestProjectionTiles();
  using native::Check;
  using native::DeviceBuffer;
  using numerics::Bf16;
  using numerics::RoundBf16;
  constexpr unsigned width = 32, rows = 5, outputs = 8;
  std::vector<float> x(rows * width), base(width * 4);
  std::vector<Bf16> w(outputs * width);
  for (unsigned i = 0; i < x.size(); ++i)
    x[i] = float(i + 1);
  for (unsigned i = 0; i < base.size(); ++i)
    base[i] = float(i % 11);
  for (unsigned j = 0; j < outputs; ++j)
    w[j * width + j] = RoundBf16(float(j + 1));
  DeviceBuffer input, weights, bias, coeff(rows * outputs * sizeof(float)),
      out(x.size() * sizeof(float));
  input.Upload(std::as_bytes(std::span(x)));
  weights.Upload(std::as_bytes(std::span(w)));
  bias.Upload(std::as_bytes(std::span(base)));
  const auto floats = [](DeviceBuffer& b) {
    return static_cast<float*>(b.data());
  };
  draft_ops::Bf16Projection(weights.data(), floats(input), floats(coeff), rows,
                            width, outputs, nullptr);
  for (unsigned side = 0; side < 2; ++side) {
    draft_ops::DynamicConv(floats(input), floats(bias), floats(coeff),
                           floats(out), rows, width, side, nullptr);
    std::vector<float> got(x.size()), expected(x.size());
    Check(hipMemcpy(got.data(), out.data(), out.size(), hipMemcpyDeviceToHost),
          "read DFlash-2 convolution");
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned i = 0; i < width; ++i)
        for (unsigned t = 0; t <= std::min(1U, r); ++t) {
          const unsigned f = side * 2 + t;
          const unsigned j = f * 2 + i / 16;
          expected[r * width + i] +=
              x[(r - t) * width + i] *
              (base[f * width + i] + float(j + 1) * x[r * width + j]);
        }
    Expect(got == expected,
           "DFlash-2 convolution side " + std::to_string(side));
  }

  // Force the 16th candidate (in the last, partial tile) to beat the top
  // logit via the anchor. Candidate 17 has an even larger transition but
  // must be excluded. A second transition requires the selected predecessor.
  constexpr unsigned vocab = DflashConfig::kVocab, rank = DflashConfig::kRank;
  std::vector<float> logits(2 * vocab, -1000.F), gate(2 * rank, 0);
  for (unsigned i = 0; i < 15; ++i)
    logits[i] = float(16 - i);
  logits[vocab - 1] = 1;
  logits[42] = 0;
  logits[vocab + 2] = 2;
  logits[vocab + 2048] = 1;
  gate[0] = 1;
  gate[2 * rank - 1] = 2;
  DeviceBuffer prev(vocab * rank * sizeof(Bf16)), next(prev.size());
  for (auto* b : {&prev, &next})
    Check(hipMemset(b->data(), 0, b->size()), "clear DFlash-2 codebook");
  const auto set = [](DeviceBuffer& b, unsigned id, unsigned j, float v) {
    const auto value = RoundBf16(v);
    Check(hipMemcpy(static_cast<Bf16*>(b.data()) + id * rank + j, &value,
                    sizeof(value), hipMemcpyHostToDevice),
          "set DFlash-2 code");
  };
  set(prev, 7, 0, 4);
  set(next, vocab - 1, 0, 4);
  set(next, 42, 0, 8);
  set(prev, vocab - 1, rank - 1, 1);
  set(next, 2048, rank - 1, 1);
  DeviceBuffer scores, projected,
      scratch(2 * draft_ops::kSelectorScratch * sizeof(int)),
      result(2 * sizeof(int));
  scores.Upload(std::as_bytes(std::span(logits)));
  projected.Upload(std::as_bytes(std::span(gate)));
  draft_ops::Select(floats(scores), floats(projected), prev.data(), next.data(),
                    7, 2, static_cast<int*>(scratch.data()),
                    static_cast<int*>(result.data()), nullptr);
  int ids[2];
  Check(hipMemcpy(ids, result.data(), sizeof(ids), hipMemcpyDeviceToHost),
        "read DFlash-2 selection");
  Expect(ids[0] == int(vocab - 1) && ids[1] == 2048, "DFlash-2 selector path");
  draft_ops::Select(floats(scores), floats(projected), prev.data(), next.data(),
                    7, 2, static_cast<int*>(scratch.data()),
                    static_cast<int*>(result.data()), nullptr,
                    draft_ops::CodebookType::kBf16, true);
  Check(hipMemcpy(ids, result.data(), sizeof(ids), hipMemcpyDeviceToHost),
        "read DFlash-2 conditional probabilities");
  // Row one has winning score 17 against 16..2. Row two is 3 against
  // 2 after selecting the last vocabulary ID as predecessor.
  float mass = 1.F;
  for (int delta = 1; delta <= 15; ++delta)
    mass += std::exp(-float(delta));
  Expect(ids[0] == draft_verify::Pack(vocab - 1, 1.F / mass) &&
             ids[1] == draft_verify::Pack(2048, 1.F / (1.F + std::exp(-1.F))),
         "DFlash-2 selected transition probability");
  Expect(draft_verify::UnpackAndChoose(ids, false) == 2 &&
             ids[0] == int(vocab - 1) && ids[1] == 2048,
         "DFlash-2 confidence preserves token IDs");
  // Repeat with signed Q8_0 codebooks, including the last lane of the
  // very last block. Each 34-byte block has a binary16 scale and 32 codes.
  constexpr std::size_t book_bytes = std::size_t(vocab) * (rank / 32) * 34;
  DeviceBuffer qprev(book_bytes), qnext(book_bytes);
  for (auto* b : {&qprev, &qnext})
    Check(hipMemset(b->data(), 0, b->size()), "clear Q8_0 codebook");
  const auto set_q8 = [](DeviceBuffer& book, unsigned id, unsigned col,
                         std::int8_t code) {
    auto* block = static_cast<std::uint8_t*>(book.data()) +
                  (id * (rank / 32) + col / 32) * 34;
    constexpr std::uint16_t scale = 0x3800;  // 0.5
    Check(hipMemcpy(block, &scale, sizeof(scale), hipMemcpyHostToDevice),
          "set Q8_0 scale");
    Check(hipMemcpy(block + 2 + col % 32, &code, 1, hipMemcpyHostToDevice),
          "set Q8_0 code");
  };
  set_q8(qprev, 7, 0, -8);
  set_q8(qnext, vocab - 1, 0, -8);
  set_q8(qnext, 42, 0, -16);
  set_q8(qprev, vocab - 1, rank - 1, 2);
  set_q8(qnext, 2, rank - 1, -8);  // Would win if decoded as unsigned.
  set_q8(qnext, 2048, rank - 1, 2);
  draft_ops::Select(floats(scores), floats(projected), qprev.data(),
                    qnext.data(), 7, 2, static_cast<int*>(scratch.data()),
                    static_cast<int*>(result.data()), nullptr,
                    draft_ops::CodebookType::kQ8_0);
  Check(hipMemcpy(ids, result.data(), sizeof(ids), hipMemcpyDeviceToHost),
        "read Q8_0 DFlash-2 selection");
  Expect(ids[0] == int(vocab - 1) && ids[1] == 2048, "Q8_0 selector path");
  Expect(Throws([&] {
           draft_ops::Select(
               floats(scores), floats(projected), qprev.data(), qnext.data(), 7,
               2, static_cast<int*>(scratch.data()),
               static_cast<int*>(result.data()), nullptr,
               draft_ops::CodebookType::kQ8_0, true);
         }),
         "DFlash-2 confidence requires BF16 codebooks");
  // Invalid even if only a losing candidate has a nonfinite score. The
  // next step still has to read a valid predecessor, never the sentinel.
  set(next, 5, 0, NAN);
  logits[vocab + 5] = -2000.F;  // Keep the second row's candidates finite.
  scores.Upload(std::as_bytes(std::span(logits)));
  draft_ops::Select(floats(scores), floats(projected), prev.data(), next.data(),
                    7, 2, static_cast<int*>(scratch.data()),
                    static_cast<int*>(result.data()), nullptr);
  Check(hipMemcpy(ids, result.data(), sizeof(ids), hipMemcpyDeviceToHost),
        "read DFlash-2 invalid selection");
  Expect(ids[0] == -1 && ids[1] == 2, "DFlash-2 rejects a nonfinite score");
  draft_ops::Select(floats(scores), floats(projected), prev.data(), next.data(),
                    7, 2, static_cast<int*>(scratch.data()),
                    static_cast<int*>(result.data()), nullptr,
                    draft_ops::CodebookType::kBf16, true);
  Check(hipMemcpy(ids, result.data(), sizeof(ids), hipMemcpyDeviceToHost),
        "read DFlash-2 invalid confidence");
  Expect(ids[0] == -1 && ids[1] >= 0,
         "DFlash-2 confidence preserves the error sentinel");
}

int Main(int argc, char** argv) {
  if (argc != 3)
    throw std::invalid_argument(
        "usage: gpu_dflash_tiny_test <tiny_dflash dir> <tiny target dir>");
  TestDflash2Ops();
  const fs::path dir = argv[1];
  std::string error;
  const auto files = DflashFiles::OpenWithExpectation(dir / "tiny_dflash.gguf",
                                                      TinyConfig(), &error);
  if (!files)
    throw std::runtime_error("tiny drafter file: " + error);
  const Safetensors capture(dir / "dflash_capture_fp32.safetensors");
  std::puts("part 1: device drafter against the CPU reference");
  PartOne(*files, capture);
  if (failures) {
    std::cout << "muse_glimmer.gpu.dflash_tiny: " << failures
              << " failure(s)\n";
    return 1;
  }
  std::puts("part 2: D1 on the tiny pair through the speculation loop");
  const bool ran = PartTwo(*files, argv[2]);
  if (failures) {
    std::cout << "muse_glimmer.gpu.dflash_tiny: " << failures
              << " failure(s)\n";
    return 1;
  }
  if (!ran) {
    std::cout << "muse_glimmer.gpu.dflash_tiny: part 1 pass, part 2 not run\n";
    return 77;
  }
  std::cout << "muse_glimmer.gpu.dflash_tiny: pass\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.gpu.dflash_tiny: " << e.what() << "\n";
    return 1;
  }
}
