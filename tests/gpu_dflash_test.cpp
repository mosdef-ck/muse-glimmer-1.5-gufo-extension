// muse_glimmer.gpu.dflash (own work, MIT): the device DFlash drafter on the
// real files with the GGUF engine, through the speculation loop
// (draft/speculation.hpp). Written and compiled in the code round; it runs
// only on a gfx1151 device with about 19 GB free (labels gpu, RESOURCE_LOCK
// muse_glimmer_gpu).
//
// Inputs (tests only; exit 77 when one is unset or missing):
//   GUFO_MUSE_GLIMMER_GGUF_FILE     the main GGUF (UD-Q4_K_XL or
//                                   UD-Q6_K_XL)
//   GUFO_MUSE_GLIMMER_DFLASH        the drafter, dflash-kquant.gguf (the same
//                                   file for all three)
//   (GUFO_MUSE_GLIMMER_GGUF, the 0.3.0 directory holding the three files,
//    still works for both)
//   --ref-dir DIR  or  GUFO_MUSE_GLIMMER_Q4_REFERENCE
//                                   the capture directory of the same file
//                                   (q4v1, q6v1: ids.<case> of the 8
//                                   frozen prompts; draft_llama.json)
//   GUFO_MUSE_GLIMMER_TOKENIZER     directory with tokenizer.json and
//                                   tokenizer_config.json. The main GGUF
//                                   supplies the template and special ids.
//   GUFO_MUSE_GLIMMER_DRAFT_PROMPTS optional: draft prompt file (default
//                                   <Q4_REFERENCE>/draft_llama.json; its
//                                   runs.<name>.rendered_prompt strings were
//                                   rendered by the GGUF's chat template from
//                                   tools/reference/prompts_draft.json).
//                                   --bench can instead take the frozen prompt
//                                   JSON directly and render with this
//                                   tokenizer. No capture is required in
//                                   benchmark mode.
//
// Modes:
//   (default) gates
//     D1: on each of the 8 frozen prompts, greedy, 64 new tokens (--tokens),
//         stop ids ignored: the drafted ids at draft maxima 4 and 15 equal the
//         undrafted ids. Prints rounds, drafted, accepted and tokens/s per
//         maximum.
//     D2: on the tool-calling draft prompt at maximum 15 (256 tokens, stop at
//         end of turn): mean accepted draft tokens per round >= 4. The drafted
//         ids must also equal the undrafted ones there.
//   --bench
//     prose and tool-calling prompts at maxima 0, 3, 4, 8, 15 (256 tokens,
//     stop at end of turn): tokens/s, rounds, drafted, accepted, accepted per
//     round, and whether the ids equal the maximum-0 run. Fail on ID drift.
//   --embed normed   the block's input rows are the target's normed layer-0
//                    rows (DraftHost::EmbedRows) instead of the raw
//                    token_embd rows llama.cpp reads (the D2 hypothesis to try
//                    when acceptance is low; docs/HARDWARE.md).
//   --kv f32         FP32 drafter K/V instead of binary16.
//   --q4-kv          fractional 4-bit KV on global attention layers.
//   --w4a8           dynamic INT8 activations on the 1.5 Q4_K target.
//   --dump FILE      save prompt and generated IDs from --bench as safetensors.
//   --bench-case NAME  select prose or toolcall for focused comparisons.
//   --bench-max N    benchmark 0 and the requested maxima (1..15, repeatable).
//   --tokens N       new tokens per D1 run (default 64).
//   --d2 report      print the D2 figure without gating on it (the ladder
//                    payload uses it for the Q6 file: D2 is a statement
//                    about the drafter's acceptance, and is not one of the
//                    per-file gates of the quantization ladder; default gate).
//   --ref-dir DIR    the capture directory (else
//   GUFO_MUSE_GLIMMER_Q4_REFERENCE).
//
// Package M4 (verify):
//   --host-taps      replay served verification with the original host transfer
//   --narrow on|off|both  the narrow launch widths (GgufEngineOptions and
//                    HipDrafterOptions narrow_rows: 2 to 8 rows at widths 4
//                    and 8). The gates run D1 and D2 with each route given
//                    (default both: off, then on; the drafted ids must equal
//                    the undrafted ids of the off route); --bench runs the
//                    table per route (default off).
//   --profile        the round profile (gguf/round_profile.hpp) of every
//                    drafted run: per round the verify forward (projections
//                    and attention apart), the verify head, the drafter's
//                    embedding rows, block pass and head, the context
//                    appends, and the host's share; target passes per round
//                    and their rows. Synchronises around every stage, so the
//                    tokens/s of a profiled run are lower.
//   --loop test|served  the loop: draft/speculation.hpp (test, default) or
//                    the provider's own (Session, gguf::SpecDecoder,
//                    gguf::DrafterSource; what serve runs).
//   --adaptive       --muse-draft-adaptive: choose a verification prefix
//                    from confidence on narrow 1.5 INT4. Otherwise limit
//                    the next round to min(max, 2 x accepted + 3).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "muse_glimmer/draft/dflash_files.hpp"
#include "muse_glimmer/draft/hip/hip_drafter.hpp"
#include "muse_glimmer/draft/speculation.hpp"
#include "muse_glimmer/gguf/drafter_source.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/hip/gguf_engine_hip.hpp"
#include "muse_glimmer/gguf/round_profile.hpp"
#include "muse_glimmer/gguf/spec_decoder.hpp"
#include "muse_glimmer/session.hpp"
#include "muse_glimmer/tokenizer.hpp"
#include "tests/support/capture_io.hpp"
#include "tests/support/muse_files_env.hpp"

namespace {
namespace fs = std::filesystem;
namespace s = gufo::sampling;
using namespace muse_glimmer;
using Clock = std::chrono::steady_clock;

constexpr double kD2Gate = 4.0;
int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

void Log(std::string_view line) {
  std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()), line.data());
}

enum class Narrow { kDefault, kOff, kOn, kBoth };

struct Args {
  std::string
      ref_dir;  // --ref-dir: the llama.cpp capture of the file under test
  bool bench = false;
  bool w4a8 = false;
  bool q4_kv = false;
  bool host_taps = false;
  std::string dump;
  std::vector<std::size_t> bench_max;
  std::string bench_case;
  bool d2_gate = true;  // --d2 report: print the D2 figure without gating on it
  DraftEmbedding embedding = DraftEmbedding::kRaw;
  bool kv_fp32 = false;
  std::size_t tokens = 64;
  Narrow narrow = Narrow::kDefault;  // M4
  bool profile = false;
  bool served = false;
  bool adaptive = false;
};

Args Parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--bench") {
      a.bench = true;
    } else if (arg == "--q4-kv") {
      a.q4_kv = true;
    } else if (arg == "--w4a8") {
      a.w4a8 = true;
    } else if (arg == "--dump") {
      a.dump = value();
    } else if (arg == "--bench-case") {
      a.bench_case = value();
      if (a.bench_case != "prose" && a.bench_case != "toolcall")
        throw std::invalid_argument("--bench-case expects prose or toolcall");
    } else if (arg == "--bench-max") {
      const auto n = value();
      std::size_t used = 0;
      const auto limit = std::stoul(n, &used);
      if (used != n.size() || limit < 1 || limit > 15)
        throw std::invalid_argument("--bench-max expects 1..15");
      if (std::find(a.bench_max.begin(), a.bench_max.end(), limit) ==
          a.bench_max.end())
        a.bench_max.push_back(limit);
    } else if (arg == "--embed") {
      const auto v = value();
      if (v == "raw")
        a.embedding = DraftEmbedding::kRaw;
      else if (v == "normed")
        a.embedding = DraftEmbedding::kHostContract;
      else
        throw std::invalid_argument("--embed raw|normed");
    } else if (arg == "--kv") {
      const auto v = value();
      if (v != "f16" && v != "f32")
        throw std::invalid_argument("--kv f16|f32");
      a.kv_fp32 = v == "f32";
    } else if (arg == "--tokens") {
      a.tokens = std::stoul(value());
    } else if (arg == "--d2") {
      const auto v = value();
      if (v != "gate" && v != "report")
        throw std::invalid_argument("--d2 gate|report");
      a.d2_gate = v == "gate";
    } else if (arg == "--ref-dir") {
      a.ref_dir = value();
    } else if (arg == "--host-taps") {
      a.host_taps = true;
    } else if (arg == "--narrow") {
      const auto v = value();
      if (v == "on")
        a.narrow = Narrow::kOn;
      else if (v == "off")
        a.narrow = Narrow::kOff;
      else if (v == "both")
        a.narrow = Narrow::kBoth;
      else
        throw std::invalid_argument("--narrow on|off|both");
    } else if (arg == "--profile") {
      a.profile = true;
    } else if (arg == "--loop") {
      const auto v = value();
      if (v != "test" && v != "served")
        throw std::invalid_argument("--loop test|served");
      a.served = v == "served";
    } else if (arg == "--adaptive") {
      a.adaptive = true;
    } else {
      throw std::invalid_argument("unknown argument " + arg);
    }
  }
  if ((!a.dump.empty() || !a.bench_max.empty() || !a.bench_case.empty()) &&
      !a.bench)
    throw std::invalid_argument(
        "--dump, --bench-case and --bench-max require --bench");
  return a;
}

struct Run {
  std::vector<std::int32_t> ids;
  SpeculationCounters counters;
  double prefill_seconds = 0.0;
  double seconds = 0.0;
  double TokensPerSecond() const {
    return seconds > 0 ? static_cast<double>(ids.size()) / seconds : 0.0;
  }
  double AcceptedPerRound() const {
    return counters.rounds ? static_cast<double>(counters.accepted) /
                                 static_cast<double>(counters.rounds)
                           : 0.0;
  }
};

struct Setup {
  GgufEngine* engine = nullptr;
  HipDrafter* drafter = nullptr;
  std::vector<std::uint32_t> taps;
  std::vector<std::int32_t> stop_ids;
  std::size_t valid_vocab = 0;
  // M4 (verify)
  RoundProfile* profile = nullptr;  // also set in both models' options
  bool served = false;
  bool adaptive = false;
};

// M4: the provider's loop (runner.cpp DecodeStep without the host): Session,
// gguf::SpecDecoder and the drafter seam gguf::DrafterSource.
Run GenerateServed(const Setup& setup, const std::vector<std::int32_t>& prompt,
                   std::size_t draft_max, std::size_t tokens,
                   bool stop_at_eos) {
  Session session(*setup.engine, setup.stop_ids);
  gguf::DrafterSource source(*setup.drafter, *setup.engine);
  if (draft_max)
    session.SetObserver(&source);
  gguf::SpecDecoder decoder(
      session, draft_max ? &source : nullptr,
      gguf::StepConfig{draft_max, setup.valid_vocab, stop_at_eos});
  decoder.SetAdaptive(setup.adaptive);
  decoder.SetProfile(setup.profile);
  session.Reset();
  Prompt p;
  p.ids = prompt;
  Run run;
  auto start = Clock::now();
  session.Prefill(p, {});
  setup.engine->Synchronize();
  run.prefill_seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  s::SamplingConfig greedy;
  s::SamplerState sampler(greedy);
  start = Clock::now();
  while (run.ids.size() < tokens) {
    const auto out = decoder.Step(tokens - run.ids.size(), sampler, {});
    for (const auto& pick : out.selections) {
      sampler.Accept(static_cast<s::TokenId>(pick.token));
      run.ids.push_back(pick.token);
    }
    if (!out.draft_rounds)
      ++run.counters.steps;
    run.counters.rounds += out.draft_rounds;
    run.counters.drafted += out.draft_tokens;
    run.counters.accepted += out.draft_accepted_tokens;
    if (out.stop)
      break;
  }
  setup.engine->Synchronize();
  run.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  session.SetObserver(nullptr);
  return run;
}

Run Generate(const Setup& setup, const std::vector<std::int32_t>& prompt,
             std::size_t draft_max, std::size_t tokens, bool stop_at_eos) {
  if (setup.profile)
    setup.profile->Reset();
  if (setup.served)
    return GenerateServed(setup, prompt, draft_max, tokens, stop_at_eos);
  SpeculationOptions options;
  options.draft_max = draft_max;
  options.adaptive = setup.adaptive;
  options.profile = setup.profile;
  Speculator spec(*setup.engine, draft_max ? setup.drafter : nullptr,
                  draft_max ? setup.engine : nullptr, setup.taps,
                  setup.stop_ids, options);
  Prompt p;
  p.ids = prompt;
  Run run;
  auto start = Clock::now();
  spec.Prefill(p, {});
  setup.engine->Synchronize();
  run.prefill_seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  s::SamplingConfig greedy;
  s::SamplerState sampler(greedy);
  GenerationOptions generation;
  generation.max_tokens = tokens;
  generation.valid_vocab = setup.valid_vocab;
  generation.stop_at_eos = stop_at_eos;
  start = Clock::now();
  const auto result = spec.Generate(sampler, generation, {}, {});
  setup.engine->Synchronize();
  run.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  run.ids = result.tokens;
  run.counters = spec.counters();
  return run;
}

void Print(const char* prompt, std::size_t max, const Run& run, bool equal,
           const RoundProfile* profile = nullptr) {
  if (profile && profile->rounds)
    std::printf("%s", profile->Describe().c_str());
  std::printf(
      "  %-10s max %2zu: %3zu tokens, %7.2f tokens/s (prefill %.2f s), rounds "
      "%4llu, drafted %5llu, accepted %5llu (%.2f per round), steps %4llu, "
      "ids %s\n",
      prompt, max, run.ids.size(), run.TokensPerSecond(), run.prefill_seconds,
      static_cast<unsigned long long>(run.counters.rounds),
      static_cast<unsigned long long>(run.counters.drafted),
      static_cast<unsigned long long>(run.counters.accepted),
      run.AcceptedPerRound(),
      static_cast<unsigned long long>(run.counters.steps),
      equal ? "equal to max 0" : "DIFFERENT from max 0");
}

gufo::json::Value LoadJson(const fs::path& path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot read " + path.filename().string());
  return gufo::json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
}

std::vector<std::int32_t> DraftPrompt(const gufo::json::Value& root,
                                      const std::string& name,
                                      const Tokenizer& tokenizer) {
  if (const auto* prompts = root.find("draft_prompts")) {
    for (const auto& prompt : prompts->items()) {
      if (prompt.member_str("name") != name)
        continue;
      auto context = prompt;
      context["current_date"] = root.member_str("current_date");
      context["add_generation_prompt"] = true;
      return tokenizer.Encode(tokenizer.RenderChatJson(context.dump()), false);
    }
    throw std::runtime_error("missing draft prompt " + name);
  }
  const auto* runs = root.find("runs");
  const auto* run = runs ? runs->find(name) : nullptr;
  const auto* rendered = run ? run->find("rendered_prompt") : nullptr;
  if (!rendered || !rendered->is_string())
    throw std::runtime_error("draft prompt file has no runs." + name +
                             ".rendered_prompt");
  // The template output carries its own special tokens: no BOS added here.
  return tokenizer.Encode(rendered->str(), false);
}

int Main(int argc, char** argv) {
  const auto args = Parse(argc, argv);
  const char* ref_env = !args.ref_dir.empty()
                            ? args.ref_dir.c_str()
                            : std::getenv("GUFO_MUSE_GLIMMER_Q4_REFERENCE");
  const char* tok_env = std::getenv("GUFO_MUSE_GLIMMER_TOKENIZER");
  const char* prompts_env = std::getenv("GUFO_MUSE_GLIMMER_DRAFT_PROMPTS");
  const bool needs_reference = !args.bench || !prompts_env || !*prompts_env;
  if (!muse_test::AnyMainConfigured() ||
      (needs_reference && (!ref_env || !*ref_env)) || !tok_env || !*tok_env) {
    std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE (or GUFO_MUSE_GLIMMER_GGUF), "
                 "--ref-dir (or GUFO_MUSE_GLIMMER_Q4_REFERENCE) and "
                 "GUFO_MUSE_GLIMMER_TOKENIZER must be set; skipped\n";
    return 77;
  }
  fs::path reference = ref_env ? ref_env : "";
  if (!fs::is_directory(reference))
    reference = reference.parent_path();
  const fs::path capture_path = reference / "capture.safetensors";
  const fs::path prompts_path = prompts_env && *prompts_env
                                    ? fs::path(prompts_env)
                                    : reference / "draft_llama.json";
  auto main_file = muse_test::MainFileVariable();
  if (!main_file)
    main_file = FindMainGguf(*muse_test::DirectoryVariable());
  const auto draft_variable = muse_test::DflashFile(main_file);
  if (!draft_variable) {
    std::cout << "dflash-kquant.gguf is missing (GUFO_MUSE_GLIMMER_DFLASH); "
                 "skipped\n";
    return 77;
  }
  const fs::path draft_file = *draft_variable;
  std::vector<fs::path> inputs{prompts_path, draft_file};
  if (!args.bench)
    inputs.push_back(capture_path);
  for (const auto& needed : inputs)
    if (!fs::exists(needed)) {
      std::cout << needed.filename().string() << " is missing; skipped\n";
      return 77;
    }
  if (!main_file) {
    std::cout << "no muse-glimmer GGUF in the directory; skipped\n";
    return 77;
  }

  const auto files = OpenGgufFiles(*main_file);
  // Match the GGUF provider, including installs with only the tokenizer pair.
  // Keep the full-directory path for legacy captures without a GGUF template.
  const GgufTokenizerSource source{files.chat_template,
                                   files.config.bos,
                                   {files.config.eos, files.config.eot}};
  const Tokenizer tokenizer = files.chat_template.empty()
                                  ? Tokenizer(tok_env)
                                  : Tokenizer(tok_env, source);
  const auto draft_prompts = LoadJson(prompts_path);
  const auto prose = DraftPrompt(draft_prompts, "prose", tokenizer);
  const auto tool = DraftPrompt(draft_prompts, "toolcall", tokenizer);
  std::string error;
  const auto draft_files = DflashFiles::Open(draft_file, &error);
  if (!draft_files)
    throw std::runtime_error("drafter file: " + error);

  // M4 (verify): the round profile and the launch routes.
  RoundProfile profile;
  RoundProfile* const profiled = args.profile ? &profile : nullptr;
  GgufEngineOptions engine_options;
  engine_options.log = Log;
  engine_options.profile = profiled;
  engine_options.w4a8 = args.w4a8;
  engine_options.q4_kv = args.q4_kv;
  auto engine = GgufEngine::Open(files, engine_options);
  HipDrafterOptions draft_options;
  draft_options.context = engine->ContextLimit();
  draft_options.kv_fp32 = args.kv_fp32;
  draft_options.device_taps = !args.host_taps;
  // Phase 4: the drafter mirrors the target's W4A8 choice.
  draft_options.w4a8 = args.w4a8;
  draft_options.embedding = args.embedding;
  draft_options.log = Log;
  draft_options.profile = profiled;
  auto drafter = HipDrafter::Open(*draft_files, draft_options);
  std::printf(
      "drafter: %s embedding rows, %s K/V, claim %llu bytes, load %.1f s; "
      "device free %zu of %zu bytes after both models\n",
      args.embedding == DraftEmbedding::kRaw ? "raw" : "normed",
      args.kv_fp32 ? "FP32" : "binary16",
      static_cast<unsigned long long>(drafter->report().claim.Total()),
      drafter->report().load_seconds, drafter->report().device_free_after,
      drafter->report().device_total);

  Setup setup;
  setup.engine = engine.get();
  setup.drafter = drafter.get();
  setup.taps = draft_files->config().TapLayers();
  setup.stop_ids = source.stop_ids;
  setup.valid_vocab = tokenizer.VocabularySize();
  setup.profile = profiled;
  setup.served = args.served;
  setup.adaptive = args.adaptive;

  const auto narrow = args.narrow != Narrow::kDefault ? args.narrow
                      : args.bench                    ? Narrow::kOff
                                                      : Narrow::kBoth;
  std::vector<bool> routes;
  if (narrow != Narrow::kOn)
    routes.push_back(false);
  if (narrow != Narrow::kOff)
    routes.push_back(true);
  const auto use_route = [&](bool on) {
    engine->SetNarrowRows(on);
    drafter->SetNarrowRows(on);
    std::printf("route: narrow rows %s, %s loop%s%s\n", on ? "on" : "off",
                args.served ? "served" : "test",
                args.adaptive ? ", adaptive drafting" : "",
                args.profile ? ", profiled" : "");
  };

  if (args.bench) {
    testing::SafetensorsWriter writer;
    auto limits = args.bench_max;
    if (limits.empty())
      limits = {3, 4, 8, 15};
    limits.insert(limits.begin(), 0);
    using Named = std::pair<const char*, const std::vector<std::int32_t>*>;
    for (const bool on : routes) {
      use_route(on);
      for (const auto& [name, ids] :
           {Named{"prose", &prose}, Named{"toolcall", &tool}}) {
        if (!args.bench_case.empty() && args.bench_case != name)
          continue;
        std::vector<std::int32_t> plain;
        const std::string key = std::string(on ? "narrow." : "wide.") + name;
        if (!args.dump.empty())
          writer.Ints("ids." + key, {ids->size()}, *ids);
        for (const auto max : limits) {
          const auto run = Generate(setup, *ids, max, 256, true);
          if (!args.dump.empty())
            writer.Ints("greedy." + key + "." + std::to_string(max),
                        {run.ids.size()}, run.ids);
          if (max == 0)
            plain = run.ids;
          Print(name, max, run, run.ids == plain, profiled);
          Expect(!run.ids.empty() && run.ids == plain,
                 std::string(name) + ": empty or mismatched generated IDs");
          if (max && plain.size() > 1)
            Expect(run.counters.drafted > 0, std::string(name) + ": no drafts");
        }
      }
    }
    if (!args.dump.empty())
      writer.Write(args.dump);
    return failures ? 1 : 0;
  }

  // D1 on the frozen prompts, per route; every drafted run against the
  // undrafted ids of the first route.
  const testing::Safetensors capture(capture_path);
  std::vector<std::string> cases;
  for (const auto& name : capture.Names("greedy.")) {
    const auto c = name.substr(std::string("greedy.").size());
    if (c != "image" && capture.Has("ids." + c))
      cases.push_back(c);
  }
  Expect(!cases.empty(), "the capture holds no prompt");
  std::map<std::string, std::vector<std::int32_t>> first_route;
  for (const bool on : routes) {
    use_route(on);
    const std::string route = on ? " (narrow on)" : " (narrow off)";
    SpeculationCounters totals4, totals15;
    double seconds0 = 0, seconds4 = 0, seconds15 = 0;
    std::size_t tokens0 = 0, tokens4 = 0, tokens15 = 0;
    std::size_t equal = 0;
    for (const auto& c : cases) {
      const auto ids = capture.Ints("ids." + c);
      const auto plain = Generate(setup, ids, 0, args.tokens, false);
      const auto& want = first_route.try_emplace(c, plain.ids).first->second;
      Print(c.c_str(), 0, plain, plain.ids == want);
      Expect(plain.ids == want,
             "D1" + route + ": " + c + ": undrafted ids differ between routes");
      const auto d4 = Generate(setup, ids, 4, args.tokens, false);
      Print(c.c_str(), 4, d4, d4.ids == want, profiled);
      const auto d15 = Generate(setup, ids, 15, args.tokens, false);
      Print(c.c_str(), 15, d15, d15.ids == want, profiled);
      const bool same = d4.ids == want && d15.ids == want;
      equal += same ? 1 : 0;
      Expect(same, "D1" + route + ": " + c +
                       ": drafted ids differ from the undrafted ids");
      for (const auto& [total, run] :
           {std::pair{&totals4, &d4}, std::pair{&totals15, &d15}}) {
        total->rounds += run->counters.rounds;
        total->drafted += run->counters.drafted;
        total->accepted += run->counters.accepted;
      }
      seconds0 += plain.seconds;
      seconds4 += d4.seconds;
      seconds15 += d15.seconds;
      tokens0 += plain.ids.size();
      tokens4 += d4.ids.size();
      tokens15 += d15.ids.size();
    }
    std::printf(
        "D1%s: %zu of %zu prompts identical at maxima 4 and 15 (%zu new "
        "tokens each)\n",
        route.c_str(), equal, cases.size(), args.tokens);
    std::printf(
        "D1 totals%s: max 0 %.2f tokens/s; max 4 %.2f tokens/s, rounds "
        "%llu, drafted %llu, accepted %llu; max 15 %.2f tokens/s, "
        "rounds %llu, drafted %llu, accepted %llu\n",
        route.c_str(), tokens0 / std::max(seconds0, 1e-9),
        tokens4 / std::max(seconds4, 1e-9),
        static_cast<unsigned long long>(totals4.rounds),
        static_cast<unsigned long long>(totals4.drafted),
        static_cast<unsigned long long>(totals4.accepted),
        tokens15 / std::max(seconds15, 1e-9),
        static_cast<unsigned long long>(totals15.rounds),
        static_cast<unsigned long long>(totals15.drafted),
        static_cast<unsigned long long>(totals15.accepted));

    // D2 on the tool-calling prompt.
    const auto tool_plain = Generate(setup, tool, 0, 256, true);
    const auto& tool_want =
        first_route.try_emplace("toolcall", tool_plain.ids).first->second;
    const auto tool15 = Generate(setup, tool, 15, 256, true);
    Print("toolcall", 0, tool_plain, tool_plain.ids == tool_want);
    Print("toolcall", 15, tool15, tool15.ids == tool_want, profiled);
    Expect(
        tool_plain.ids == tool_want,
        "D1 (tool prompt)" + route + ": undrafted ids differ between routes");
    Expect(tool15.ids == tool_want, "D1 (tool prompt)" + route +
                                        ": drafted ids differ from the "
                                        "undrafted ids");
    const double per_round = tool15.AcceptedPerRound();
    std::printf(
        "D2%s: mean accepted draft tokens per round %.2f (gate >= %.1f) "
        "-> %s\n",
        route.c_str(), per_round, kD2Gate,
        per_round >= kD2Gate ? "pass" : "fail");
    Expect(!args.d2_gate || per_round >= kD2Gate,
           "D2" + route +
               ": mean accepted per round below the gate (docs/HARDWARE.md, "
               "drafter section: try --embed normed first)");
  }
  if (failures) {
    std::cout << "muse_glimmer.gpu.dflash: " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.dflash: pass\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Main(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "muse_glimmer.gpu.dflash: " << e.what() << "\n";
    return 1;
  }
}
