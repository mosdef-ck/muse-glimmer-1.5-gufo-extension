// muse_glimmer.gpu.q4_kernels (own work, MIT): gate K2 and the per-row
// invariance of the vendored K-quant kernels, on the real GGUF
// (GUFO_MUSE_GLIMMER_GGUF_FILE: the main GGUF, UD-Q4_K_XL
// or UD-Q6_K_XL; or GUFO_MUSE_GLIMMER_GGUF, the 0.3.0 directory; exit 77 when
// neither is set). Written and compiled in the code round; it runs only on a
// gfx1151 device (labels gpu, RESOURCE_LOCK muse_glimmer_gpu), with under
// 1 GB of device memory.
//
// For one tensor of every (type, shape) class of the file (all its rows; for
// output.weight 64 rows), with a fixed FP32 input of 64 rows:
//   K2      the sixteen-row kernel's products for the first 16 input rows
//           against a double-precision product of the exact CPU
//           dequantization (vendored ggml_dequant), relative L2 <= 1e-5;
//   G-inv   the same input row placed at another position of the group,
//           among other rows, gives the same bits;
//   grouped the four-group launch of all 64 rows against four single-group
//           launches: bits equal (the condition of GgufEngineOptions::grouped);
//   GEMV    the single-row GEMV against row 0 of the sixteen-row kernel: bits
//           equal (the condition of GgufEngineOptions::gemv_decode), and K2
//           against the oracle. These two are gates (plan 1.1, "K2"), and the
//           class list printed at the end names every (type, shape) class
//           the file holds and whether each ran in all three routes.
// 64 rows of token_embd: the device dequantization equals the CPU's (K2,
// relative L2 <= 1e-5; bit equality reported) and the device embedding
// (dequantization + weightless norm) is within 1e-6 of a double norm.
//
// Package M4 (verify), per class and narrow width:
//   narrow  the route of 2 to 9 rows (gguf_ops::KQuantMatmul with
//           MatmulRoute{gemv, narrow}: widths 4, 8 and Q4_K 5, 9;
//           small_batch_rows_wave64 kernels) gives the bits of the same rows
//           of the sixteen-row launch; prints "narrow bits same" per class
//           and width (the condition for gguf_plan::kNarrowRowsDefault).
//           output.weight is checked on a 64-row slice (the general shape)
//           and on its first 65536 rows (the head shape, m >= 65536);
//   timing  device time per launch at 1, 4, 5, 8, 9 and 16 rows per
//           class, and the sum over the model's projections: the expected
//           time of one target pass per launch width (informational).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "muse_glimmer/draft/hip/draft_ops.hpp"
#include "muse_glimmer/gguf/components.hpp"
#include "muse_glimmer/gguf/gguf_config.hpp"
#include "muse_glimmer/gguf/gguf_files.hpp"
#include "muse_glimmer/gguf/gguf_plan.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"
#include "muse_glimmer/gguf/hip/w4a8_kernels.hpp"
#include "tests/support/muse_files_env.hpp"
#include "third_party/gufo-qwen-kernels/ggml_dequant.hpp"

namespace {
using namespace muse_glimmer;
namespace oracle = muse_glimmer::gufo_quant;

constexpr double kK2 = 1e-5;
int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

void Hip(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
}

class Device {
public:
  explicit Device(std::size_t bytes) {
    Hip(hipMalloc(&data_, std::max<std::size_t>(bytes, 4)), "hipMalloc");
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void Put(const void* host, std::size_t bytes) {
    Hip(hipMemcpy(data_, host, bytes, hipMemcpyHostToDevice), "upload");
  }
  template<typename T>
  std::vector<T> Get(std::size_t count) const {
    std::vector<T> out(count);
    Hip(hipDeviceSynchronize(), "synchronize");
    Hip(hipMemcpy(out.data(), data_, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return out;
  }
  float* f() { return static_cast<float*>(data_); }
  void* data() { return data_; }

private:
  void* data_ = nullptr;
};

void Dequantize(QuantType type, const std::uint8_t* row, float* out,
                std::size_t k) {
  switch (type) {
    case QuantType::kQ8_0:
      return oracle::DequantizeQ8_0(row, out, k);
    case QuantType::kQ4_K:
      return oracle::DequantizeQ4_K(row, out, k);
    case QuantType::kQ5_K:
      return oracle::DequantizeQ5_K(row, out, k);
    case QuantType::kQ6_K:
      return oracle::DequantizeQ6_K(row, out, k);
    default:
      break;
  }
  throw std::invalid_argument("not a block type");
}

std::vector<float> Input(std::size_t rows, std::size_t k, std::uint64_t seed) {
  std::vector<float> x(rows * k);
  std::uint64_t s = seed;
  for (auto& v : x) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    // Roughly the scale of a normed activation.
    v = static_cast<float>(
        static_cast<double>(s >> 11) / 9007199254740992.0 * 4.0 - 2.0);
  }
  return x;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double RelL2(const std::vector<float>& got, const std::vector<double>& want) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    diff += d * d;
    norm += want[i] * want[i];
  }
  return std::sqrt(diff / norm);
}

std::vector<std::uint8_t> Read(std::ifstream& input, const GgufTensor& t,
                               std::size_t first, std::size_t rows) {
  std::vector<std::uint8_t> bytes(rows * t.row_bytes());
  input.seekg(static_cast<std::streamoff>(t.offset + first * t.row_bytes()));
  input.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  if (!input)
    throw std::runtime_error("short read of " + t.name);
  return bytes;
}

// ---- M4 (verify) ----
// Device milliseconds of one call of `launch` (median of five, after one
// warm-up).
template<class F>
double Milliseconds(const F& launch) {
  hipEvent_t start = nullptr, stop = nullptr;
  Hip(hipEventCreate(&start), "hipEventCreate");
  Hip(hipEventCreate(&stop), "hipEventCreate");
  launch();
  std::vector<float> times;
  for (int i = 0; i < 5; ++i) {
    Hip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    Hip(hipEventRecord(stop, nullptr), "hipEventRecord");
    Hip(hipEventSynchronize(stop), "hipEventSynchronize");
    float ms = 0.F;
    Hip(hipEventElapsedTime(&ms, start, stop), "hipEventElapsedTime");
    times.push_back(ms);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(times.begin(), times.end());
  return times[2];
}

// Device time per requested row count. Non-Q4_K pads 5/9 to 8/16.
struct Widths {
  double ms[6] = {};
};
constexpr std::size_t kWidths[6] = {1, 4, 8, 16, 5, 9};

// Every row count 2..9 of the narrow route against the sixteen-row launch
// (`group`: its 16 x m outputs for the input in `dx`), then the timings.
Widths Narrow(const std::string& label, QuantType type, void* w, Device& dx,
              const std::vector<float>& group, std::size_t m, std::size_t k) {
  Device y(16 * m * 4);
  bool same[2] = {true, true};  // widths 4 and 8
  for (std::size_t rows = 2; rows <= 8; ++rows) {
    if (type == QuantType::kQ4_K && rows == 5)
      continue;  // checked separately below, including the first unused row
    gguf_ops::KQuantMatmul(type, w, dx.f(), y.f(), m, k, rows,
                           gguf_ops::MatmulRoute{true, true, false}, nullptr);
    const auto out = y.Get<float>(rows * m);
    if (std::memcmp(out.data(), group.data(), rows * m * 4) != 0)
      same[rows > 4 ? 1 : 0] = false;
  }
  for (std::size_t i = 0; i < 2; ++i) {
    const auto width = i ? 8 : 4;
    Expect(same[i], label + ": width " + std::to_string(width) +
                        " gives other bits than the sixteen-row launch");
    std::printf("%-40s %6zu x %5zu %s width %zu: narrow bits %s\n",
                label.c_str(), m, k, std::string(QuantTypeName(type)).c_str(),
                static_cast<std::size_t>(width), same[i] ? "same" : "DIFFER");
  }
  Widths t;
  t.ms[0] = Milliseconds(
      [&] { gguf_ops::Gemv(type, w, dx.f(), y.f(), m, k, nullptr); });
  t.ms[1] = Milliseconds(
      [&] { gguf_ops::KQuantRows(type, w, dx.f(), y.f(), m, k, 4, nullptr); });
  t.ms[2] = Milliseconds(
      [&] { gguf_ops::KQuantRows(type, w, dx.f(), y.f(), m, k, 8, nullptr); });
  t.ms[3] = Milliseconds([&] {
    gguf_ops::KQuantMatmul(type, w, dx.f(), y.f(), m, k, 16, false, nullptr);
  });
  for (std::size_t i = 4; i < 6; ++i) {
    const auto rows = kWidths[i];
    const auto padded = rows == 5 ? 2 : 3;
    const auto launch = [&] {
      gguf_ops::KQuantMatmul(type, w, dx.f(), y.f(), m, k, rows,
                             gguf_ops::MatmulRoute{true, true, false}, nullptr);
    };
    Hip(hipMemset(y.data(), 0, 16 * m * sizeof(float)), "clear output");
    launch();
    if (type != QuantType::kQ4_K) {
      const auto count = kWidths[padded] * m;
      const auto out = y.Get<float>(count);
      Expect(std::memcmp(out.data(), group.data(), count * sizeof(float)) == 0,
             label + ": non-Q4_K padded launch differs at " +
                 std::to_string(rows) + " rows");
      t.ms[i] = t.ms[padded];
      continue;
    }
    const auto out = y.Get<float>((rows + 1) * m);
    const bool equal =
        std::memcmp(out.data(), group.data(), rows * m * sizeof(float)) == 0;
    Expect(equal, label + ": Q4_K width " + std::to_string(rows) +
                      " differs from the sixteen-row launch");
    Expect(
        std::all_of(out.end() - m, out.end(), [](float v) { return v == 0; }),
        label + ": Q4_K wrote a padding row");
    t.ms[i] = Milliseconds(launch);
    std::printf(
        "%-40s %6zu x %5zu Q4_K width %zu: narrow bits %s, "
        "%.3f ms vs padded %.3f ms\n",
        label.c_str(), m, k, rows, equal ? "same" : "DIFFER", t.ms[i],
        t.ms[padded]);
  }
  std::printf(
      "%-40s timing: 1 row %.3f ms, 4 rows %.3f ms, 8 rows %.3f ms, "
      "16 rows %.3f ms\n",
      label.c_str(), t.ms[0], t.ms[1], t.ms[2], t.ms[3]);
  return t;
}

// output.weight at the head shape: its first rows (at least 65536, so the
// narrow launcher picks the head geometry), sixteen-row launch against the
// narrow route; the time scaled to all rows.
Widths HeadSlice(const GgufTensor& t, std::ifstream& input) {
  const std::size_t m = std::min<std::size_t>(t.rows(), 65536);
  const std::size_t k = t.cols();
  const auto bytes = Read(input, t, 0, m);
  Device w(bytes.size()), dx(16 * k * 4), y16(16 * m * 4);
  w.Put(bytes.data(), bytes.size());
  const auto x = Input(16, k, 0xC0FFEEULL ^ k);
  dx.Put(x.data(), x.size() * 4);
  gguf_ops::KQuantMatmul(t.type, w.data(), dx.f(), y16.f(), m, k, 16, false,
                         nullptr);
  const auto group = y16.Get<float>(16 * m);
  auto widths = Narrow("output.weight rows 0.." + std::to_string(m - 1), t.type,
                       w.data(), dx, group, m, k);
  for (auto& ms : widths.ms)
    ms *= static_cast<double>(t.rows()) / static_cast<double>(m);
  return widths;
}
// ---- end M4 (verify) ----

Widths Matrix(const std::string& label, const GgufTensor& t,
              const std::vector<std::uint8_t>& bytes, std::size_t m) {
  const std::size_t k = t.cols();
  const auto row_bytes = t.row_bytes();
  Device w(bytes.size());
  w.Put(bytes.data(), bytes.size());
  const auto x = Input(64, k, 0x5DEECE66DULL ^ k ^ m);
  Device dx(x.size() * 4), y16(16 * m * 4), y64(64 * m * 4), y64g(64 * m * 4),
      moved_x(16 * k * 4), moved_y(16 * m * 4), gemv_y(m * 4);
  dx.Put(x.data(), x.size() * 4);
  // K2: the first 16 rows, one group.
  gguf_ops::KQuantMatmul(t.type, w.data(), dx.f(), y16.f(), m, k, 16, false,
                         nullptr);
  const auto got = y16.Get<float>(16 * m);
  std::vector<double> want(16 * m);
  std::vector<float> wrow(k);
  for (std::size_t o = 0; o < m; ++o) {
    Dequantize(t.type, bytes.data() + o * row_bytes, wrow.data(), k);
    for (std::size_t r = 0; r < 16; ++r) {
      double sum = 0.0;
      for (std::size_t i = 0; i < k; ++i)
        sum += static_cast<double>(wrow[i]) * x[r * k + i];
      want[r * m + o] = sum;
    }
  }
  const double k2 = RelL2(got, want);
  Expect(k2 <= kK2, label + ": K2 relative L2 " + std::to_string(k2));

  // G-inv: input row 3 placed at position 11 among other rows.
  auto moved = Input(16, k, 0xA5A5ULL ^ k);
  std::copy(x.begin() + 3 * k, x.begin() + 4 * k, moved.begin() + 11 * k);
  moved_x.Put(moved.data(), moved.size() * 4);
  gguf_ops::KQuantMatmul(t.type, w.data(), moved_x.f(), moved_y.f(), m, k, 16,
                         false, nullptr);
  const auto moved_out = moved_y.Get<float>(16 * m);
  const bool independent =
      std::memcmp(moved_out.data() + 11 * m, got.data() + 3 * m, m * 4) == 0;
  Expect(independent, label + ": a row's bits depend on its group position");

  // Info: four groups in one launch against single-group launches.
  gguf_ops::KQuantMatmul(t.type, w.data(), dx.f(), y64.f(), m, k, 64, false,
                         nullptr);
  gguf_ops::KQuantMatmul(t.type, w.data(), dx.f(), y64g.f(), m, k, 64, true,
                         nullptr);
  const auto single = y64.Get<float>(64 * m);
  const auto grouped = y64g.Get<float>(64 * m);
  const bool first_group =
      std::memcmp(single.data(), got.data(), 16 * m * 4) == 0;
  Expect(first_group, label +
                          ": the same group gives different bits in a "
                          "64-row call");
  // Info: the single-row GEMV against row 0 of the batch kernel.
  gguf_ops::Gemv(t.type, w.data(), dx.f(), gemv_y.f(), m, k, nullptr);
  const auto gemv = gemv_y.Get<float>(m);
  const bool gemv_same = std::memcmp(gemv.data(), got.data(), m * 4) == 0;
  const bool grouped_same = SameBits(single, grouped);
  // K2 of the GEMV route against the same double-precision oracle (row 0).
  const std::vector<double> want_row0(want.begin(), want.begin() + m);
  const double gemv_k2 = RelL2(gemv, want_row0);
  Expect(gemv_k2 <= kK2,
         label + ": GEMV K2 relative L2 " + std::to_string(gemv_k2));
  Expect(grouped_same, label + ": grouped bits differ from single launches");
  Expect(gemv_same, label + ": GEMV bits differ from the sixteen-row kernel");
  std::printf(
      "%-40s %6zu x %5zu %s: K2 %.3e, row independent %s, grouped bits %s, "
      "GEMV bits %s\n",
      label.c_str(), m, k, std::string(QuantTypeName(t.type)).c_str(), k2,
      independent ? "yes" : "NO", grouped_same ? "same" : "differ",
      gemv_same ? "same" : "differ");
  return Narrow(label, t.type, w.data(), dx, got, m, k);  // M4 (verify)
}

void Embedding(const GgufTextConfig& c, const GgufTensor& t,
               const std::vector<std::uint8_t>& bytes, std::size_t first) {
  const std::size_t k = t.cols();
  Device w(bytes.size()), out(64 * k * 4), normed(64 * k * 4), ids(64 * 4);
  w.Put(bytes.data(), bytes.size());
  gguf_ops::DequantizeRows(t.type, w.data(), t.row_bytes(), 0, 64, k, out.f(),
                           nullptr);
  const auto got = out.Get<float>(64 * k);
  std::vector<float> want(64 * k);
  for (std::size_t r = 0; r < 64; ++r)
    Dequantize(t.type, bytes.data() + r * t.row_bytes(), want.data() + r * k,
               k);
  const std::vector<double> want_d(want.begin(), want.end());
  const double k2 = RelL2(got, want_d);
  Expect(k2 <= kK2, "token_embd rows: K2 relative L2 " + std::to_string(k2));
  // The embedding kernel takes ids into the uploaded slice.
  std::vector<std::uint32_t> local(64);
  for (std::uint32_t i = 0; i < 64; ++i)
    local[i] = i;
  ids.Put(local.data(), 64 * 4);
  gguf_ops::EmbedRows(t.type, w.data(), t.row_bytes(),
                      static_cast<const std::uint32_t*>(ids.data()), normed.f(),
                      64, k, c.rms_eps, nullptr);
  const auto embedded = normed.Get<float>(64 * k);
  std::vector<double> norm_want(64 * k);
  for (std::size_t r = 0; r < 64; ++r) {
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i)
      sum += want_d[r * k + i] * want_d[r * k + i];
    const double s = 1.0 / std::sqrt(sum / k + c.rms_eps);
    for (std::size_t i = 0; i < k; ++i)
      norm_want[r * k + i] = want_d[r * k + i] * s;
  }
  const double norm_error = RelL2(embedded, norm_want);
  Expect(norm_error <= 1e-6,
         "embedding norm relative L2 " + std::to_string(norm_error));
  std::printf(
      "token_embd rows %zu..%zu: dequantization K2 %.3e (bits %s), "
      "embedding norm %.3e\n",
      first, first + 63, k2, SameBits(got, want) ? "equal" : "differ",
      norm_error);
}

// Use the same FP16 cache and the same FP32 queries in both launches.
// Cover a partial first tile, the 64-key boundary, a sliding window with
// a moving left edge, and every width used by speculative verification.
void AttentionShape(bool draft) {
  std::puts(draft ? "DFlash block attention (8 KV heads)"
                  : "Target causal attention (2 KV heads)");
  constexpr std::size_t positions = 4096, dim = 128, heads = 32;
  const std::size_t kv = draft ? 8 : 2;
  const std::size_t hidden = heads * dim, width = kv * dim;
  const auto queries = Input(64, hidden, 153);
  const auto keys = Input(positions, width, 976);
  const auto values = Input(positions, width, 355);
  Device q(queries.size() * sizeof(float)), k(keys.size() * sizeof(float)),
      v(values.size() * sizeof(float)), out(64 * hidden * sizeof(float));
  Device kc(keys.size() * 2), vc(values.size() * 2), tiled(keys.size() * 2);
  q.Put(queries.data(), queries.size() * sizeof(float));
  k.Put(keys.data(), keys.size() * sizeof(float));
  v.Put(values.data(), values.size() * sizeof(float));
  gguf_ops::WriteKv(k.f(), v.f(), kc.data(), vc.data(), positions, width, 0,
                    false, nullptr);
  gguf_ops::WriteKv(k.f(), v.f(), tiled.data(), vc.data(), positions, width, 0,
                    false, nullptr, true);
  const auto run = [&](std::size_t rows, std::size_t first, std::size_t window,
                       bool time) {
    const auto launch = [&](bool reference) {
      if (draft) {
        draft_ops::BlockAttention(q.f(), kc.data(), vc.data(), out.f(), rows,
                                  first, first + rows - 1, heads, kv, dim,
                                  window, 1.F / std::sqrt(float(dim)), false,
                                  nullptr, reference);
        return;
      }
      auto attention =
          reference ? gguf_ops::AttentionGeneric : gguf_ops::Attention;
      attention(q.f(), kc.data(), vc.data(), out.f(), rows, first, heads, kv,
                dim, window, 1.F / std::sqrt(float(dim)), false, nullptr, 0);
    };
    launch(true);
    const auto expected = out.Get<float>(rows * hidden);
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    launch(false);
    const auto got = out.Get<float>(rows * hidden);
    Expect(SameBits(expected, got), "attention differs at position " +
                                        std::to_string(first) + ", rows " +
                                        std::to_string(rows) + ", window " +
                                        std::to_string(window));
    const auto transposed = [&] {
      gguf_ops::TiledAttention128(
          q.f(), tiled.data(), vc.data(), out.f(), rows, first, window,
          1.F / std::sqrt(float(dim)), nullptr,
          draft ? std::optional(first + rows - 1) : std::nullopt);
    };
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    transposed();
    const auto tiledOut = out.Get<float>(rows * hidden);
    if (!draft && (rows >= 16 || (rows >= 6 && first >= 255))) {
      // The WMMA flash prefill rounds Q and P to binary16 for the matrix
      // cores, so full blocks track the FP32 reference within FP16
      // rounding instead of bit for bit.
      float worst = 0.F;
      for (std::size_t i = 0; i < tiledOut.size(); ++i)
        worst = std::max(worst, std::fabs(tiledOut[i] - expected[i]));
      Expect(worst < 5e-3f,
             "tiled WMMA attention at " + std::to_string(first) + ", rows " +
                 std::to_string(rows) + ", window " +
                 std::to_string(window) + ": max abs error " +
                 std::to_string(worst));
    } else {
      Expect(SameBits(expected, tiledOut),
             "tiled attention at " + std::to_string(first) + ", rows " +
                 std::to_string(rows) + ", window " + std::to_string(window));
    }
    if (time) {
      const auto baseline = Milliseconds([&] { launch(true); });
      const auto current = Milliseconds([&] { launch(false); });
      const auto packed = Milliseconds(transposed);
      std::printf(
          "attention rows %2zu start %4zu window %4zu: generic %.4f ms, "
          "paired %.4f ms, tiled %.4f ms, %.2fx over paired\n",
          rows, first, window, baseline, current, packed,
          current / std::max(packed, 1e-9));
    }
  };
  run(1, 0, 0, false);
  run(4, 62, 0, false);
  for (std::size_t rows = 1; rows <= 16; ++rows)
    run(rows, 511, 0, rows == 1 || rows == 4 || rows == 9 || rows == 16);
  run(16, 2040, 2048, false);
  run(1, 4095, 0, true);
  run(4, 4092, 2048, true);
  run(16, 4080, 2048, true);
  for (std::size_t rows : {1, 2, 3, 4, 5, 6}) {
    run(rows, 254, 0, false);
    run(rows, 255, 0, false);
    run(rows, 512, 0, false);
    run(rows, 2059, 2048, false);
  }
  if (!draft) {
    run(64, 0, 0, false);
    run(64, 63, 0, false);
    run(64, 2040, 2048, false);
    run(64, 4032, 2048, true);
    run(64, 4032, 0, true);
  }
  // Truncate a speculative block and overwrite its suffix across a key
  // tile boundary. A shorter second append must not read the rejected tail.
  for (const std::size_t start : {63, 2046, 4093}) {
    const auto rows = std::min<std::size_t>(16, positions - start);
    const auto rewrite = [&](std::size_t begin, std::size_t n,
                             std::size_t source) {
      for (bool packed : {false, true})
        gguf_ops::WriteKv(k.f() + source * width, v.f() + source * width,
                          packed ? tiled.data() : kc.data(), vc.data(), n,
                          width, begin, false, nullptr, packed);
    };
    rewrite(start, rows, 128);
    run(rows, start, 2048, false);
    rewrite(start + 1, rows - 2, 512);
    run(rows - 2, start + 1, 2048, false);
  }
}

// Phase 2: the WMMA flash prefill covers full 16-row blocks of the target
// graph (rows >= 16 without a block end). Parity against both references:
// the FP32-softmax Attention128Kernel route within the FP16 rounding of Q
// and P, and the llama.cpp binary16 emulation, whose value accumulator
// rounds to binary16 after every key and drifts by up to ~7e-3 over a
// 2048-key window on this data, so its bound only catches gross errors.
// The linear pass reads a plain cache; the ring pass wraps the 2112-slot
// sliding ring at start 2080. Rows 17 and 65 leave a partial 16-row block
// to exercise the tail bounds.
void FlashPrefillParityTest() {
  std::puts("WMMA flash prefill parity (16:1 GQA, ring wrap)");
  constexpr std::size_t dim = 128, heads = 32, kv = 2;
  constexpr std::size_t hidden = heads * dim, width = kv * dim;
  constexpr std::size_t start = 2080, capacity = 2112;
  const std::size_t context = start + 512;
  // The tiled key layout stores whole 64-row tiles past the last row.
  const std::size_t tiledRows = ((context + 63) / 64) * 64;
  const auto queries = Input(context, hidden, 153);
  const auto keys = Input(context, width, 976);
  const auto values = Input(context, width, 355);
  Device q(queries.size() * sizeof(float)), k(keys.size() * sizeof(float)),
      v(values.size() * sizeof(float)), out(512 * hidden * sizeof(float)),
      kc(capacity * width * 2), vc(capacity * width * 2),
      tiled(tiledRows * width * 2);
  q.Put(queries.data(), queries.size() * sizeof(float));
  k.Put(keys.data(), keys.size() * sizeof(float));
  v.Put(values.data(), values.size() * sizeof(float));
  const auto maxError = [](const std::vector<float>& a,
                          const std::vector<float>& b) {
    float worst = 0.F;
    for (std::size_t i = 0; i < a.size(); ++i)
      worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
  };
  for (const bool ring : {false, true}) {
    const std::size_t cap = ring ? capacity : 0;
    const std::size_t first = ring ? start : 0;
    const std::size_t window = ring ? 2048 : 0;
    gguf_ops::WriteKv(k.f(), v.f(), kc.data(), vc.data(), context, width, 0,
                      false, nullptr, false, cap);
    gguf_ops::WriteKv(k.f(), v.f(), tiled.data(), vc.data(), context, width,
                      0, false, nullptr, true, cap);
    for (const std::size_t rows : {16, 17, 64, 65, 512}) {
      const auto reference = [&](bool llama) {
        Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
            "clear output");
        if (llama)
          gguf_ops::AttentionLlamaCpuF16(
              q.f(), kc.data(), vc.data(), out.f(), rows, first, heads, kv,
              dim, window, 1.F / std::sqrt(float(dim)), nullptr, cap);
        else
          gguf_ops::Attention(q.f(), kc.data(), vc.data(), out.f(), rows,
                              first, heads, kv, dim, window,
                              1.F / std::sqrt(float(dim)), false, nullptr,
                              cap);
        return out.Get<float>(rows * hidden);
      };
      const auto emulated = reference(true);
      const auto kernel = reference(false);
      Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
          "clear output");
      gguf_ops::TiledAttention128(q.f(), tiled.data(), vc.data(), out.f(),
                                  rows, first, window,
                                  1.F / std::sqrt(float(dim)), nullptr,
                                  std::nullopt, cap);
      const auto flash = out.Get<float>(rows * hidden);
      const auto vsEmulated = maxError(flash, emulated);
      const auto vsKernel = maxError(flash, kernel);
      const std::string route = ring ? "ring" : "linear";
      Expect(vsKernel < 5e-3f,
             "WMMA flash rows " + std::to_string(rows) + " " + route +
                 " vs Attention128Kernel: max abs " +
                 std::to_string(vsKernel));
      Expect(vsEmulated < 2e-2f, "WMMA flash rows " + std::to_string(rows) +
                                     " " + route +
                                     " vs llama.cpp emulation: max abs " +
                                     std::to_string(vsEmulated));
      std::printf(
          "WMMA flash rows %3zu %s start %4zu window %4zu: vs kernel %.3e, "
          "vs emulation %.3e\n",
          rows, route.c_str(), first, window, vsKernel, vsEmulated);
    }
  }
}

// The target adds a weighted, normalized branch to the residual twice per
// layer. The multiply must round before the add, including during verify.
void PostNormTest(std::size_t rows) {
  constexpr std::size_t width = 6656;
  constexpr float eps = 1e-8F;
  const auto count = rows * width;
  const auto bytes = count * sizeof(float);
  const auto x = Input(rows, width, 143);
  const auto b = Input(rows, width, 46);
  const auto w = Input(1, width, 507);
  Device branch(bytes), weights(width * sizeof(float)), residual(bytes),
      normed(bytes);
  branch.Put(b.data(), bytes);
  weights.Put(w.data(), width * sizeof(float));
  const auto separate = [&] {
    gguf_ops::RmsNorm(branch.f(), weights.f(), normed.f(), rows, width, eps,
                      nullptr);
    gguf_ops::Add(residual.f(), normed.f(), count, nullptr);
  };
  const auto fused = [&] {
    gguf_ops::PostNormAdd(branch.f(), weights.f(), residual.f(), rows, width,
                          eps, nullptr);
  };
  residual.Put(x.data(), bytes);
  separate();
  const auto expected = residual.Get<float>(count);
  residual.Put(x.data(), bytes);
  fused();
  Expect(SameBits(expected, residual.Get<float>(count)),
         "post norm and residual differ at rows " + std::to_string(rows));
  // Phase 15B: the fused two-stage kernel reproduces the separate
  // PostNormAdd + RmsNorm launches bit for bit, with and without the
  // tap (tap_stride floats between rows).
  const auto next_w = Input(1, width, 88);
  constexpr float next_eps = 1e-6F;
  const std::size_t tap_stride = width + 8;
  const std::size_t tap_count = (rows - 1) * tap_stride + width;
  Device next_weights(width * sizeof(float)), normed_out(bytes),
      tap(tap_count * sizeof(float));
  next_weights.Put(next_w.data(), width * sizeof(float));
  const auto run_pair = [&](bool fused, bool with_tap) {
    residual.Put(x.data(), bytes);
    Hip(hipMemset(tap.data(), 0, tap_count * sizeof(float)), "clear tap");
    if (fused)
      gguf_ops::PostNormAddRmsNorm(
          branch.f(), weights.f(), residual.f(), next_weights.f(),
          normed_out.f(), rows, width, eps, next_eps, nullptr,
          with_tap ? tap.f() : nullptr, with_tap ? tap_stride : 0);
    else {
      gguf_ops::PostNormAdd(branch.f(), weights.f(), residual.f(), rows,
                            width, eps, nullptr,
                            with_tap ? tap.f() : nullptr,
                            with_tap ? tap_stride : 0);
      gguf_ops::RmsNorm(residual.f(), next_weights.f(), normed_out.f(), rows,
                        width, next_eps, nullptr);
    }
  };
  const auto dense_tap = [&] {
    std::vector<float> dense(rows * width);
    const auto raw = tap.Get<float>(tap_count);
    for (std::size_t r = 0; r < rows; ++r)
      std::memcpy(dense.data() + r * width, raw.data() + r * tap_stride,
                  width * sizeof(float));
    return dense;
  };
  for (const bool with_tap : {false, true}) {
    run_pair(false, with_tap);
    const auto ref_residual = residual.Get<float>(count);
    const auto ref_normed = normed_out.Get<float>(count);
    const auto ref_tap = with_tap ? dense_tap() : std::vector<float>();
    run_pair(true, with_tap);
    const auto got_tap = with_tap ? dense_tap() : std::vector<float>();
    Expect(SameBits(ref_residual, residual.Get<float>(count)),
           "fused post norm residual differs at rows " +
               std::to_string(rows) + (with_tap ? " (tap)" : ""));
    Expect(SameBits(ref_normed, normed_out.Get<float>(count)),
           "fused post norm normed differs at rows " + std::to_string(rows) +
               (with_tap ? " (tap)" : ""));
    if (with_tap)
      Expect(SameBits(ref_tap, got_tap),
             "fused post norm tap differs at rows " + std::to_string(rows));
  }
  const auto baseline = Milliseconds(separate);
  const auto current = Milliseconds(fused);
  std::printf("post norm rows %2zu: separate %.4f ms, fused %.4f ms\n", rows,
              baseline, current);
}

// Distinct 1.5 matrices in Q, gate, K, V order. Offset each output
// within a poisoned allocation to detect writes past every padded row
// range and across a projection boundary.
void GroupedProjections(const std::vector<std::uint8_t>& bytes, Device& x,
                        bool timing, w4a8::Workspace* input = nullptr) {
  constexpr std::size_t k = 6656, total = 2 * (4096 + 256);
  constexpr std::size_t guard = 20, count = 64 * total + 5 * guard;
  constexpr auto type = QuantType::kQ4_K;
  const auto stride = RowBytes(type, k);
  if (bytes.size() != total * stride)
    throw std::invalid_argument("wrong grouped projection test geometry");
  Device weights(bytes.size()), output(count * sizeof(float));
  weights.Put(bytes.data(), bytes.size());
  std::array<GgufDeviceTensor, 4> matrices;
  std::array<float*, 4> outputs;
  std::array<void*, 4> storage;
  std::size_t first = 0;
  for (unsigned i = 0; i < 4; ++i) {
    auto* data = static_cast<std::uint8_t*>(weights.data()) + first * stride;
    auto& w = matrices[i];
    w = {data, type, k, i < 2 ? 4096u : 256u, stride};
    storage[i] = data;
    outputs[i] = output.f() + first * 64 + (i + 1) * guard;
    first += w.rows;
  }
  if (!w4a8::HasUniformGroups(matrices, nullptr)) {
    Expect(timing, "unexpected nonuniform synthetic projections");
    std::cout << "grouped projections skipped, nonuniform blocks\n";
    return;
  }
  for (unsigned i = 0; i < 4; ++i) {
    auto& w = matrices[i];
    if (input)
      w4a8::RepackLayer(storage[i], w, nullptr);
    else
      gguf_ops::RepackCompact(storage[i], w, nullptr);
    w.layout = input ? GgufLayout::kW4A8 : GgufLayout::kCompact;
  }
  const char* mode = input ? "W4A8" : "FP32";
  for (std::size_t rows = 1; rows <= 64; ++rows) {
    if (!input && (rows == 1 || (rows > 16 && rows < 64)))
      continue;
    const auto width =
        rows == 64 ? 64 : gguf_plan::LaunchWidth(rows, true, true, type);
    if (input)
      input->Prepare(x.f(), rows, k, nullptr, nullptr, 0.F, GgufLayout::kW4A8);
    auto launch = [&](bool grouped) {
      if (grouped) {
        if (input)
          input->ProjectAttention(matrices, outputs, nullptr);
        else
          gguf_ops::ProjectAttention(matrices, x.f(), outputs, width, nullptr);
        return;
      }
      for (unsigned i : {0u, 2u, 3u, 1u}) {
        const auto& w = matrices[i];
        if (input)
          input->Project(w, outputs[i], nullptr);
        else
          gguf_ops::KQuantMatmul(
              type, w.data, x.f(), outputs[i], w.rows, k, rows,
              gguf_ops::MatmulRoute{true, true, true, true, w.layout}, nullptr);
      }
    };
    auto run = [&](bool grouped) {
      Hip(hipMemset(output.data(), 0xff, count * sizeof(float)),
          "poison output");
      launch(grouped);
      return output.Get<std::uint32_t>(count);
    };
    Expect(run(false) == run(true), std::string(mode) +
                                        " grouped projections differ for " +
                                        std::to_string(rows) + " rows");
    if (timing && (rows == width || rows == 17 || rows == 32 || rows == 48)) {
      auto measure = [&](bool grouped) {
        return Milliseconds([&] { launch(grouped); });
      };
      const auto a = measure(false);
      const auto b = measure(true);
      const auto c = measure(true);
      const auto d = measure(false);
      std::printf(
          "%s attention projections rows %zu: separate %.6f ms, "
          "grouped %.6f ms\n",
          mode, rows, (a + d) / 2, (b + c) / 2);
    }
  }
  auto refused = [&](unsigned width) {
    try {
      if (input)
        input->ProjectAttention(matrices, outputs, nullptr);
      else
        gguf_ops::ProjectAttention(matrices, x.f(), outputs, width, nullptr);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  if (!input)
    Expect(refused(13), "grouped projections accepted an unpadded width");
  matrices.back().rows = 240;
  Expect(refused(16), "grouped projections accepted the wrong V shape");
  matrices.back().rows = 256;
  matrices.back().layout = GgufLayout::kCanonical;
  Expect(refused(16), "grouped projections accepted a canonical matrix");
}

void W4A8Shape(w4a8::Workspace& input, std::size_t k) {
  // Two independent 16-channel tiles expose mistakes in the block stride.
  constexpr std::size_t m = 32, n = 64;
  constexpr auto type = QuantType::kQ4_K;
  const auto stride = RowBytes(type, k);
  std::vector<std::uint8_t> bytes(m * stride);
  std::uint32_t seed = 42;
  for (std::size_t i = 0; i < bytes.size(); i += 144) {
    auto* b = bytes.data() + i;
    // Vary FP16 mantissas so changing the order of addition matters.
    // Exercise every six-bit scale and minimum factor, including the
    // non-unit scales used by Unsloth UD-Q4_K_XL.
    b[0] = static_cast<std::uint8_t>(i / 144 * 173);
    b[1] = 0x20;
    b[2] = static_cast<std::uint8_t>(i / 144 * 23);
    b[3] = 0x14;
    const auto factor = (i / 144 * 37 + 1) % 64;
    const auto minimum = (i / 144) % 64;
    for (int j = 0; j < 4; ++j) {
      b[4 + j] = factor | ((factor & 48) << 2);
      b[8 + j] = minimum | ((minimum & 48) << 2);
      b[12 + j] = (factor & 15) | ((minimum & 15) << 4);
    }
    for (int j = 16; j < 144; ++j) {
      seed = seed * 1664525u + 1013904223u;
      b[j] = static_cast<std::uint8_t>(seed >> 24);
    }
  }
  // A partial K tile must fall back even if a caller requests the fast
  // schedule. A deliberately different factor makes a missed guard visible.
  if (k % 512)
    bytes[4] ^= 1;
  Device weights(bytes.size()), x(n * k * sizeof(float)),
      y(n * m * sizeof(float));
  weights.Put(bytes.data(), bytes.size());
  const GgufDeviceTensor w{weights.data(), type, k, m, stride};
  auto uniform = [&] {
    return w4a8::HasUniformGroups(std::span(&w, 1), nullptr);
  };
  Expect(uniform() == (k % 512 == 0), "unexpected Q4_K scan result");

  auto values = Input(n, k, 9753);
  // One scale exactly 1, with ties on both sides of zero. Also cover
  // a zero row, subnormal scale and widely different neighbouring rows.
  for (std::size_t j = 0; j < k; ++j) {
    values[j] = j == 0 ? 127.F : float(j % 250) - 124.5F;
    values[k + j] = 0.F;
    values[2 * k + j] *= 0x1p-19F;
    values[3 * k + j] *= 12.25F;
  }
  x.Put(values.data(), values.size() * sizeof(float));
  if (k == 6656) {
    std::vector<std::uint8_t> layers(2 * (4096 + 256) * stride);
    for (std::size_t i = 0; i < layers.size() / stride; ++i) {
      auto* row = layers.data() + i * stride;
      std::memcpy(row, bytes.data() + (i % m) * stride, stride);
      row[16] ^= static_cast<std::uint8_t>(i);
      row[17] ^= static_cast<std::uint8_t>(i >> 8);
    }
    GroupedProjections(layers, x, false);
    GroupedProjections(layers, x, false, &input);
  }
  // Check compact and canonical readers independently, including a
  // width change after upload and a grouped 64-row prefill.
  const bool can_pack = k % 512 == 0 && k <= w4a8::Workspace::kMaxWidth;
  Device compact(bytes.size());
  compact.Put(bytes.data(), bytes.size());
  auto packed = w;
  packed.data = compact.data();
  bool repacked = false;
  try {
    gguf_ops::RepackCompact(compact.data(), packed, nullptr);
    packed.layout = GgufLayout::kCompact;
    repacked = true;
  } catch (const std::invalid_argument&) {
  }
  Expect(repacked == can_pack, "unexpected compact Q4_K repack result");
  for (std::size_t rows : {1, 2, 4, 5, 6, 8, 9, 10, 16, 17, 32, 48, 49, 64}) {
    auto fp32 = [&](const GgufDeviceTensor& matrix, bool specialized,
                    bool narrow = true) {
      Hip(hipMemset(y.data(), 0xff, n * m * sizeof(float)),
          "poison FP32 output");
      gguf_ops::KQuantMatmul(
          type, matrix.data, x.f(), y.f(), m, k, rows,
          gguf_ops::MatmulRoute{true, narrow, true, specialized, matrix.layout},
          nullptr);
      return y.Get<float>(rows * m);
    };
    const auto expected = fp32(w, false);
    Expect(SameBits(expected, fp32(w, true)),
           "uniform FP32 Q4_K differs at width " + std::to_string(rows));
    if (repacked) {
      Expect(SameBits(expected, fp32(packed, true)),
             "compact FP32 Q4_K differs at width " + std::to_string(rows));
      if (rows == 5)
        Expect(SameBits(expected, fp32(packed, true, false)),
               "compact layer read as GGUF when narrow launches disabled");
      bool refused = false;
      try {
        (void)fp32(packed, false);
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Expect(refused, "compact FP32 bytes accepted on generic route");
    }
  }
  if (repacked) {
    Expect(!w4a8::HasUniformGroups(std::span(&packed, 1), nullptr),
           "scanned compact bytes as canonical blocks");
    bool refused = false;
    try {
      gguf_ops::RepackCompact(compact.data(), packed, nullptr);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "repacked a compact FP32 matrix twice");
  }
  if (k % 512)
    return;
  if (k > w4a8::Workspace::kMaxWidth) {
    // DFlash-2 fc consumes five concatenated hidden rows. Its weights
    // support the exact FP32 decoder only.
    auto other = w;
    other.type = QuantType::kQ6_K;
    Expect(!w4a8::HasUniformGroups(std::span(&other, 1), nullptr),
           "accepted a non-Q4 drafter projection");
    bool refused = false;
    try {
      input.Project(w, y.f(), nullptr);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Expect(refused, "W4A8 accepted the wider drafter matrix");
    return;
  }
  for (std::size_t r = 0; r < n; ++r) {
    auto* row = values.data() + r * k;
    float peak = 0;
    for (std::size_t j = 0; j < k; ++j)
      peak = std::max(peak, std::fabs(row[j]));
    const float scale = static_cast<float>(
        static_cast<_Float16>(std::max(peak / 127.F, 0x1p-24F)));
    for (std::size_t j = 0; j < k; ++j)
      row[j] =
          scale * std::clamp(std::nearbyint(row[j] / scale), -127.F, 127.F);
  }
  std::vector<double> want(n * m);
  std::vector<float> weight(k);
  for (std::size_t o = 0; o < m; ++o) {
    Dequantize(type, bytes.data() + o * stride, weight.data(), k);
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t j = 0; j < k; ++j)
        want[r * m + o] += double(weight[j]) * values[r * k + j];
  }
  auto project = [&](std::size_t rows) {
    Hip(hipMemset(y.data(), 0xff, n * m * sizeof(float)), "poison W4A8 output");
    input.Prepare(x.f(), rows, k, nullptr);
    input.Project(w, y.f(), nullptr);
    return y.Get<float>(rows * m);
  };
  const auto all = project(n);
  const auto error = RelL2(all, want);
  std::printf("W4A8 K=%zu, 64 rows: oracle relative L2 %.6g\n", k, error);
  Expect(error <= kK2, "W4A8 projection differs from quantized CPU oracle");
  for (std::size_t r = 0; r < n; ++r) {
    double norm = 0, diff = 0;
    for (std::size_t j = r * m; j < (r + 1) * m; ++j) {
      norm += want[j] * want[j];
      diff += (all[j] - want[j]) * (all[j] - want[j]);
    }
    Expect(diff <= kK2 * kK2 * norm, "W4A8 row " + std::to_string(r));
  }
  for (std::size_t rows = 1; rows < n; ++rows) {
    const auto tail = project(rows);
    Expect(
        std::memcmp(tail.data(), all.data(), tail.size() * sizeof(float)) == 0,
        "W4A8 row invariance at " + std::to_string(rows));
  }

  // Verify every token, including the final tile, against single-row dot4.
  for (std::size_t row = 0; row < n; ++row) {
    input.Prepare(x.f() + row * k, 1, k, nullptr);
    input.Project(w, y.f(), nullptr);
    const auto single = y.Get<float>(m);
    Expect(std::memcmp(single.data(), all.data() + row * m,
                       m * sizeof(float)) == 0,
           "W4A8 WMMA vs dot4 at token " + std::to_string(row));
  }

  if (k == 6656) {
    // Preserve the original separate norm + pack across dot4, partial
    // panels, full panels and every chunk tail.
    constexpr float eps = 1e-5F;
    const auto norm_weight = Input(1, k, 4879);
    Device scale(k * sizeof(float)), normalized(n * k * sizeof(float));
    scale.Put(norm_weight.data(), k * sizeof(float));
    gguf_ops::RmsNorm(x.f(), scale.f(), normalized.f(), n, k, eps, nullptr);
    input.Prepare(normalized.f(), n, k, nullptr);
    input.Project(w, y.f(), nullptr);
    const auto separate = y.Get<float>(n * m);
    for (std::size_t rows = 1; rows <= n; ++rows) {
      Hip(hipMemset(y.data(), 0xff, n * m * sizeof(float)),
          "poison fused output");
      input.Prepare(x.f(), rows, k, nullptr, scale.f(), eps);
      input.Project(w, y.f(), nullptr);
      const auto fused = y.Get<float>(rows * m);
      Expect(std::memcmp(fused.data(), separate.data(),
                         fused.size() * sizeof(float)) == 0,
             "W4A8 fused RMS norm differs at " + std::to_string(rows));
    }
  }

  // Compare the in-place body layout with the canonical path used by
  // the head. Include every partial WMMA panel and every token via GEMV.
  auto tiled = w;
  w4a8::RepackLayer(weights.data(), tiled, nullptr);
  tiled.layout = GgufLayout::kW4A8;
  Expect(!w4a8::HasUniformGroups(std::span(&tiled, 1), nullptr),
         "scanned repacked bytes as canonical blocks");
  auto refused = [&](const GgufDeviceTensor& invalid) {
    try {
      w4a8::RepackLayer(weights.data(), invalid, nullptr);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Expect(refused(tiled), "accepted repeated W4A8 repack");
  if (k == 4096 || k == 19968) {
    auto other = Input(n, k, 913);
    Device partner(n * k * sizeof(float)), activated(n * k * sizeof(float));
    partner.Put(other.data(), other.size() * sizeof(float));
    Hip(hipMemcpy(activated.data(), x.data(), n * k * sizeof(float),
                  hipMemcpyDeviceToDevice),
        "copy gated W4A8 input");
    if (k == 4096)
      gguf_ops::SigmoidMul(activated.f(), partner.f(), n * k, nullptr);
    else
      gguf_ops::SwiGlu(activated.f(), partner.f(), n * k, nullptr);
    for (std::size_t rows : {1, 4, 5, 8, 9, 16, 17, 32, 63, 64}) {
      input.Prepare(activated.f(), rows, k, nullptr, nullptr, 0.F,
                    tiled.layout);
      input.Project(tiled, y.f(), nullptr);
      const auto expected = y.Get<float>(rows * m);
      Hip(hipMemset(y.data(), 0xff, n * m * sizeof(float)),
          "poison gated output");
      input.Prepare(x.f(), rows, k, nullptr, nullptr, 0.F, tiled.layout,
                    partner.f());
      input.Project(tiled, y.f(), nullptr);
      Expect(SameBits(expected, y.Get<float>(rows * m)),
             "W4A8 fused gate differs at " + std::to_string(rows));
    }
  }
  auto head = w;
  head.rows = 202048;
  Expect(refused(head), "accepted W4A8 repack of the shared head");
  input.Prepare(x.f(), 4, k, nullptr);
  bool mismatched = false;
  try {
    input.Project(tiled, y.f(), nullptr);
  } catch (const std::invalid_argument&) {
    mismatched = true;
  }
  Expect(mismatched, "accepted mismatched W4A8 activation and weight layouts");
  auto compare = [&](std::size_t start, std::size_t rows) {
    Hip(hipMemset(y.data(), 0xff, n * m * sizeof(float)),
        "poison tiled output");
    input.Prepare(x.f() + start * k, rows, k, nullptr, nullptr, 0.F,
                  tiled.layout);
    input.Project(tiled, y.f(), nullptr);
    const auto got = y.Get<float>(rows * m);
    Expect(std::memcmp(got.data(), all.data() + start * m,
                       got.size() * sizeof(float)) == 0,
           "W4A8 tiled differs at row " + std::to_string(start) + " length " +
               std::to_string(rows));
  };
  for (std::size_t rows = 1; rows <= n; ++rows)
    compare(0, rows);
  for (std::size_t row = 1; row < n; ++row)
    compare(row, 1);

  // Repeat the two repacked channel tiles to exercise the actual FFN
  // shapes on both sides of the three-to-four panel boundary.
  if (k == 6656 || k == 19968) {
    const std::size_t channels = k == 6656 ? 19968 : 6656;
    Device matrix(channels * stride), output(n * channels * sizeof(float));
    auto* data = static_cast<std::uint8_t*>(matrix.data());
    Hip(hipMemcpy(data, tiled.data, m * stride, hipMemcpyDeviceToDevice),
        "copy FFN tiles");
    for (auto copied = m; copied < channels; copied *= 2)
      Hip(hipMemcpy(data + copied * stride, data,
                    std::min(copied, channels - copied) * stride,
                    hipMemcpyDeviceToDevice),
          "repeat FFN tiles");
    auto ffn = tiled;
    ffn.data = data;
    ffn.rows = channels;
    for (std::size_t rows : {48, 49, 63, 64}) {
      Hip(hipMemset(output.data(), 0xff, n * channels * sizeof(float)),
          "poison FFN output");
      input.Prepare(x.f(), rows, k, nullptr, nullptr, 0.F, ffn.layout);
      input.Project(ffn, output.f(), nullptr);
      const auto got = output.Get<float>(rows * channels);
      bool same = true;
      for (std::size_t j = 0; j < got.size(); j += m)
        same &= std::memcmp(got.data() + j, all.data() + j / channels * m,
                            m * sizeof(float)) == 0;
      Expect(same, "W4A8 FFN differs at K=" + std::to_string(k) +
                       " rows=" + std::to_string(rows));
    }
  }

  // The upper two bits of a factor in groups 4..7 live in the first
  // eight bytes of scales. Reject changes to either half of a factor.
  auto* last = bytes.data() + bytes.size() - 144;
  for (const int offset : {4, 8, 15}) {
    for (const int mask : {1, 0x40}) {
      last[offset] ^= mask;
      weights.Put(bytes.data(), bytes.size());
      Expect(!uniform(), "accepted nonuniform last Q4_K block");
      last[offset] ^= mask;
    }
  }
  for (const int offset : {0, 2}) {
    const auto lo = last[offset], hi = last[offset + 1];
    last[offset] = 0;
    last[offset + 1] = offset == 0 ? 0x7c : 0x7e;  // +Inf or NaN
    weights.Put(bytes.data(), bytes.size());
    Expect(!uniform(), "accepted nonfinite last Q4_K block");
    last[offset] = lo;
    last[offset + 1] = hi;
  }
}

// Phase 15D: the fused CoalescedQ4KSwiGlu product (Splits = 1, one
// launch for gate + up + SwiGLU) against the unfused
// CoalescedMatmul x2 + SwiGlu on the production FFN shape. The
// activations run at 1/8 scale so the atomic Split-K baseline's own
// reordering of the 6656-term sums stays well under the 1e-4 absolute
// bar (the Phase 15D bench proves the fused kernel is bit-identical to
// the Splits = 1 order at full scale). Synthetic kCoalescedQ4K tiles:
// weight row j of group g lands in code packet table entry
//   q = j >> 6, r64 = j & 63;  r64 < 16 -> packet 2q low nibble byte
//   r64; r64 < 32 -> packet 2q+1 low nibble byte r64 - 16; r64 < 48 ->
//   packet 2q high nibble byte r64 - 32; else packet 2q+1 high nibble
//   byte r64 - 48,
// with the verbatim 16-byte Q4_K header per (group, channel) in the
// metadata region.
void CoalescedSwiGluParity() {
  std::puts("fused coalesced Q4_K SwiGLU parity (15D)");
  constexpr std::size_t m = 19968, k = 6656;
  constexpr std::size_t groups = k / 256;
  constexpr std::size_t stride = groups * sizeof(w4a8::Q4);
  static_assert(sizeof(w4a8::Q4) == 144);
  // One 16-channel block holds groups * 16 * 144 bytes; the whole tile
  // is m * stride.
  std::vector<std::uint8_t> gate(m * stride), up(m * stride);
  std::uint32_t seed = 15361;
  const auto next_byte = [&] {
    seed = seed * 1664525u + 1013904223u;
    return std::uint8_t(seed >> 24);
  };
  const auto half_bytes = [](float value) {
    const _Float16 h = static_cast<_Float16>(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
  };
  for (auto* buffer : {&gate, &up}) {
    for (std::size_t b = 0; b < m / 16; ++b) {
      std::uint8_t* blk = buffer->data() + b * (16 * stride);
      for (std::size_t c = 0; c < 16; ++c) {
        for (std::size_t g = 0; g < groups; ++g) {
          std::uint8_t* hdr = blk + groups * 2048 + g * 256 + c * 16;
          const auto db =
              half_bytes(0.00005F + 0.00015F * float(next_byte()) / 255.F);
          const auto dmb =
              half_bytes(0.000025F + 0.000075F * float(next_byte()) / 255.F);
          hdr[0] = std::uint8_t(db);
          hdr[1] = std::uint8_t(db >> 8);
          hdr[2] = std::uint8_t(dmb);
          hdr[3] = std::uint8_t(dmb >> 8);
          for (int s = 0; s < 12; ++s)
            hdr[4 + s] = next_byte();
          std::uint8_t codes[128] = {};
          for (std::size_t j = 0; j < 256; ++j) {
            const std::size_t q = j >> 6, r64 = j & 63;
            std::size_t packet, byte;
            unsigned shift;
            if (r64 < 16) {
              packet = 2 * q;
              byte = r64;
              shift = 0;
            } else if (r64 < 32) {
              packet = 2 * q + 1;
              byte = r64 - 16;
              shift = 0;
            } else if (r64 < 48) {
              packet = 2 * q;
              byte = r64 - 32;
              shift = 4;
            } else {
              packet = 2 * q + 1;
              byte = r64 - 48;
              shift = 4;
            }
            codes[packet * 16 + byte] |=
                std::uint8_t((next_byte() & 15) << shift);
          }
          for (std::size_t s = 0; s < 8; ++s)
            std::memcpy(blk + g * 2048 + s * 256 + c * 16, codes + s * 16,
                        16);
        }
      }
    }
  }
  auto values = Input(64, k, 9753);
  for (float& v : values)
    v *= 0.125F;
  Device gw(gate.size()), uw(up.size()), x(values.size() * sizeof(float)),
      yg(64 * m * sizeof(float)), yu(64 * m * sizeof(float)),
      fused(64 * m * sizeof(float));
  gw.Put(gate.data(), gate.size());
  uw.Put(up.data(), up.size());
  x.Put(values.data(), values.size() * sizeof(float));
  auto gate_t = GgufDeviceTensor{gw.data(), QuantType::kQ4_K, k, m, stride};
  gate_t.layout = GgufLayout::kCoalescedQ4K;
  auto up_t = gate_t;
  up_t.data = uw.data();
  float worst_overall = 0.F;
  for (const std::size_t rows : {std::size_t(2),  std::size_t(6),
                                 std::size_t(9),  std::size_t(15),
                                 std::size_t(16), std::size_t(17),
                                 std::size_t(32), std::size_t(64)}) {
    w4a8::CoalescedMatmul(gate_t, x.f(), yg.f(), rows, nullptr);
    w4a8::CoalescedMatmul(up_t, x.f(), yu.f(), rows, nullptr);
    gguf_ops::SwiGlu(yg.f(), yu.f(), rows * m, nullptr);
    w4a8::CoalescedQ4KSwiGlu(gate_t, up_t, x.f(), fused.f(), rows, nullptr);
    const auto baseline = yg.Get<float>(rows * m);
    const auto got = fused.Get<float>(rows * m);
    float worst = 0.F;
    for (std::size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst, std::fabs(got[i] - baseline[i]));
    worst_overall = std::max(worst_overall, worst);
    Expect(worst < 1e-4f, "fused coalesced SwiGLU differs at rows " +
                              std::to_string(rows) + ": max abs error " +
                              std::to_string(worst));
    std::printf("fused SwiGLU rows %2zu: vs unfused max abs %.3e\n", rows,
                worst);
  }
  std::printf("fused SwiGLU parity: worst %.3e\n", worst_overall);
}
int W4A8Test() {
  GgufFiles files;
  Expect(!w4a8::IsUniformCandidate(files), "accepted 1.0 target");
  files.config.train_context = gguf::kContext15;
  for (std::size_t i = 0; i < files.config.layers; ++i)
    files.config.sliding.push_back(i % 4 != 3);
  files.tensors.resize(418);
  for (auto& t : files.tensors)
    t.type = QuantType::kQ4_K;
  Expect(w4a8::IsUniformCandidate(files), "rejected 1.5 Q4_K target");
  files.tensors.back().type = QuantType::kQ5_K;
  Expect(!w4a8::IsUniformCandidate(files), "accepted mixed quantization");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP  no HIP device\n";
    return failures ? 1 : 77;
  }
  w4a8::Workspace input;
  input.Allocate(nullptr);
  for (const auto width : {768, 4096, 6656, 19968, 33280})
    W4A8Shape(input, width);
  CoalescedSwiGluParity();
  return failures ? 1 : 0;
}

// Independent scalar pack and decode, including a partial overwrite after
// speculative rejection. No dependence on checkpoint contents.
int GlobalKvTest() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  constexpr std::size_t n = 135, width = 256, hidden = 4096;
  auto keys = Input(n, width, 976);
  auto values = Input(n, width, 355);
  std::fill_n(keys.begin(), 32, 0.F);
  std::fill_n(keys.begin() + 32, 32, -2.F);
  std::fill_n(keys.begin() + 64, 32, 3.F);
  std::fill_n(keys.begin() + 96, 32, 1.F);
  keys[96] += 0x1p-22F;
  const auto queries = Input(16, hidden, 153);
  Device q(queries.size() * 4), k(keys.size() * 4), v(values.size() * 4),
      out(16 * hidden * 4);
  Device kc(n * 160), vc(n * 160), kr(n * width * 2), vr(n * width * 2);
  q.Put(queries.data(), queries.size() * 4);
  const auto write = [&](std::size_t start, std::size_t rows) {
    k.Put(keys.data() + start * width, rows * width * 4);
    v.Put(values.data() + start * width, rows * width * 4);
    gguf_ops::WriteGlobalKv(k.f(), v.f(), kc.data(), vc.data(), rows, start,
                            nullptr);
  };
  write(0, n);
  std::fill_n(values.begin() + 123 * width, 2 * width, -0.75F);
  write(123, 2);
  const auto decode = [&](const std::vector<float>& x, Device& packed,
                          Device& ref) {
    std::vector<_Float16> result(x.size());
    std::vector<unsigned char> bytes(n * 160, 0);
    for (std::size_t i = 0; i < x.size(); i += 32) {
      auto [minimum, maximum] =
          std::minmax_element(x.begin() + i, x.begin() + i + 32);
      float lo = *minimum, hi = *maximum;
      _Float16 d = static_cast<_Float16>(
          std::max((hi > lo ? hi - lo : std::abs(hi)) / 15.F, 0x1p-24F));
      _Float16 z = static_cast<_Float16>(lo / float(d));
      if (!std::isfinite(float(z))) {
        d = static_cast<_Float16>(std::max(std::abs(lo) * 0x1p-15F, 0x1p-24F));
        z = static_cast<_Float16>(lo / float(d));
      }
      auto* block = bytes.data() + i / 32 * 20;
      std::memcpy(block, &d, 2);
      std::memcpy(block + 2, &z, 2);
      for (int j = 0; j < 32; ++j) {
        const int code = std::clamp(
            int(std::nearbyint(x[i + j] / float(d) - float(z))), 0, 15);
        block[4 + j / 2] |= static_cast<unsigned char>(code << (4 * (j % 2)));
        result[i + j] =
            static_cast<_Float16>((float(code) + float(z)) * float(d));
      }
    }
    Expect(packed.Get<unsigned char>(bytes.size()) == bytes,
           "Q4 KV packed bytes");
    ref.Put(result.data(), result.size() * 2);
  };
  decode(keys, kc, kr);
  decode(values, vc, vr);
  const float scale = 1.F / std::sqrt(128.F);
  for (const std::size_t rows : {1, 4, 16}) {
    for (const std::size_t first : {0, 27, 119}) {
      gguf_ops::AttentionGeneric(q.f(), kr.data(), vr.data(), out.f(), rows,
                                 first, 32, 2, 128, 0, scale, false, nullptr);
      const auto expected = out.Get<float>(rows * hidden);
      Hip(hipMemset(out.data(), 0, rows * hidden * 4), "clear Q4 KV output");
      gguf_ops::GlobalKvAttention(q.f(), kc.data(), vc.data(), out.f(), rows,
                                  first, scale, nullptr);
      const auto got = out.Get<float>(rows * hidden);
      if (rows >= 16) {
        // The sixteenth-row block takes the GlobalQ4 flash prefill, which
        // rounds Q and P to binary16 for the matrix cores, so it tracks
        // the FP32 reference within FP16 rounding instead of bit for bit.
        float worst = 0.F;
        for (std::size_t i = 0; i < got.size(); ++i)
          worst = std::max(worst, std::fabs(got[i] - expected[i]));
        Expect(worst < 5e-3f,
               "Q4 KV flash attention at " + std::to_string(first) +
                   ": max abs error " + std::to_string(worst));
      } else {
        Expect(SameBits(expected, got),
               "Q4 KV attention at " + std::to_string(first));
      }
    }
  }
  // Phase 15A: the split-K verification flash over the Q4 KV cache.
  // Rows 6..16 at start >= 255 take FastGlobalFlashPrefillSplitK +
  // MergeGlobalSplits when split_scratch is set (the engine always
  // allocates it), else FastGlobalFlashPrefill128; the launch-time and
  // the d_start routes must both track the unsplit kernel within 1e-4.
  {
    constexpr std::size_t n2 = 320;  // five 64-key blocks past start 256
    auto keys2 = Input(n2, width, 71);
    auto values2 = Input(n2, width, 72);
    Device k2(n2 * width * 4), v2(n2 * width * 4), kc2(n2 * 160),
        vc2(n2 * 160), scratch2(16 * 32 * 32 * 130 * sizeof(float)),
        d_start2(sizeof(std::size_t));
    k2.Put(keys2.data(), keys2.size() * 4);
    v2.Put(values2.data(), values2.size() * 4);
    gguf_ops::WriteGlobalKv(k2.f(), v2.f(), kc2.data(), vc2.data(), n2, 0,
                            nullptr);
    const std::size_t start2 = 256;
    d_start2.Put(&start2, sizeof(start2));
    const auto* d_first2 = static_cast<const std::size_t*>(d_start2.data());
    for (const std::size_t rows2 : {std::size_t(6), std::size_t(16)}) {
      Hip(hipMemset(out.data(), 0, rows2 * hidden * 4),
          "clear Q4 KV split output");
      gguf_ops::GlobalKvAttention(q.f(), kc2.data(), vc2.data(), out.f(),
                                  rows2, start2, scale, nullptr, nullptr,
                                  nullptr);
      const auto reference = out.Get<float>(rows2 * hidden);
      Hip(hipMemset(out.data(), 0, rows2 * hidden * 4),
          "clear Q4 KV split output");
      gguf_ops::GlobalKvAttention(q.f(), kc2.data(), vc2.data(), out.f(),
                                  rows2, start2, scale, nullptr, nullptr,
                                  nullptr, scratch2.data());
      const auto split = out.Get<float>(rows2 * hidden);
      Hip(hipMemset(out.data(), 0, rows2 * hidden * 4),
          "clear Q4 KV split output");
      gguf_ops::GlobalKvAttentionFromPtr(q.f(), kc2.data(), vc2.data(),
                                         out.f(), rows2, d_first2, scale,
                                         nullptr, scratch2.data());
      const auto from_ptr = out.Get<float>(rows2 * hidden);
      Hip(hipMemset(out.data(), 0, rows2 * hidden * 4),
          "clear Q4 KV split output");
      gguf_ops::GlobalKvAttentionFromPtr(q.f(), kc2.data(), vc2.data(),
                                         out.f(), rows2, d_first2, scale,
                                         nullptr, nullptr);
      const auto from_ptr_ref = out.Get<float>(rows2 * hidden);
      float worst = 0.F;
      for (std::size_t i = 0; i < split.size(); ++i) {
        worst = std::max(worst, std::fabs(split[i] - reference[i]));
        worst = std::max(worst, std::fabs(from_ptr[i] - from_ptr_ref[i]));
        worst =
            std::max(worst, std::fabs(from_ptr_ref[i] - reference[i]));
      }
      // Split-K rounds P to binary16 at split-local max scale while the
      // monolithic flash kernel rounds at the running-max scale; both track
      // within FP16 rounding (~1.5e-4), and host start vs d_start match bit
      // for bit.
      Expect(SameBits(split, from_ptr),
             "Q4 KV split-K start vs d_start bit mismatch at " +
                 std::to_string(start2) + ", rows " + std::to_string(rows2));
      Expect(worst < 5e-4f,
             "Q4 KV split-K at " + std::to_string(start2) + ", rows " +
                 std::to_string(rows2) + ": max abs error " +
                 std::to_string(worst));
      std::printf("Q4 KV split-K rows %2zu start %zu: max abs %.3e\n", rows2,
                  start2, worst);
    }
  }
  std::cout << "muse_glimmer.gpu.q4_kv: " << failures << " failures\n";
  return failures ? 1 : 0;
}

void FusedHeadsTest(std::size_t rows, bool rotate) {
  constexpr std::size_t start = 63;
  constexpr auto tile = gguf_ops::kTargetKeyTile;
  const auto capacity = (start + rows + tile - 1) / tile * tile;
  constexpr float eps = 1e-5F;
  const auto queries = Input(rows, 4096, 618);
  const auto keys = Input(rows, 256, 309);
  const auto values = Input(rows, 256, 844);
  const auto qw = Input(1, 128, 387);
  const auto kw = Input(1, 128, 782);
  const auto cosines = Input(start + rows, 64, 483);
  const auto sines = Input(start + rows, 64, 821);
  Device q(rows * 4096 * 4), k(rows * 256 * 4), v(rows * 256 * 4), qweight(512),
      kweight(512), kc(capacity * 512), vc(capacity * 512),
      c(cosines.size() * 4), s(sines.size() * 4);
  v.Put(values.data(), values.size() * 4);
  qweight.Put(qw.data(), 512);
  kweight.Put(kw.data(), 512);
  c.Put(cosines.data(), cosines.size() * 4);
  s.Put(sines.data(), sines.size() * 4);
  const auto reset = [&] {
    q.Put(queries.data(), queries.size() * 4);
    k.Put(keys.data(), keys.size() * 4);
    Hip(hipMemset(kc.data(), 0xa5, capacity * 512), "clear key cache");
    Hip(hipMemset(vc.data(), 0xa5, capacity * 512), "clear value cache");
  };
  const auto separate = [&] {
    gguf_ops::HeadRmsNorm(q.f(), qweight.f(), rows, 32, 128, 4096, eps,
                          nullptr);
    gguf_ops::HeadRmsNorm(k.f(), kweight.f(), rows, 2, 128, 256, eps, nullptr);
    if (rotate)
      gguf_ops::RopeNorm(q.f(), k.f(), rows, 32, 2, 128, start, c.f(), s.f(),
                         nullptr);
    gguf_ops::WriteKv(k.f(), v.f(), kc.data(), vc.data(), rows, 256, start,
                      false, nullptr);
  };
  const auto fused = [&] {
    gguf_ops::PrepareHeads128(q.f(), k.f(), v.f(), qweight.f(), kweight.f(),
                              kc.data(), vc.data(), rows, start, eps,
                              rotate ? c.f() : nullptr,
                              rotate ? s.f() : nullptr, nullptr);
  };
  reset();
  separate();
  const auto expected = q.Get<float>(queries.size());
  const auto k0 = kc.Get<std::uint16_t>(capacity * 256);
  const auto v0 = vc.Get<std::uint16_t>(capacity * 256);
  reset();
  fused();
  Expect(SameBits(expected, q.Get<float>(queries.size())), "fused query heads");
  Expect(k0 == kc.Get<std::uint16_t>(k0.size()), "fused keys");
  Expect(v0 == vc.Get<std::uint16_t>(v0.size()), "fused values");
  reset();
  gguf_ops::PrepareHeads128(q.f(), k.f(), v.f(), qweight.f(), kweight.f(),
                            kc.data(), vc.data(), rows, start, eps,
                            rotate ? c.f() : nullptr, rotate ? s.f() : nullptr,
                            nullptr, true);
  std::vector<std::uint16_t> tiled;
  tiled.reserve(k0.size());
  for (std::size_t base = 0; base < capacity; base += tile)
    for (std::size_t col = 0; col < 256; col += 8)
      for (std::size_t row = base; row < base + tile; ++row)
        for (std::size_t j = 0; j < 8; ++j)
          tiled.push_back(k0[row * 256 + col + j]);
  Expect(tiled == kc.Get<std::uint16_t>(tiled.size()), "fused tiled keys");
  Expect(v0 == vc.Get<std::uint16_t>(v0.size()), "tiled values");
  Expect(SameBits(expected, q.Get<float>(queries.size())), "tiled queries");
  const auto before = Milliseconds(separate);
  const auto after = Milliseconds(fused);
  std::printf("heads rows %2zu rotate %d: separate %.4f ms, fused %.4f ms\n",
              rows, int(rotate), before, after);
}

// A 16-row verification block, including all five interleaved tap offsets.
// The reference packs the original host readbacks as DrafterSource does.
void DeviceTapTest() {
  constexpr std::size_t rows = 16, width = 6656, count = rows * width;
  constexpr std::size_t bytes = count * sizeof(float);
  const auto weights = Input(1, width, 507);
  Device branch(bytes), weight(width * sizeof(float)), residual(bytes),
      taps(5 * bytes);
  weight.Put(weights.data(), width * sizeof(float));
  std::vector<float> packed(5 * count);
  for (std::size_t layer = 0; layer < 5; ++layer) {
    const auto x = Input(rows, width, 143 + layer);
    const auto b = Input(rows, width, 46 + layer);
    branch.Put(b.data(), bytes);
    residual.Put(x.data(), bytes);
    gguf_ops::PostNormAdd(branch.f(), weight.f(), residual.f(), rows, width,
                          1e-8F, nullptr);
    const auto host = residual.Get<float>(count);
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(host.data() + r * width, width,
                  packed.data() + (5 * r + layer) * width);
    residual.Put(x.data(), bytes);
    gguf_ops::PostNormAdd(branch.f(), weight.f(), residual.f(), rows, width,
                          1e-8F, nullptr, taps.f() + layer * width, 5 * width);
    Expect(SameBits(host, residual.Get<float>(count)),
           "device tap changed the residual");
  }
  Expect(SameBits(packed, taps.Get<float>(packed.size())),
         "device taps differ from the host-packed block");
}

void SoftcapArgmaxTest() {
  // A NaN at zero wins. Elsewhere NaNs lose. Saturated logits tie
  // only after capping, and the earlier id must win across tiles.
  constexpr std::size_t rows = 5, stride = 8201,
                        bytes = rows * stride * sizeof(float);
  Device values(bytes), scratch(512), ids(rows * sizeof(std::int32_t));
  auto input = Input(rows, stride, 37);
  input[0] = NAN;
  input[8] = INFINITY;
  input[stride + 1] = NAN;
  input[stride + 7000] = INFINITY;
  input[2 * stride + 1] = 800;
  input[2 * stride + 8192] = 900;
  std::fill_n(input.begin() + 3 * stride, stride, -INFINITY);
  input.back() = INFINITY;
  for (const float cap : {0.F, 20.F}) {
    values.Put(input.data(), bytes);
    gguf_ops::Softcap(values.f(), input.size(), 0.75F, cap, nullptr);
    const auto capped = values.Get<float>(input.size());
    for (const auto width : {stride - 1, stride}) {
      values.Put(input.data(), bytes);
      gguf_ops::SoftcapArgmaxRows(
          values.f(), rows, stride, width, 0.75F, cap, scratch.data(), 512,
          static_cast<std::int32_t*>(ids.data()), nullptr);
      const auto got = ids.Get<std::int32_t>(rows);
      for (std::size_t r = 0; r < rows; ++r) {
        const auto* row = capped.data() + r * stride;
        std::size_t best = 0;
        for (std::size_t i = 1; i < width; ++i)
          if (row[i] > row[best])
            best = i;
        Expect(got[r] == static_cast<std::int32_t>(best),
               "post-softcap argmax row " + std::to_string(r));
      }
    }
  }
}

// Phase 15A/15C (device buffers only): the split-K verification
// attention. Target: TiledAttention128 and TiledAttention128TargetFromPtr
// with split_scratch (16 * 32 * 32 * 130 floats, the production size)
// against the FP32 Attention128Kernel route (gguf_ops::Attention) within
// 5e-3, rows 6 and 16 at start 2100 with the 2048 window over the 2112
// ring, so the window wraps the boundary. Draft:
// TiledAttention128DraftFromPtr with split_scratch against the same call
// without it (ParallelAttention128<4, true>) within 5e-3 over the
// eight-KV-head cache in the tiled KeyOffset<true> layout.
void SplitKVerifyAttentionTest() {
  std::puts("split-K verification attention parity (15A/15C)");
  constexpr std::size_t dim = 128, heads = 32, kv = 2;
  constexpr std::size_t hidden = heads * dim, width = kv * dim;
  constexpr std::size_t window = 2048, capacity = 2112;
  constexpr std::size_t first = 2100;  // the ring wraps inside the window
  const float scale = 1.F / std::sqrt(float(dim));
  // The tiled target K layout stores whole 64-row tiles past the last
  // row.
  const std::size_t tiled_rows = ((first + 16 + 63) / 64) * 64;
  const auto queries = Input(first + 16, hidden, 153);
  const auto keys = Input(first + 16, width, 976);
  const auto values = Input(first + 16, width, 355);
  Device q(queries.size() * sizeof(float)), k(keys.size() * sizeof(float)),
      v(values.size() * sizeof(float)), out(16 * hidden * sizeof(float)),
      kc(capacity * width * 2), vc(capacity * width * 2),
      tiled(tiled_rows * width * 2),
      scratch(16 * 32 * 32 * 130 * sizeof(float)),
      d_start(sizeof(std::size_t));
  q.Put(queries.data(), queries.size() * sizeof(float));
  k.Put(keys.data(), keys.size() * sizeof(float));
  v.Put(values.data(), values.size() * sizeof(float));
  d_start.Put(&first, sizeof(first));
  const auto* d_first = static_cast<const std::size_t*>(d_start.data());
  gguf_ops::WriteKv(k.f(), v.f(), kc.data(), vc.data(), first + 16, width, 0,
                    false, nullptr, false, capacity);
  gguf_ops::WriteKv(k.f(), v.f(), tiled.data(), vc.data(), first + 16, width,
                    0, false, nullptr, true, capacity);
  for (const std::size_t rows : {std::size_t(6), std::size_t(16)}) {
    // The FP32 reference over the linear cache.
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    gguf_ops::Attention(q.f(), kc.data(), vc.data(), out.f(), rows, first,
                        heads, kv, dim, window, scale, false, nullptr,
                        capacity);
    const auto expected = out.Get<float>(rows * hidden);
    // The split-K tiled target route, launch-time start and d_start.
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    gguf_ops::TiledAttention128(q.f(), tiled.data(), vc.data(), out.f(), rows,
                                first, window, scale, nullptr, std::nullopt,
                                capacity, scratch.data());
    const auto tiled_split = out.Get<float>(rows * hidden);
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    gguf_ops::TiledAttention128TargetFromPtr(q.f(), tiled.data(), vc.data(),
                                             out.f(), rows, d_first, window,
                                             scale, nullptr, capacity,
                                             scratch.data());
    const auto target_split = out.Get<float>(rows * hidden);
    float worst = 0.F;
    for (std::size_t i = 0; i < tiled_split.size(); ++i) {
      worst = std::max(worst, std::fabs(tiled_split[i] - expected[i]));
      worst =
          std::max(worst, std::fabs(target_split[i] - expected[i]));
    }
    Expect(worst < 5e-3f,
           "split-K tiled attention at " + std::to_string(first) +
               ", rows " + std::to_string(rows) + ": max abs error " +
               std::to_string(worst));
    std::printf("split-K tiled rows %2zu start %4zu window %4zu: vs FP32 "
                "kernel %.3e\n",
                rows, first, window, worst);
  }
  // The draft route: the eight-KV-head ring cache in the tiled
  // KeyOffset<true> layout (tile 16, width 1024), filled through the
  // ring slots so the window wraps the boundary.
  constexpr std::size_t draft_width = 8 * dim;
  const std::size_t draft_tiles = (capacity + 15) / 16;
  std::vector<__half> dk(draft_tiles * 16 * draft_width),
      dv(capacity * draft_width);
  std::uint64_t seed = 0x15C7;
  const auto next = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return float(static_cast<double>(seed >> 11) / 9007199254740992.0 *
                     2.0 -
                 1.0);
  };
  for (std::size_t p = 0; p < first + 16; ++p) {
    const std::size_t slot = p % capacity;
    for (std::size_t h = 0; h < 8; ++h)
      for (std::size_t c = 0; c < dim; ++c) {
        const std::size_t channel = h * dim + c;
        dk[(slot / 16) * (16 * draft_width) + (channel / 8) * (16 * 8) +
               (slot % 16) * 8 + channel % 8] = __float2half(next());
        dv[slot * draft_width + channel] = __float2half(next());
      }
  }
  Device dkd(dk.size() * sizeof(__half)), dvd(dv.size() * sizeof(__half));
  dkd.Put(dk.data(), dk.size() * sizeof(__half));
  dvd.Put(dv.data(), dv.size() * sizeof(__half));
  for (const std::size_t rows : {std::size_t(6), std::size_t(16)}) {
    // n_offset is the last row of the draft block beyond d_start.
    const std::size_t n_offset = rows - 1;
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    gguf_ops::TiledAttention128DraftFromPtr(q.f(), dkd.data(), dvd.data(),
                                            out.f(), rows, d_first, n_offset,
                                            window, scale, nullptr, capacity,
                                            nullptr);
    const auto reference = out.Get<float>(rows * hidden);
    Hip(hipMemset(out.data(), 0, rows * hidden * sizeof(float)),
        "clear output");
    gguf_ops::TiledAttention128DraftFromPtr(q.f(), dkd.data(), dvd.data(),
                                            out.f(), rows, d_first, n_offset,
                                            window, scale, nullptr, capacity,
                                            scratch.data());
    const auto split = out.Get<float>(rows * hidden);
    float worst = 0.F;
    for (std::size_t i = 0; i < split.size(); ++i)
      worst = std::max(worst, std::fabs(split[i] - reference[i]));
    Expect(worst < 5e-3f,
           "split-K draft attention at " + std::to_string(first) +
               ", rows " + std::to_string(rows) + ": max abs error " +
               std::to_string(worst));
    std::printf("split-K draft rows %2zu start %4zu window %4zu: vs "
                "parallel %.3e\n",
                rows, first, window, worst);
  }
}

int AttentionTest() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP  no HIP device\n";
    return 77;
  }
  for (const std::size_t rows : {1, 4, 9, 16, 64}) {
    FusedHeadsTest(rows, false);
    FusedHeadsTest(rows, true);
  }
  AttentionShape(false);
  AttentionShape(true);
  FlashPrefillParityTest();
  SplitKVerifyAttentionTest();
  SoftcapArgmaxTest();
  DeviceTapTest();
  for (const auto rows : {1, 5, 6, 9, 16, 64})
    PostNormTest(rows);
  if (!failures)
    std::puts("attention and post norm: all outputs within tolerance");
  return failures ? 1 : 0;
}

// Time the actual layer shapes with the same activations on each path.
// Compare projections only. Packing the input and rearranging the weights
// happen before the events. Measurements have no pass/fail threshold.
void UniformMatrix(const GgufTensor& t,
                   const std::vector<std::uint8_t>& bytes) {
  const auto m = t.rows(), k = t.cols();
  Device original(bytes.size()), packed(bytes.size());
  original.Put(bytes.data(), bytes.size());
  const GgufDeviceTensor plain{original.data(), t.type, k, m, t.row_bytes()};
  if (!w4a8::HasUniformGroups(std::span(&plain, 1), nullptr)) {
    std::cout << "W4A8 skipped nonuniform " << t.name << "\n";
    return;
  }
  packed.Put(bytes.data(), bytes.size());
  auto tiled = plain;
  tiled.data = packed.data();
  w4a8::RepackLayer(packed.data(), tiled, nullptr);
  tiled.layout = GgufLayout::kW4A8;

  const auto values = Input(64, k, 9753);
  Device x(values.size() * sizeof(float)), y(64 * m * sizeof(float));
  x.Put(values.data(), values.size() * sizeof(float));
  w4a8::Workspace activations;
  activations.Allocate(nullptr);
  for (const std::size_t rows : {1, 4, 5, 8, 9, 16, 17, 32, 48, 64}) {
    auto measure = [&](const GgufDeviceTensor& w) {
      Hip(hipMemset(y.data(), 0xff, rows * m * sizeof(float)), "poison output");
      activations.Prepare(x.f(), rows, k, nullptr, nullptr, 0.F, w.layout);
      return Milliseconds([&] { activations.Project(w, y.f(), nullptr); });
    };
    const auto baseline = measure(plain);
    const auto expected = y.Get<float>(rows * m);
    const auto current = measure(tiled);
    Expect(SameBits(expected, y.Get<float>(rows * m)),
           t.name + ": W4A8 layouts differ at " + std::to_string(rows));
    std::printf("W4A8 %s rows %zu: canonical %.5f ms, tiled %.5f ms\n",
                t.name.c_str(), rows, baseline, current);
  }

  // Reuse the second allocation for compact FP32. Baseline is the
  // original 1.5 path with uniform decoding only at 16+ rows.
  packed.Put(bytes.data(), bytes.size());
  auto compact = plain;
  compact.data = packed.data();
  gguf_ops::RepackCompact(packed.data(), compact, nullptr);
  compact.layout = GgufLayout::kCompact;
  for (const std::size_t rows : {1, 4, 5, 8, 9, 16, 64}) {
    auto measure = [&](const GgufDeviceTensor& w, bool uniform) {
      Hip(hipMemset(y.data(), 0xff, rows * m * sizeof(float)), "poison output");
      const gguf_ops::MatmulRoute route{true, true, true, uniform, w.layout};
      return Milliseconds([&] {
        gguf_ops::KQuantMatmul(t.type, w.data, x.f(), y.f(), m, k, rows, route,
                               nullptr);
      });
    };
    const auto baseline = measure(plain, rows >= 16);
    const auto expected = y.Get<float>(rows * m);
    const auto current = measure(compact, true);
    Expect(SameBits(expected, y.Get<float>(rows * m)),
           t.name + ": FP32 layouts differ at " + std::to_string(rows));
    std::printf("FP32 %s rows %zu: canonical %.5f ms, compact %.5f ms\n",
                t.name.c_str(), rows, baseline, current);
  }
}

// Compare both layer-zero projections plus the real pointwise SiLU with
// the fused kernel, including every padded token and every channel.
void PairedFfn(std::ifstream& input, const GgufTensor& gate,
               const GgufTensor& up, Device& x) {
  constexpr std::size_t k = 6656, m = 19968;
  constexpr auto type = QuantType::kQ4_K;
  const auto stride = RowBytes(type, k);
  Device a(m * stride), b(m * stride);
  auto upload = [&](const GgufTensor& t, Device& dest) {
    if (t.type != type || t.rows() != m || t.cols() != k)
      throw std::invalid_argument("unexpected FFN geometry");
    const auto bytes = Read(input, t, 0, m);
    dest.Put(bytes.data(), bytes.size());
    return GgufDeviceTensor{dest.data(), type, k, m, stride};
  };
  std::array weights{upload(gate, a), upload(up, b)};
  if (!w4a8::HasUniformGroups(weights, nullptr))
    return;
  gguf_ops::RepackCompact(a.data(), weights[0], nullptr);
  gguf_ops::RepackCompact(b.data(), weights[1], nullptr);
  for (auto& w : weights)
    w.layout = GgufLayout::kCompact;
  Device out(64 * m * sizeof(float)), temp(64 * m * sizeof(float));
  auto rejects = [&](GgufDeviceTensor second, const float* input, int width) {
    try {
      gguf_ops::ProjectSwiGlu(weights[0], second, input, out.f(), width,
                              nullptr);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  auto invalid = weights[1];
  invalid.layout = GgufLayout::kCanonical;
  Expect(rejects(invalid, x.f(), 4), "reject a canonical up projection");
  invalid = weights[1];
  invalid.row_bytes -= 1;
  Expect(rejects(invalid, x.f(), 4), "reject malformed up row stride");
  Expect(rejects(weights[1], x.f(), 3), "reject unsupported SwiGLU width");
  Expect(rejects(weights[1], x.f() + 1, 4), "reject misaligned FFN input");
  const gguf_ops::MatmulRoute route{true, true, true, true,
                                    GgufLayout::kCompact};
  for (std::size_t width : {4, 5, 8, 9, 16, 64}) {
    auto separate = [&] {
      gguf_ops::KQuantMatmul(type, a.data(), x.f(), out.f(), m, k, width, route,
                             nullptr);
      gguf_ops::KQuantMatmul(type, b.data(), x.f(), temp.f(), m, k, width,
                             route, nullptr);
      gguf_ops::SwiGlu(out.f(), temp.f(), width * m, nullptr);
    };
    auto fused = [&] {
      gguf_ops::ProjectSwiGlu(weights[0], weights[1], x.f(), out.f(), width,
                              nullptr);
    };
    const auto first = Milliseconds(separate);
    const auto expected = out.Get<float>(width * m);
    Hip(hipMemset(out.data(), 0xff, width * m * sizeof(float)), "poison FFN");
    const auto second = Milliseconds(fused);
    Expect(SameBits(expected, out.Get<float>(width * m)),
           "compact SwiGLU differs at width " + std::to_string(width));
    const auto third = Milliseconds(fused);
    const auto last = Milliseconds(separate);
    std::printf("FP32 SwiGLU rows %zu: separate %.6f ms, fused %.6f ms\n",
                width, (first + last) / 2, (second + third) / 2);
  }
}

int Main() {
  if (!muse_test::AnyMainConfigured()) {
    std::cout << "GUFO_MUSE_GLIMMER_GGUF_FILE is not set; skipped\n";
    return 77;
  }
  auto main = muse_test::MainFileVariable();
  if (!main)
    main = FindMainGguf(*muse_test::DirectoryVariable());
  if (!main)
    throw std::runtime_error(
        "no muse-glimmer GGUF in GUFO_MUSE_GLIMMER_GGUF_FILE or "
        "GUFO_MUSE_GLIMMER_GGUF");
  std::cout << "file: " << main->filename().string() << " ("
            << OpenGgufFiles(*main).TypeSummary() << ")\n";
  const auto files = OpenGgufFiles(*main);
  std::ifstream input(*main, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + main->string());
  std::map<std::string, const GgufTensor*> classes;
  std::map<std::string, std::size_t> tensors;  // per class, for the pass time
  for (const auto& t : files.tensors) {
    if (!IsBlockType(t.type) || t.role == GgufRole::kTokenEmbd ||
        t.role == GgufRole::kOutput)
      continue;
    const auto key = std::string(QuantTypeName(t.type)) + " " +
                     std::to_string(t.cols()) + "x" + std::to_string(t.rows());
    classes.emplace(key, &t);
    ++tensors[key];
  }
  double pass[6] = {};
  const bool uniform_candidate = w4a8::IsUniformCandidate(files);
  if (uniform_candidate) {
    std::vector<std::uint8_t> layers;
    for (auto role : {GgufRole::kAttnQ, GgufRole::kAttnGate, GgufRole::kAttnK,
                      GgufRole::kAttnV}) {
      const auto& t = files.Find(role, 0);
      const auto bytes = Read(input, t, 0, t.rows());
      layers.insert(layers.end(), bytes.begin(), bytes.end());
    }
    const auto values = Input(64, 6656, 9753);
    Device x(values.size() * sizeof(float));
    x.Put(values.data(), values.size() * sizeof(float));
    GroupedProjections(layers, x, true);
    PairedFfn(input, files.Find(GgufRole::kFfnGate, 0),
              files.Find(GgufRole::kFfnUp, 0), x);
    w4a8::Workspace activations;
    activations.Allocate(nullptr);
    GroupedProjections(layers, x, true, &activations);
  }
  for (const auto& [key, t] : classes) {
    const auto bytes = Read(input, *t, 0, t->rows());
    const auto widths = Matrix(t->name, *t, bytes, t->rows());
    if (uniform_candidate)
      UniformMatrix(*t, bytes);
    for (std::size_t i = 0; i < 6; ++i)
      pass[i] += widths.ms[i] * static_cast<double>(tensors[key]);
  }
  std::cout
      << "classes: " << classes.size() + 2
      << " (type, shape) matrix classes plus output.weight and token_embd\n";
  const auto& head = files.Find(GgufRole::kOutput);
  Matrix("output.weight rows 1000..1063", head, Read(input, head, 1000, 64),
         64);
  // M4 (verify): the head shape, and the expected time of one target pass.
  const auto head_ms = HeadSlice(head, input);
  for (std::size_t i = 0; i < 6; ++i)
    std::printf(
        "expected target pass at %2zu rows: projections %.1f ms + "
        "head %.1f ms (sum of single launches; attention, norms and "
        "taps not included)\n",
        kWidths[i], pass[i], head_ms.ms[i]);
  const auto& embd = files.Find(GgufRole::kTokenEmbd);
  Embedding(files.config, embd, Read(input, embd, 1000, 64), 1000);
  if (failures) {
    std::cout << "muse_glimmer.gpu.q4_kernels: " << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "muse_glimmer.gpu.q4_kernels: K2 pass (" << classes.size() + 2
            << " classes)\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::strcmp(argv[1], "--attention") == 0)
      return AttentionTest();
    if (argc == 2 && std::strcmp(argv[1], "--w4a8") == 0)
      return W4A8Test();
    if (argc == 2 && std::strcmp(argv[1], "--q4-kv") == 0)
      return GlobalKvTest();
    if (argc != 1)
      throw std::invalid_argument(
          "usage: gpu_q4_kernels_test [--attention|--w4a8|--q4-kv]");
    return Main();
  } catch (const std::exception& error) {
    std::cerr << "muse_glimmer.gpu.q4_kernels: " << error.what() << "\n";
    return 1;
  }
}
