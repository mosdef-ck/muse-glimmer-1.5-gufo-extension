// Own work (MIT); see gguf_device_model.hpp. The upload follows
// hip/device_model.hip (descriptor-only region, WeightUpload, drain on
// failure).
#include <chrono>
#include <cstdio>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <span>
#include <stdexcept>
#include <string>

#include "muse_glimmer/gguf/hip/gguf_device_model.hpp"
#include "muse_glimmer/gguf/hip/gguf_ops.hpp"
#include "muse_glimmer/gguf/hip/w4a8.hpp"

namespace muse_glimmer {
namespace {

// The GGUF opened read-only for WeightUpload, never mapped; closed when the
// load returns (the uploader duplicates the descriptor).
class OpenGguf {
public:
  explicit OpenGguf(const GgufFiles& files) {
    std::string error;
    file_ = gufo::platform::OpenReadFile(files.model, &error);
    if (!gufo::platform::FileValid(file_))
      throw std::runtime_error("Muse-Glimmer GGUF: cannot open " +
                               files.model.filename().string() + ": " + error);
    const auto size = gufo::platform::FileSizeBytes(file_);
    if (!size || *size != files.file_size) {
      gufo::platform::CloseFile(file_);
      throw std::runtime_error(
          "Muse-Glimmer GGUF: " + files.model.filename().string() +
          " changed size since it was validated");
    }
    region_ = {.data = nullptr,
               .size = static_cast<std::size_t>(*size),
               .file_descriptor = file_,
               .source_path = files.model};
  }
  ~OpenGguf() { gufo::platform::CloseFile(file_); }
  OpenGguf(const OpenGguf&) = delete;
  OpenGguf& operator=(const OpenGguf&) = delete;
  std::span<const gufo::core::GgufMappedRegion> regions() const {
    return {&region_, 1};
  }

private:
  gufo::platform::PlatformFile file_ = gufo::platform::kInvalidFile;
  gufo::core::GgufMappedRegion region_{};
};

void Drain(gufo::hip::WeightUpload* upload) noexcept {
  if (!upload)
    return;
  try {
    std::string ignored;
    (void)upload->Finish(&ignored);
  } catch (...) {
    std::fputs("Muse-Glimmer GGUF: weight upload drain failed\n", stderr);
  }
}

std::size_t RoleSlot(GgufRole role) {
  for (std::size_t i = 0; i < kGgufTensorsPerLayer; ++i)
    if (kGgufLayerRoles[i] == role)
      return i;
  throw std::invalid_argument("Muse-Glimmer GGUF: not a layer role");
}

}  // namespace

std::size_t GgufDeviceModel::Index(GgufRole role, int layer) const {
  switch (role) {
    case GgufRole::kTokenEmbd:
      return 0;
    case GgufRole::kOutputNorm:
      return 1 + layers_ * kGgufTensorsPerLayer;
    case GgufRole::kOutput:
      return 2 + layers_ * kGgufTensorsPerLayer;
    default:
      break;
  }
  if (layer < 0 || static_cast<std::size_t>(layer) >= layers_)
    throw std::invalid_argument("Muse-Glimmer GGUF: layer out of range");
  return 1 + static_cast<std::size_t>(layer) * kGgufTensorsPerLayer +
         RoleSlot(role);
}

GgufDeviceModel::GgufDeviceModel(const GgufFiles& files, const Log& log)
    : layers_(files.config.layers) {
  const auto count = 3 + layers_ * kGgufTensorsPerLayer;
  if (files.tensors.size() != count)
    throw std::invalid_argument(
        "Muse-Glimmer GGUF: " + std::to_string(files.tensors.size()) +
        " tensors, expected " + std::to_string(count));
  buffers_.resize(count);
  tensors_.resize(count);
  std::vector<std::size_t> slot(count);
  // Allocate everything first: an out-of-memory stops before any read.
  for (std::size_t i = 0; i < count; ++i) {
    const auto& t = files.tensors[i];
    const auto index = Index(t.role, t.layer);
    if (buffers_[index].size())
      throw std::invalid_argument("Muse-Glimmer GGUF: duplicate tensor " +
                                  t.name);
    buffers_[index].Resize(t.bytes);
    resident_ += t.bytes;
    slot[i] = index;
    tensors_[index] = {buffers_[index].data(), t.type,
                       static_cast<std::size_t>(t.cols()),
                       static_cast<std::size_t>(t.rows()),
                       static_cast<std::size_t>(t.row_bytes())};
  }
  if (log)
    log("Muse-Glimmer GGUF: allocated " + std::to_string(resident_) +
        " device bytes for " + std::to_string(count) + " tensors as stored (" +
        files.TypeSummary() + "); uploading");
  const auto begin = std::chrono::steady_clock::now();
  OpenGguf gguf(files);
  std::string error;
  auto upload = gufo::hip::WeightUpload::Create(gguf.regions(), &error);
  if (!upload)
    throw std::runtime_error("Muse-Glimmer GGUF weight upload: " + error);
  try {
    for (std::size_t i = 0; i < count; ++i) {
      const auto& t = files.tensors[i];
      if (!upload->Copy(0, t.offset, static_cast<std::size_t>(t.bytes),
                        buffers_[slot[i]].data(), &error))
        throw std::runtime_error("Muse-Glimmer GGUF weight upload of " +
                                 t.name + ": " + error);
    }
    if (!upload->Finish(&error))
      throw std::runtime_error("Muse-Glimmer GGUF weight upload: " + error);
  } catch (...) {
    // Queued copies still write into this object's buffers.
    Drain(upload.get());
    throw;
  }
  upload_seconds_ =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
}

const GgufDeviceTensor& GgufDeviceModel::Get(GgufRole role, int layer) const {
  return tensors_.at(Index(role, layer));
}

void GgufDeviceModel::RepackLayers(GgufLayout layout, hipStream_t stream) {
  if (layout != GgufLayout::kW4A8 && layout != GgufLayout::kW4A8Mixed &&
      layout != GgufLayout::kCompact && layout != GgufLayout::kCoalescedQ4K)
    throw std::invalid_argument("Muse-Glimmer GGUF: invalid repack layout");
  for (std::size_t layer = 0; layer < layers_; ++layer) {
    for (const auto role : kGgufLayerRoles) {
      if (IsVectorRole(role))
        continue;
      const auto i = Index(role, static_cast<int>(layer));
      auto& t = tensors_[i];
      if (layout == GgufLayout::kCompact) {
        gguf_ops::RepackCompact(buffers_[i].data(), t, stream);
        t.layout = layout;
      } else if (layout == GgufLayout::kW4A8Mixed ||
                 layout == GgufLayout::kCoalescedQ4K) {
        // Phase 9: only the Q4_K layer matrices of a supported shape take
        // the mixed tiling; the Q6_K matrices (and any other type or shape)
        // keep their canonical layout and read through the canonical
        // kernels. Embeddings, the shared output head and the norms are
        // never touched.
        // Phase 9B: kCoalescedQ4K produces the identical tile through the
        // same repack and only marks the descriptor differently, so the
        // lossless readers (prefill_fast.hip and w4a8::CoalescedMatmul)
        // pick it up.
        if (t.type == QuantType::kQ4_K && t.rows % 16 == 0 &&
            (t.cols == 4096 || t.cols == 6656 || t.cols == 19968) &&
            t.rows <= 202048) {
          w4a8::RepackMixedLayer(buffers_[i].data(), t, stream);
          t.layout = layout == GgufLayout::kCoalescedQ4K
                         ? GgufLayout::kCoalescedQ4K
                         : GgufLayout::kW4A8Mixed;
        } else if (t.type == QuantType::kQ6_K && t.rows % 16 == 0 &&
                   t.cols % 256 == 0) {
          // Phase 14A: the Q6_K layer matrices of these two routes take
          // the coalesced tile (w4a8::RepackCoalescedQ6K) as well; the
          // lossless readers (prefill_fast.hip and
          // w4a8::CoalescedQ6KMatmul) pick the descriptor up.
          w4a8::RepackCoalescedQ6K(buffers_[i].data(), t, stream);
          t.layout = GgufLayout::kCoalescedQ6K;
        }
      } else {
        w4a8::RepackLayer(buffers_[i].data(), t, stream);
        t.layout = layout;
      }
    }
  }
  // Phase 14A: the shared output head (Q6_K on the 1.5 target) joins the
  // coalesced route in these two layouts too; kTokenEmbd stays untouched.
  if (layout == GgufLayout::kCoalescedQ4K ||
      layout == GgufLayout::kW4A8Mixed) {
    const auto i = Index(GgufRole::kOutput, -1);
    auto& t = tensors_[i];
    if (t.type == QuantType::kQ6_K && t.rows % 16 == 0 && t.cols % 256 == 0) {
      w4a8::RepackCoalescedQ6K(buffers_[i].data(), t, stream);
      t.layout = GgufLayout::kCoalescedQ6K;
    }
  }
  native::Check(hipStreamSynchronize(stream), "repack GGUF layer matrices");
}

}  // namespace muse_glimmer
