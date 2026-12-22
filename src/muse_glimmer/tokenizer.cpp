// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
// (src/hymemory/tokenizer.cpp, Apache-2.0). Changes: namespace renamed to
// muse_glimmer; the chat context follows Muse's template (reasoning_strength,
// image parts, assistant reasoning_content, current_date) instead of
// Hy-Memory's reasoning_effort and text-only context; tool calling is refused.
#include "tokenizer.hpp"

#include <algorithm>
#include <ctime>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "tokenizer_bridge.h"

namespace muse_glimmer {
namespace {
using Json = gufo::json::Value;

std::string Take(MuseGlimmerBytes bytes) {
  std::string result;
  if (bytes.len)
    result.assign(reinterpret_cast<const char*>(bytes.data), bytes.len);
  muse_glimmer_bytes_free(bytes);
  return result;
}
void Check(int code, MuseGlimmerBytes error) {
  auto message = Take(error);
  if (code != 0)
    throw std::runtime_error("MuseGlimmer tokenizer: " + message);
}
const std::uint8_t* Bytes(std::string_view value) {
  return reinterpret_cast<const std::uint8_t*>(value.data());
}
std::string Role(gufo::ext::ChatRole role) {
  switch (role) {
    case gufo::ext::ChatRole::kSystem:
      return "system";
    case gufo::ext::ChatRole::kDeveloper:
      return "developer";
    case gufo::ext::ChatRole::kUser:
      return "user";
    case gufo::ext::ChatRole::kAssistant:
      return "assistant";
    case gufo::ext::ChatRole::kTool:
      return "tool";
  }
  throw std::invalid_argument("MuseGlimmer: invalid chat role");
}
// Template variable `reasoning_strength`: the template's own default is
// "high". Mapping from the host's effort levels is assumed (the model card
// names no other values): minimal and low -> "low", medium -> "medium",
// everything above -> "high". Reasoning explicitly off -> "low".
const char* Strength(const gufo::ext::ChatRequest& request) {
  if (request.reasoning.enabled == false)
    return "low";
  if (!request.reasoning.effort)
    return nullptr;
  switch (*request.reasoning.effort) {
    case gufo::ReasoningEffort::kMinimal:
    case gufo::ReasoningEffort::kLow:
      return "low";
    case gufo::ReasoningEffort::kMedium:
      return "medium";
    default:
      return "high";
  }
}
std::string LocalDate() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char buffer[16];
  std::strftime(buffer, sizeof buffer, "%Y-%m-%d", &local);
  return buffer;
}
Json TextPart(std::string_view text) {
  Json part = Json::object();
  part["type"] = "text";
  part["text"] = std::string(text);
  return part;
}
Json Content(const gufo::ext::ChatMessage& message) {
  const std::string content = message.content + message.framing_suffix;
  if (message.images.empty())
    return Json(content);
  // Images keep their byte offsets into `content`; the template renders an
  // image part as `<|patch|>` and the processor expands it later.
  Json parts = Json::array();
  std::size_t at = 0;
  for (const auto& image : message.images) {
    const std::size_t offset = std::min(image.offset, content.size());
    if (offset < at)
      throw std::invalid_argument(
          "Muse-Glimmer: image offsets are not ordered");
    if (offset > at)
      parts.push_back(
          TextPart(std::string_view(content).substr(at, offset - at)));
    Json part = Json::object();
    part["type"] = "image";
    parts.push_back(std::move(part));
    at = offset;
  }
  if (at < content.size())
    parts.push_back(TextPart(std::string_view(content).substr(at)));
  return parts;
}
Json ParseJsonOrString(std::string_view text) {
  try {
    return gufo::json::parse(text);
  } catch (const std::exception&) {
    return Json(std::string(text));
  }
}

Json BuildTool(const gufo::ext::ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    try {
      auto parsed = gufo::json::parse(tool.definition_json);
      if (parsed.is_object())
        return parsed;
    } catch (const std::exception&) {
    }
  }
  Json fn = Json::object();
  fn["name"] = tool.name;
  fn["description"] = tool.description;
  Json params = Json::object();
  if (!tool.parameters_json.empty()) {
    try {
      auto parsed = gufo::json::parse(tool.parameters_json);
      if (parsed.is_object())
        params = std::move(parsed);
    } catch (const std::exception&) {
    }
  }
  fn["parameters"] = std::move(params);
  Json item = Json::object();
  item["type"] = "function";
  item["function"] = std::move(fn);
  return item;
}

Json BuildToolCall(const gufo::ext::ChatMessage::ToolCall& tc) {
  Json args = Json::object();
  if (!tc.arguments.empty()) {
    for (const auto& arg : tc.arguments) {
      if (arg.is_string) {
        args[arg.name] = arg.value;
      } else {
        args[arg.name] = ParseJsonOrString(arg.value);
      }
    }
  } else if (tc.partial_arguments && !tc.partial_arguments->empty()) {
    try {
      auto parsed = gufo::json::parse(*tc.partial_arguments);
      if (parsed.is_object())
        args = std::move(parsed);
    } catch (const std::exception&) {
    }
  }
  Json fn = Json::object();
  fn["name"] = tc.name;
  fn["arguments"] = std::move(args);
  Json item = Json::object();
  if (!tc.id.empty())
    item["id"] = tc.id;
  item["type"] = "function";
  item["function"] = std::move(fn);
  return item;
}

Json Context(const gufo::ext::ChatRequest& request, bool generation,
             std::string_view date, bool allow_tools) {
  if (request.messages.empty())
    throw std::invalid_argument("Muse-Glimmer chat has no messages");
  if (!allow_tools &&
      (!request.tools.empty() || !request.forced_tool_name.empty() ||
       request.tool_choice == gufo::ext::ChatRequest::ToolChoice::kRequired)) {
    throw std::invalid_argument(
        "Muse-Glimmer 0.1.0 does not provide tool calling");
  }
  Json context = Json::object();
  context["add_generation_prompt"] = generation;
  context["current_date"] = date.empty() ? LocalDate() : std::string(date);
  // The releases read different variables. Leave both unset for each
  // template's native default (high in 1.0, xhigh in 1.5).
  if (const char* strength = Strength(request)) {
    context["reasoning_strength"] = std::string(strength);
    const auto effort = request.reasoning.effort;
    const bool xhigh = request.reasoning.enabled != false &&
                       (effort == gufo::ReasoningEffort::kXHigh ||
                        effort == gufo::ReasoningEffort::kMax);
    context["reasoning_effort"] = std::string(xhigh ? "xhigh" : strength);
  }
  const bool has_tool_history = std::any_of(
      request.messages.begin(), request.messages.end(), [](const auto& m) {
        return m.role == gufo::ext::ChatRole::kTool || !m.tool_calls.empty();
      });
  if (allow_tools && !request.tools.empty() &&
      (request.tool_choice != gufo::ext::ChatRequest::ToolChoice::kNone ||
       has_tool_history)) {
    Json tools = Json::array();
    for (const auto& tool : request.tools)
      tools.push_back(BuildTool(tool));
    context["tools"] = std::move(tools);
  }
  Json messages = Json::array();
  for (const auto& message : request.messages) {
    if (!allow_tools &&
        (message.role == gufo::ext::ChatRole::kTool ||
         !message.tool_calls.empty() || !message.tool_call_id.empty())) {
      throw std::invalid_argument(
          "Muse-Glimmer 0.1.0 does not provide tool calling");
    }
    if (message.role == gufo::ext::ChatRole::kDeveloper)
      throw std::invalid_argument(
          "Muse-Glimmer's template has no developer role");
    if (!message.images.empty() && message.role != gufo::ext::ChatRole::kUser)
      throw std::invalid_argument(
          "Muse-Glimmer accepts images in user messages only");
    Json item = Json::object();
    item["role"] = Role(message.role);
    item["content"] = Content(message);
    if (allow_tools && message.role == gufo::ext::ChatRole::kTool) {
      if (!message.name.empty())
        item["name"] = message.name;
      if (!message.tool_call_id.empty())
        item["tool_call_id"] = message.tool_call_id;
    }
    if (allow_tools && !message.tool_calls.empty()) {
      Json calls = Json::array();
      for (const auto& tc : message.tool_calls)
        calls.push_back(BuildToolCall(tc));
      item["tool_calls"] = std::move(calls);
    }
    if (request.reasoning.preserve_thinking != false &&
        message.role == gufo::ext::ChatRole::kAssistant &&
        !message.thought.empty())
      item["reasoning_content"] = message.thought;
    messages.push_back(std::move(item));
  }
  context["messages"] = std::move(messages);
  return context;
}
}  // namespace

struct Tokenizer::Impl {
  MuseGlimmerTokenizerHandle* handle = nullptr;
  mutable std::once_flag pieces_once;
  mutable std::vector<std::string> pieces;
  ~Impl() { muse_glimmer_tokenizer_close(handle); }
};
Tokenizer::Tokenizer(const std::filesystem::path& model_dir)
    : impl_(std::make_unique<Impl>()) {
  MuseGlimmerBytes error{};
  const auto path = model_dir.string();
  impl_->handle = muse_glimmer_tokenizer_open(Bytes(path), path.size(), &error);
  Check(impl_->handle ? 0 : -1, error);
}
Tokenizer::Tokenizer(const std::filesystem::path& dir,
                     const GgufTokenizerSource& source)
    : impl_(std::make_unique<Impl>()) {
  if (source.stop_ids.empty())
    throw std::invalid_argument("MuseGlimmer tokenizer: no stop ids");
  std::vector<std::uint32_t> stops;
  for (const auto id : source.stop_ids) {
    if (id < 0)
      throw std::invalid_argument("MuseGlimmer tokenizer: negative stop id");
    stops.push_back(static_cast<std::uint32_t>(id));
  }
  if (source.bos_id < 0)
    throw std::invalid_argument("MuseGlimmer tokenizer: negative BOS id");
  MuseGlimmerBytes error{};
  const auto path = dir.string();
  impl_->handle = muse_glimmer_tokenizer_open_gguf(
      Bytes(path), path.size(), Bytes(source.chat_template),
      source.chat_template.size(), static_cast<std::uint32_t>(source.bos_id),
      stops.data(), stops.size(), &error);
  Check(impl_->handle ? 0 : -1, error);
}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
std::vector<std::int32_t> Tokenizer::Encode(std::string_view text,
                                            bool special) const {
  MuseGlimmerIds ids{};
  MuseGlimmerBytes error{};
  const auto code = muse_glimmer_tokenizer_encode(
      impl_->handle, Bytes(text), text.size(), special, &ids, &error);
  Check(code, error);
  std::vector<std::int32_t> result;
  if (ids.len)
    result.assign(ids.data, ids.data + ids.len);
  muse_glimmer_ids_free(ids);
  return result;
}
std::string Tokenizer::Decode(std::span<const std::int32_t> ids,
                              bool skip_special) const {
  MuseGlimmerBytes out{}, error{};
  const auto code = muse_glimmer_tokenizer_decode(
      impl_->handle, ids.data(), ids.size(), skip_special, &out, &error);
  Check(code, error);
  return Take(out);
}
std::uint32_t Tokenizer::VocabularySize() const {
  return muse_glimmer_tokenizer_vocab_size(impl_->handle);
}
std::int32_t Tokenizer::TokenId(std::string_view spelling) const {
  return muse_glimmer_tokenizer_token_id(impl_->handle, Bytes(spelling),
                                         spelling.size());
}
bool Tokenizer::IsStop(std::int32_t id) const {
  return muse_glimmer_tokenizer_is_stop(impl_->handle, id) != 0;
}
const std::vector<std::string>& Tokenizer::Pieces() const {
  std::call_once(impl_->pieces_once, [&] {
    std::vector<std::string> pieces;
    pieces.reserve(VocabularySize());
    for (std::uint32_t id = 0; id < VocabularySize(); ++id) {
      MuseGlimmerBytes out{}, error{};
      const auto code =
          muse_glimmer_tokenizer_piece(impl_->handle, id, &out, &error);
      Check(code, error);
      pieces.push_back(Take(out));
    }
    impl_->pieces = std::move(pieces);
  });
  return impl_->pieces;
}
std::string Tokenizer::RenderChatJson(std::string_view json) const {
  MuseGlimmerBytes out{}, error{};
  const auto code = muse_glimmer_tokenizer_render(impl_->handle, Bytes(json),
                                                  json.size(), &out, &error);
  Check(code, error);
  return Take(out);
}
std::string Tokenizer::RenderChat(const gufo::ext::ChatRequest& request,
                                  bool generation,
                                  std::string_view current_date,
                                  bool allow_tools) const {
  return RenderChatJson(Context(request, generation, current_date, allow_tools)
                            .dump(Json::Numbers::kAsParsed));
}
}  // namespace muse_glimmer
