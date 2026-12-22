// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension @ 8f420cae
// (src/hymemory/tokenizer.hpp, Apache-2.0). Changes: namespace renamed to
// muse_glimmer; the stop set is Muse's two generation EOS ids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::ext {
struct ChatRequest;
}

namespace muse_glimmer {

// What a GGUF container supplies in place of config.json,
// generation_config.json and chat_template.jinja (release 0.3.0): the chat
// template string (tokenizer.chat_template), the BOS id and the stop ids
// (tokenizer.ggml.eos_token_id and eot_token_id).
struct GgufTokenizerSource {
  std::string chat_template;
  std::int32_t bos_id = 0;
  std::vector<std::int32_t> stop_ids;
};

// CPU-only Hugging Face tokenizers 0.23.1 plus MiniJinja. No Python, network
// or GPU at runtime. Reads tokenizer.json, tokenizer_config.json, config.json,
// generation_config.json and chat_template.jinja from the model directory.
class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& model_dir);
  // tokenizer.json and tokenizer_config.json come from `dir`; the template,
  // BOS and stop ids from `source`. Everything else is as for the directory
  // form above.
  Tokenizer(const std::filesystem::path& dir,
            const GgufTokenizerSource& source);
  ~Tokenizer();
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // `special` is HF's add_special_tokens (the template prepends BOS itself, so
  // rendered chats are encoded with false). Recognition of special-token
  // spellings always follows tokenizer.json.
  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text,
                                                 bool special = true) const;
  // Keeps special tokens by default.
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> ids,
                                   bool skip_special = false) const;
  [[nodiscard]] std::uint32_t VocabularySize() const;
  [[nodiscard]] std::int32_t TokenId(std::string_view spelling) const;
  // True for the generation_config.json EOS ids (200001 and 200008).
  [[nodiscard]] bool IsStop(std::int32_t id) const;
  // Raw decoder bytes, including incomplete UTF-8 fragments.
  [[nodiscard]] const std::vector<std::string>& Pieces() const;

  // Executes the model directory's unmodified chat_template.jinja. The JSON
  // variant accepts HF template variables (messages, current_date,
  // reasoning_strength, ...) and is what the conformance goldens use.
  [[nodiscard]] std::string RenderChatJson(std::string_view context_json) const;
  // Builds the template context from a Gufo request (text, image parts as
  // `<|patch|>`, assistant thoughts as reasoning_content) and renders it.
  // Tool requests and tool messages are refused in 0.1.0. `current_date`
  // empty means the local date, as HF's strftime_now would give.
  [[nodiscard]] std::string RenderChat(
      const gufo::ext::ChatRequest& request, bool add_generation_prompt = true,
      std::string_view current_date = {}, bool allow_tools = false) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace muse_glimmer
