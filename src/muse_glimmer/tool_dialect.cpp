// SPDX-License-Identifier: MIT
#include "tool_dialect.hpp"

#include <algorithm>
#include <mutex>
#include <string>

namespace muse_glimmer {
namespace {

constexpr std::string_view kBlockOpen = "<atem:function_calls>";
constexpr std::string_view kBlockClose = "</atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:invoke";
constexpr std::string_view kInvokeClose = "</atem:invoke>";
constexpr std::string_view kParamOpen = "<atem:parameter";
constexpr std::string_view kParamClose = "</atem:parameter>";
constexpr std::string_view kReasoningHeader =
    "<atem:function_calls>\n<atem:invoke name=\"";

std::string UnescapeXmlAttr(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '&') {
      const auto rest = text.substr(i);
      if (rest.starts_with("&quot;")) {
        out.push_back('"');
        i += 5;
        continue;
      }
      if (rest.starts_with("&#39;")) {
        out.push_back('\'');
        i += 4;
        continue;
      }
      if (rest.starts_with("&apos;")) {
        out.push_back('\'');
        i += 5;
        continue;
      }
      if (rest.starts_with("&lt;")) {
        out.push_back('<');
        i += 3;
        continue;
      }
      if (rest.starts_with("&gt;")) {
        out.push_back('>');
        i += 3;
        continue;
      }
      if (rest.starts_with("&amp;")) {
        out.push_back('&');
        i += 4;
        continue;
      }
    }
    out.push_back(text[i]);
  }
  return out;
}

std::size_t PartialSuffixLength(std::string_view text,
                                std::string_view token) {
  const std::size_t max_len = std::min(text.size(), token.size() - 1);
  for (std::size_t len = max_len; len > 0; --len) {
    if (text.substr(text.size() - len) == token.substr(0, len))
      return len;
  }
  return 0;
}

// Parses name="..." from an opening tag header (between tag name and '>').
bool ParseNameAttr(std::string_view attrs, std::string* name_out) {
  const std::size_t key = attrs.find("name=");
  if (key == std::string_view::npos)
    return false;
  std::size_t pos = key + 5;
  while (pos < attrs.size() && (attrs[pos] == ' ' || attrs[pos] == '\t'))
    ++pos;
  if (pos >= attrs.size() || (attrs[pos] != '"' && attrs[pos] != '\''))
    return false;
  const char quote = attrs[pos++];
  const std::size_t end = attrs.find(quote, pos);
  if (end == std::string_view::npos)
    return false;
  *name_out = UnescapeXmlAttr(attrs.substr(pos, end - pos));
  return !name_out->empty();
}

// Parses parameters inside an <atem:invoke> body (`body` starts right after
// the invoke opening '>'). If `partial_open` is true, `body` runs to EOF
// without `</atem:invoke>`. Returns false only on malformed syntax.
bool ParseInvokeBody(std::string_view body, bool partial_open,
                     gufo::ext::ScannedToolCall* call) {
  std::size_t pos = 0;
  while (pos < body.size()) {
    const std::size_t p_start = body.find(kParamOpen, pos);
    if (p_start == std::string_view::npos)
      break;
    const std::size_t gt = body.find('>', p_start + kParamOpen.size());
    if (gt == std::string_view::npos) {
      // Incomplete <atem:parameter ...> header while streaming.
      return partial_open;
    }
    std::string param_name;
    if (!ParseNameAttr(
            body.substr(p_start + kParamOpen.size(),
                        gt - (p_start + kParamOpen.size())),
            &param_name)) {
      return false;
    }
    const std::size_t val_start = gt + 1;
    const std::size_t p_close = body.find(kParamClose, val_start);
    if (p_close == std::string_view::npos) {
      if (!partial_open)
        return false;
      std::string_view raw = body.substr(val_start);
      const std::size_t hold = PartialSuffixLength(raw, kParamClose);
      raw.remove_suffix(hold);
      call->unfinished = gufo::ext::ScannedToolArgument{
          std::move(param_name), std::string(raw), true};
      return true;
    }
    call->arguments.push_back(gufo::ext::ScannedToolArgument{
        std::move(param_name),
        std::string(body.substr(val_start, p_close - val_start)), true});
    pos = p_close + kParamClose.size();
  }
  return true;
}

// Scans one <atem:invoke ...>...</atem:invoke> starting at `invoke_pos`.
// Sets `*next_pos` after </atem:invoke> when complete.
bool ScanOneInvoke(std::string_view text, std::size_t invoke_pos,
                   bool partial, gufo::ext::ScannedToolCall* call,
                   std::size_t* next_pos) {
  const std::size_t gt = text.find('>', invoke_pos + kInvokeOpen.size());
  if (gt == std::string_view::npos)
    return false;
  if (!ParseNameAttr(
          text.substr(invoke_pos + kInvokeOpen.size(),
                      gt - (invoke_pos + kInvokeOpen.size())),
          &call->name)) {
    return false;
  }
  const std::size_t body_start = gt + 1;
  const std::size_t close_pos = text.find(kInvokeClose, body_start);
  if (close_pos == std::string_view::npos) {
    if (!partial)
      return false;
    if (!ParseInvokeBody(text.substr(body_start), /*partial_open=*/true, call))
      return false;
    call->valid = true;
    call->complete = false;
    *next_pos = text.size();
    return true;
  }
  const std::size_t end_pos = close_pos + kInvokeClose.size();
  call->valid =
      ParseInvokeBody(text.substr(body_start, close_pos - body_start),
                      /*partial_open=*/false, call);
  call->complete = true;
  *next_pos = end_pos;
  return true;
}

}  // namespace

gufo::sampling::JsonConstraint::ToolSyntax AtemToolSyntax() {
  gufo::sampling::JsonConstraint::ToolSyntax syntax;
  syntax.open = std::string(kBlockOpen);
  syntax.name_prefix = "\n<atem:invoke name=\"";
  syntax.name_suffix = "\">\n";
  syntax.close = "\n</atem:invoke>";
  syntax.call_separator = "\n";
  syntax.block_close = "\n</atem:function_calls>";
  syntax.name_delimiters = "\"";
  syntax.reasoning_header = true;
  syntax.tagged = gufo::sampling::JsonConstraint::TaggedArguments{
      .parameter_open = "<atem:parameter name=\"",
      .raw_value_open = "\">",
      .typed_value_open = "\">",
      .value_close = std::string(kParamClose),
      .parameter_separator = "\n",
      .value_close_prefix = {},
      .value_close_suffix = {},
      .xml_item = {},
  };
  return syntax;
}

void ScanAtemToolCalls(
    std::string_view text, std::span<const std::string_view>,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  if (!calls || !spans)
    return;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t block_pos = text.find(kBlockOpen, pos);
    const std::size_t invoke_pos = text.find(kInvokeOpen, pos);
    if (block_pos == std::string_view::npos &&
        invoke_pos == std::string_view::npos) {
      break;
    }

    if (block_pos != std::string_view::npos &&
        (invoke_pos == std::string_view::npos || block_pos < invoke_pos)) {
      const std::size_t inner_start = block_pos + kBlockOpen.size();
      const std::size_t block_close = text.find(kBlockClose, inner_start);
      const std::size_t limit =
          block_close == std::string_view::npos ? text.size() : block_close;
      const std::string_view slice = text.substr(0, limit);

      std::size_t cur = inner_start;
      bool any_complete = false;
      std::vector<std::pair<std::size_t, std::size_t>> inner_spans;
      while (cur < limit) {
        const std::size_t next_inv = slice.find(kInvokeOpen, cur);
        if (next_inv == std::string_view::npos)
          break;
        gufo::ext::ScannedToolCall call;
        std::size_t next_cur = next_inv;
        if (!ScanOneInvoke(slice, next_inv, partial, &call, &next_cur)) {
          cur = next_inv + kInvokeOpen.size();
          continue;
        }
        if (!call.complete) {
          for (const auto& sp : inner_spans)
            spans->push_back(sp);
          if (call.valid)
            calls->push_back(std::move(call));
          return;
        }
        any_complete = true;
        calls->push_back(std::move(call));
        inner_spans.emplace_back(next_inv, next_cur);
        cur = next_cur;
      }
      if (block_close != std::string_view::npos && any_complete) {
        spans->emplace_back(block_pos, block_close + kBlockClose.size());
        pos = block_close + kBlockClose.size();
      } else {
        for (const auto& sp : inner_spans)
          spans->push_back(sp);
        pos = limit;
      }
      continue;
    }

    // Standalone <atem:invoke ...> without an outer <atem:function_calls>.
    gufo::ext::ScannedToolCall call;
    std::size_t next_cur = invoke_pos;
    if (!ScanOneInvoke(text, invoke_pos, partial, &call, &next_cur)) {
      pos = invoke_pos + kInvokeOpen.size();
      continue;
    }
    if (!call.complete) {
      if (call.valid)
        calls->push_back(std::move(call));
      return;
    }
    calls->push_back(std::move(call));
    spans->emplace_back(invoke_pos, next_cur);
    pos = next_cur;
  }
}

void RegisterMuseGlimmerToolDialect() {
  static std::once_flag once;
  std::call_once(once, [] {
    gufo::ext::ToolDialect dialect;
    dialect.id = std::string(kAtemToolDialectId);
    dialect.markers = {kBlockOpen, kInvokeOpen};
    dialect.reasoning_markers = {kReasoningHeader};
    dialect.closers = {kBlockClose};
    dialect.scan_tool_calls = &ScanAtemToolCalls;
    dialect.syntax = AtemToolSyntax();
    gufo::ext::RegisterToolDialect(std::move(dialect));
  });
}

}  // namespace muse_glimmer
