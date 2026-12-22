// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace muse_glimmer {

inline constexpr std::string_view kAtemToolDialectId = "muse_glimmer_atem";

// Grammar syntax matching Muse-Glimmer 1.5's <atem:function_calls> format.
[[nodiscard]] gufo::sampling::JsonConstraint::ToolSyntax AtemToolSyntax();

// Streaming/buffered scanner for <atem:function_calls>/<atem:invoke> calls.
void ScanAtemToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

// Registers kAtemToolDialectId once for the process.
void RegisterMuseGlimmerToolDialect();

}  // namespace muse_glimmer
