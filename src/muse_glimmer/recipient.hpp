// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <string_view>

namespace muse_glimmer {

// A 1.5 chat prompt ends in "<|start|>assistant". The first generated
// tokens name the recipient. Gufo parses an opener without leading space
// and needs no opener for a direct answer. When tools_mode is enabled,
// mid-turn "<|eom|><|start|>assistant to=<recipient><|message|>" headers
// are also normalized so reasoning closes cleanly before tool calls and
// parallel call headers do not leak into message content.
class RecipientPrefix {
public:
  static constexpr std::string_view kSelf = "to=self<|message|>";
  static constexpr std::string_view kUser = "to=user<|message|>";
  static constexpr std::string_view kClose =
      "<|eom|><|start|>assistant to=user<|message|>";
  static constexpr std::string_view kEom = "<|eom|>";
  static constexpr std::string_view kMessageTag = "<|message|>";
  static constexpr std::string_view kSwitchPrefix = "<|start|>assistant to=";

  explicit RecipientPrefix(bool enabled = false, bool tools_mode = false)
      : enabled_(enabled),
        tools_mode_(enabled && tools_mode),
        pending_(enabled),
        turn_start_(enabled && tools_mode) {}

  bool enabled() const { return enabled_; }
  bool pending() const { return pending_; }
  const std::string& held() const { return held_; }

  std::string Push(std::string_view piece) {
    if (tools_mode_)
      return PushTools(piece);
    if (!pending_)
      return std::string(piece);
    held_.append(piece);
    std::string_view text = held_;
    if (text.starts_with(' '))
      text.remove_prefix(1);
    if (text.starts_with(kUser)) {
      text.remove_prefix(kUser.size());
    } else if (!text.starts_with(kSelf)) {
      if (kUser.starts_with(text) || kSelf.starts_with(text))
        return {};
      text = held_;  // An unrelated prefix keeps all its original bytes.
    }
    pending_ = false;
    std::string output(text);
    held_.clear();
    return output;
  }

  // SelectNext can be called without advancing the selection yet.
  std::string Preview(std::string_view piece) const {
    if (!pending_)
      return std::string(piece);
    return RecipientPrefix(*this).Push(piece);
  }

private:
  std::string PushTools(std::string_view piece) {
    held_.append(piece);
    std::string out;
    while (!held_.empty()) {
      if (turn_start_) {
        std::string_view sv = held_;
        const bool lead_space = sv.starts_with(' ');
        if (lead_space)
          sv.remove_prefix(1);
        if (sv.empty() || std::string_view("to=").starts_with(sv)) {
          if (sv.size() < 3)
            break;
        }
        if (sv.starts_with("to=")) {
          const std::size_t msg_pos = sv.find(kMessageTag);
          if (msg_pos == std::string_view::npos) {
            if (sv.size() < 256 && sv.find('\n') == std::string_view::npos)
              break;
            turn_start_ = false;
            out.append(held_);
            held_.clear();
            break;
          }
          const std::string_view rec = sv.substr(3, msg_pos - 3);
          const std::size_t consume =
              (lead_space ? 1 : 0) + msg_pos + kMessageTag.size();
          held_.erase(0, consume);
          turn_start_ = false;
          if (rec == "self") {
            in_thought_ = true;
            out.append(kSelf);
          } else {
            in_thought_ = false;
          }
          continue;
        }
        turn_start_ = false;
        out.append(held_);
        held_.clear();
        break;
      }

      const std::size_t eom_pos = held_.find(kEom);
      if (eom_pos != std::string_view::npos) {
        if (eom_pos > 0) {
          out.append(held_.data(), eom_pos);
          held_.erase(0, eom_pos);
        }
        const std::string_view after =
            std::string_view(held_).substr(kEom.size());
        if (after.size() < kSwitchPrefix.size()) {
          if (kSwitchPrefix.starts_with(after))
            break;
          out.append(held_);
          held_.clear();
          break;
        }
        if (!after.starts_with(kSwitchPrefix)) {
          out.append(held_);
          held_.clear();
          break;
        }
        const std::size_t msg_pos =
            after.find(kMessageTag, kSwitchPrefix.size());
        if (msg_pos == std::string_view::npos) {
          if (after.size() < 280 &&
              after.find('\n') == std::string_view::npos) {
            break;
          }
          out.append(held_);
          held_.clear();
          break;
        }
        const std::string_view rec = after.substr(
            kSwitchPrefix.size(), msg_pos - kSwitchPrefix.size());
        held_.erase(0, kEom.size() + msg_pos + kMessageTag.size());
        if (rec == "self") {
          if (!in_thought_) {
            in_thought_ = true;
            out.append(kSelf);
          }
        } else if (in_thought_) {
          in_thought_ = false;
          out.append(kClose);
        } else if (!out.empty() && out.back() != '\n') {
          out.push_back('\n');
        }
        continue;
      }

      std::size_t hold = 0;
      const std::size_t max_len = std::min(held_.size(), kEom.size() - 1);
      for (std::size_t len = max_len; len > 0; --len) {
        if (std::string_view(held_).ends_with(kEom.substr(0, len))) {
          hold = len;
          break;
        }
      }
      const std::size_t flush = held_.size() - hold;
      if (flush > 0) {
        out.append(held_.data(), flush);
        held_.erase(0, flush);
      }
      break;
    }
    return out;
  }

  bool enabled_{false};
  bool tools_mode_{false};
  bool pending_{false};
  bool turn_start_{false};
  bool in_thought_{false};
  std::string held_;
};

}  // namespace muse_glimmer
