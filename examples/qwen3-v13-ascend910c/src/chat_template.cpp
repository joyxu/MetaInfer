#include "metainfer/status.hpp"
#include "metainfer/tokenizer.hpp"

namespace metainfer {

// Minimal single-turn Qwen3 chat template (byte-exact per test_spec G5):
//
//   [system]  "<|fim_prefix|>system\n{content}<|fim_middle|>\n"
//   user      "<|fim_prefix|>user\n{content}<|fim_middle|>\n"
//   assistant "<|fim_prefix|>assistant\n"  (+ "<think>\n\n</think>\n\n"
//             when enable_thinking == false and add_generation_prompt)
//
// No default system prompt is injected when none is supplied.  Message lists
// beyond [system?, user] are rejected with a clear error rather than being
// silently flattened.
bool Qwen3Tokenizer::format_chat_prompt(const std::vector<ChatMessage>& messages,
                                        bool add_generation_prompt, bool enable_thinking,
                                        std::string* out, std::string* err) const {
  if (messages.empty()) {
    return set_error(err, "chat template requires at least one message");
  }
  if (messages.size() > 2) {
    return set_error(err,
                     "this tokenizer implements the minimal single-turn Qwen3 template "
                     "(optional system + one user message); got " +
                         std::to_string(messages.size()) + " messages");
  }

  std::string system_text;
  bool have_system = false;
  const ChatMessage* user = nullptr;
  for (const ChatMessage& m : messages) {
    if (m.role == "system") {
      if (have_system || user != nullptr) {
        return set_error(err, "unsupported message order: system must come first, once");
      }
      system_text = m.content;
      have_system = true;
    } else if (m.role == "user") {
      if (user != nullptr) {
        return set_error(err, "unsupported multi-turn conversation: more than one user message");
      }
      user = &m;
    } else {
      return set_error(err, "unsupported role '" + m.role +
                                "' for the minimal single-turn template (system/user only)");
    }
  }
  if (user == nullptr) {
    return set_error(err, "chat template requires exactly one user message");
  }

  std::string prompt;
  if (have_system) {
    prompt += "<|fim_prefix|>system\n";
    prompt += system_text;
    prompt += "<|fim_middle|>\n";
  }
  prompt += "<|fim_prefix|>user\n";
  prompt += user->content;
  prompt += "<|fim_middle|>\n";
  if (add_generation_prompt) {
    prompt += "<|fim_prefix|>assistant\n";
    if (!enable_thinking) {
      prompt += "<think>\n\n</think>\n\n";
    }
  }
  if (out != nullptr) *out = std::move(prompt);
  return true;
}

}  // namespace metainfer
