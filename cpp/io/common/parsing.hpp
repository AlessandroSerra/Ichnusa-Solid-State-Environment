#pragma once

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fast_float/fast_float.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace isse::io::parsing {

inline std::string_view trim_left(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  return sv;
}

inline std::string_view trim_right(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return sv;
}

inline std::string_view trim(std::string_view sv) noexcept {
  return trim_right(trim_left(sv));
}

inline bool is_blank(std::string_view sv) noexcept {
  return trim_left(sv).empty();
}

inline std::string_view next_token(std::string_view &remaining) {
  remaining = trim_left(remaining);

  if (remaining.empty()) {
    return {};
  }

  std::size_t len = 0;

  while (len < remaining.size() &&
         !std::isspace(static_cast<unsigned char>(remaining[len]))) {
    ++len;
  }

  const auto token = remaining.substr(0, len);
  remaining.remove_prefix(len);

  return token;
}

inline std::vector<std::string> split(std::string_view str, char delimiter) {
  if (str.empty() || str.back() == delimiter) {
    throw std::invalid_argument("Empty or incomplete delimited field");
  }

  std::vector<std::string> values;
  std::size_t pos = 0;

  while (true) {
    const std::size_t next = str.find(delimiter, pos);
    if (next == std::string_view::npos) {
      values.emplace_back(str.substr(pos));
      break;
    }
    values.emplace_back(str.substr(pos, next - pos));
    pos = next + 1;
  }

  return values;
}

inline double string_to_double(std::string_view str) {
  if (str.empty()) {
    throw std::invalid_argument("Empty floating-point field");
  }

  double converted;

  const auto result =
      fast_float::from_chars(str.data(), str.data() + str.size(), converted);

  if (result.ec == std::errc::result_out_of_range) {
    throw std::overflow_error(
        "Floating-point field outside representable range");
  }

  if (result.ec != std::errc{} || result.ptr != str.data() + str.size()) {
    throw std::invalid_argument("Invalid floating-point field");
  }
  if (!std::isfinite(converted)) {
    throw std::invalid_argument("Non-finite floating-point field");
  }

  return converted;
}

inline bool string_to_bool(std::string_view str) {
  if (str.empty()) {
    throw std::invalid_argument("Empty boolean field");
  }
  if (str == "T" || str == "true" || str == "True" || str == "TRUE") {
    return true;
  } else if (str == "F" || str == "false" || str == "False" || str == "FALSE") {
    return false;
  } else {
    throw std::invalid_argument("Invalid character in boolean field");
  }
}

inline std::int64_t parse_non_negative_int(std::string_view str) {
  if (str.empty()) {
    throw std::invalid_argument("Empty integer field");
  }

  std::int64_t converted;

  const auto result =
      std::from_chars(str.data(), str.data() + str.size(), converted);

  if (result.ec == std::errc::result_out_of_range) {
    throw std::overflow_error("Integer field outside representable range");
  }

  if (result.ec != std::errc{}) {
    throw std::invalid_argument("Invalid integer field");
  }

  const auto parsed = static_cast<std::size_t>(result.ptr - str.data());

  for (std::size_t i = parsed; i < str.size(); ++i) {
    if (!std::isspace(static_cast<unsigned char>(str[i]))) {
      throw std::invalid_argument("Unexpected character(s) in integer field");
    }
  }

  if (converted < 0) {
    throw std::invalid_argument("Expected a non negative integer");
  }

  return converted;
}

inline std::int64_t parse_positive_int(std::string_view str) {
  const std::int64_t value = parse_non_negative_int(str);

  if (value == 0) {
    throw std::invalid_argument("Expected a positive integer");
  }

  return value;
}

} // namespace isse::io::parsing
