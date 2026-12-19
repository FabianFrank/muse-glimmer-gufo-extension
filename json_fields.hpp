#ifndef GUFO_MODELS_MUSE_GLIMMER_JSON_FIELDS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_JSON_FIELDS_HPP_

// Checked access to the fields of a config.json. Everything throws
// std::runtime_error.
#include <cmath>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <limits>
#include <stdexcept>
#include <string>

namespace gufo::models::muse_glimmer {

inline const json::Value& Member(const json::Value& object, const char* key) {
  const json::Value* value = object.find(key);
  if (value == nullptr)
    throw std::runtime_error(std::string("missing ") + key);
  return *value;
}

inline std::uint32_t Positive(const json::Value& object, const char* key) {
  const std::size_t value = Member(object, key).as_size(0);
  if (value == 0 || value > std::numeric_limits<std::int32_t>::max())
    throw std::runtime_error(std::string(key) + " is not a positive integer");
  return static_cast<std::uint32_t>(value);
}

inline float PositiveReal(const json::Value& object, const char* key) {
  const double value = Member(object, key).as_double(0.0);
  if (!std::isfinite(value) || value <= 0.0)
    throw std::runtime_error(std::string(key) + " is not a positive number");
  return static_cast<float>(value);
}

inline void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace gufo::models::muse_glimmer

#endif  // GUFO_MODELS_MUSE_GLIMMER_JSON_FIELDS_HPP_
