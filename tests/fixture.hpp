#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_FIXTURE_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_FIXTURE_HPP_

#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <string>

#include "check.hpp"

namespace gufo::models::muse_glimmer::test {

inline json::Value LoadFixture(const std::string& name) {
  std::ifstream file(std::string(MUSE_GLIMMER_FIXTURES) + "/" + name,
                     std::ios::binary);
  CHECK(file);
  return json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
}

}  // namespace gufo::models::muse_glimmer::test

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_FIXTURE_HPP_
