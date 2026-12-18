#ifndef GUFO_MODELS_MUSE_GLIMMER_TESTS_CHECK_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_TESTS_CHECK_HPP_

#include <cstdio>
#include <cstdlib>

/// Active in every build type, unlike assert.
#define CHECK(condition)                                              \
  do {                                                                \
    if (!(condition)) {                                               \
      std::fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, \
                   #condition);                                       \
      std::exit(1);                                                   \
    }                                                                 \
  } while (false)

#endif  // GUFO_MODELS_MUSE_GLIMMER_TESTS_CHECK_HPP_
