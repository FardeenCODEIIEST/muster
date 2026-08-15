// A minimal test harness.
//
// Muster has no third-party dependencies, and that includes the test suite:
// pulling in gtest to run assertions would undercut the one-binary,
// nothing-behind-it promise the project is built on. This is sixty lines and
// does what the tests here actually need.
#pragma once

#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace testing {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

std::vector<TestCase>& registry();

struct Registrar {
  Registrar(const char* name, std::function<void()> fn);
};

// Thrown by REQUIRE to abandon a test whose preconditions failed, rather than
// letting it crash on the next line.
struct Fatal {};

void record_failure(const char* file, int line, const std::string& msg);
int failure_count();
void reset_failures();

template <typename T>
std::string show(const T& v) {
  std::ostringstream ss;
  ss << v;
  return ss.str();
}
inline std::string show(bool v) { return v ? "true" : "false"; }
inline std::string show(std::nullptr_t) { return "null"; }

}  // namespace testing

#define TEST(suite, name)                                                     \
  static void suite##_##name();                                               \
  static ::testing::Registrar reg_##suite##_##name(#suite "." #name,          \
                                                   suite##_##name);           \
  static void suite##_##name()

#define CHECK(cond)                                                           \
  do {                                                                        \
    if (!(cond)) ::testing::record_failure(__FILE__, __LINE__, "CHECK(" #cond ")"); \
  } while (0)

#define CHECK_EQ(a, b)                                                        \
  do {                                                                        \
    const auto& _a = (a);                                                     \
    const auto& _b = (b);                                                     \
    if (!(_a == _b)) {                                                        \
      ::testing::record_failure(__FILE__, __LINE__,                           \
                                std::string(#a " == " #b) + "  (got " +       \
                                    ::testing::show(_a) + ", want " +         \
                                    ::testing::show(_b) + ")");               \
    }                                                                         \
  } while (0)

// Like CHECK, but abandons the rest of the test when it fails.
#define REQUIRE(cond)                                                         \
  do {                                                                        \
    if (!(cond)) {                                                            \
      ::testing::record_failure(__FILE__, __LINE__, "REQUIRE(" #cond ")");     \
      throw ::testing::Fatal{};                                               \
    }                                                                         \
  } while (0)
