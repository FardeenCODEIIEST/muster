#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "harness.hpp"
#include "muster/util.hpp"

namespace testing {
namespace {
int g_failures = 0;
}

std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}

Registrar::Registrar(const char* name, std::function<void()> fn) {
  registry().push_back(TestCase{name, std::move(fn)});
}

void record_failure(const char* file, int line, const std::string& msg) {
  ++g_failures;
  std::fprintf(stderr, "    %s:%d: %s\n", file, line, msg.c_str());
}

int failure_count() { return g_failures; }
void reset_failures() { g_failures = 0; }

}  // namespace testing

int main(int argc, char** argv) {
  // Tests must never touch a real state directory or a real daemon socket.
  static char state_env[] = "MUSTER_STATE_DIR=/tmp/muster-test-default";
  putenv(state_env);
  // The daemon is chatty by design; a passing suite should be silent.
  // `muster_tests --verbose` puts the logging back when a test is misbehaving.
  const bool verbose = argc > 1 && std::strcmp(argv[argc - 1], "--verbose") == 0;
  muster::set_log_level(verbose ? muster::LogLevel::Debug : muster::LogLevel::Error);
  if (verbose) --argc;

  const char* filter = argc > 1 ? argv[1] : nullptr;

  auto& tests = testing::registry();
  std::sort(tests.begin(), tests.end(),
            [](const testing::TestCase& a, const testing::TestCase& b) { return a.name < b.name; });

  int passed = 0, failed = 0, skipped = 0;
  for (const auto& t : tests) {
    if (filter && t.name.find(filter) == std::string::npos) {
      ++skipped;
      continue;
    }
    testing::reset_failures();
    std::fprintf(stderr, "  %-46s", t.name.c_str());
    try {
      t.fn();
    } catch (const testing::Fatal&) {
      // Already recorded.
    } catch (const std::exception& e) {
      testing::record_failure("<exception>", 0, e.what());
    } catch (...) {
      testing::record_failure("<exception>", 0, "unknown exception");
    }
    if (testing::failure_count() == 0) {
      std::fprintf(stderr, "ok\n");
      ++passed;
    } else {
      std::fprintf(stderr, "FAIL\n");
      ++failed;
    }
  }

  std::fprintf(stderr, "\n%d passed, %d failed", passed, failed);
  if (skipped) std::fprintf(stderr, ", %d filtered out", skipped);
  std::fprintf(stderr, "\n");
  return failed == 0 ? 0 : 1;
}
