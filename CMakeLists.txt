cmake_minimum_required(VERSION 3.20)
project(muster CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

# Muster has no third-party dependencies on purpose: the entire argument for
# using this instead of Slurm is that it is one binary with nothing behind it.
# NVML is loaded with dlopen at runtime rather than linked, so the same binary
# runs on machines with no NVIDIA driver installed.
find_package(Threads REQUIRED)

# The dashboard is a single HTML file baked into the binary as a string literal.
set(DASHBOARD_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/web/dashboard.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${DASHBOARD_SOURCE})
file(READ ${DASHBOARD_SOURCE} MUSTER_DASHBOARD_HTML)
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/dashboard_html.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/muster/dashboard_html.hpp
  @ONLY)

add_library(muster_core STATIC
  src/core/json.cpp
  src/core/types.cpp
  src/core/place.cpp
  src/core/util.cpp
  src/store/store.cpp
  src/sched/sched.cpp
  src/gpu/mock.cpp
  src/gpu/nvml.cpp
  src/gpu/inventory.cpp
  src/runner/proc.cpp
  src/runner/cgroup.cpp
  src/runner/pty.cpp
  src/daemon/loop.cpp
  src/daemon/daemon.cpp
  src/daemon/http.cpp
  src/daemon/rpc.cpp
  src/daemon/reclaim.cpp
)
target_include_directories(muster_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(muster_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

add_executable(gq src/cli/main.cpp src/cli/commands.cpp src/cli/format.cpp)
target_link_libraries(gq PRIVATE muster_core)

enable_testing()
add_executable(muster_tests
  tests/main.cpp
  tests/test_util.cpp
  tests/test_json.cpp
  tests/test_place.cpp
  tests/test_store.cpp
  tests/test_sched.cpp
  tests/test_reclaim.cpp
  tests/test_runner.cpp
  tests/test_daemon.cpp
)
target_link_libraries(muster_tests PRIVATE muster_core)
target_include_directories(muster_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
add_test(NAME unit COMMAND muster_tests)

# `make check` builds and runs the suite with output on failure.
add_custom_target(check
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
  DEPENDS muster_tests gq)
