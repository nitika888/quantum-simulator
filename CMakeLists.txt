cmake_minimum_required(VERSION 3.20)
project(qsim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Write build/compile_commands.json (the exact flags and include paths of every
# file) so editors find headers such as the downloaded gtest/gtest.h.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Prefer the pip-installed pybind11 (the Makefile passes -Dpybind11_DIR);
# fall back to downloading it.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
  )
  FetchContent_MakeAvailable(pybind11)
endif()

# Core simulator: plain C++, no Python dependency (reusable for WASM/CUDA later).
add_library(qsim_core STATIC src/state.cpp src/circuit.cpp)
target_include_directories(qsim_core PUBLIC src)
target_compile_options(qsim_core PRIVATE -Wall -Wextra -Wpedantic)

# Optional OpenMP: gate loops run on several threads. With it OFF (or not
# found) everything builds and runs single-threaded, exactly as before.
option(QSIM_OPENMP "Use OpenMP threads in the gate loops" ON)
if(QSIM_OPENMP)
  # Apple's clang understands OpenMP but ships no runtime; Homebrew's libomp
  # provides it. OpenMP_ROOT tells CMake where to look.
  if(APPLE AND NOT DEFINED OpenMP_ROOT AND EXISTS /opt/homebrew/opt/libomp)
    set(OpenMP_ROOT /opt/homebrew/opt/libomp)
  endif()
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    # PUBLIC so the Python module (qsim._build_info) is compiled with it too.
    target_link_libraries(qsim_core PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "qsim: OpenMP ON (${OpenMP_CXX_VERSION})")
  else()
    message(WARNING "qsim: OpenMP requested but not found; building single-threaded")
  endif()
else()
  message(STATUS "qsim: OpenMP OFF")
endif()

# Python module `qsim`, written next to the Python code so tests can import it.
pybind11_add_module(qsim bindings/bindings.cpp)
target_link_libraries(qsim PRIVATE qsim_core)
set_target_properties(qsim PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python)

# C++-only tests: check the core without Python, since Phase 2 builds the
# same core for WASM where there is no pybind11 or NumPy. GoogleTest is
# downloaded at configure time (pinned release), so the first configure
# needs internet. Run with: ctest --test-dir build --output-on-failure
option(QSIM_BUILD_TESTS "Build the C++-only GoogleTest suite" ON)
if(QSIM_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  add_executable(qsim_cpp_tests tests/cpp/test_state.cpp tests/cpp/test_circuit.cpp)
  target_link_libraries(qsim_cpp_tests PRIVATE qsim_core GTest::gtest_main)
  target_compile_options(qsim_cpp_tests PRIVATE -Wall -Wextra -Wpedantic)
  include(GoogleTest)
  gtest_discover_tests(qsim_cpp_tests)
endif()
