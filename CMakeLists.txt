cmake_minimum_required(VERSION 3.20)
project(qsim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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

# Python module `qsim`, written next to the Python code so tests can import it.
pybind11_add_module(qsim bindings/bindings.cpp)
target_link_libraries(qsim PRIVATE qsim_core)
set_target_properties(qsim PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python)
