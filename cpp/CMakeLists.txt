# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# The C++ adapter of Mojolearn: a header-only INTERFACE target over the core's C library.
#
#   from a checkout:        add_subdirectory(cpp)  then  target_link_libraries(app PRIVATE mojolearn::cpp)
#   installed (the release's native archive or the Homebrew formula: cmake/mojolearnConfig.cmake at
#   <prefix>/lib/cmake/mojolearn/): find_package(mojolearn REQUIRED), the same target (cpp/README.md)
#
# From a checkout the core's C API is found as the other adapters find it, through four variables (the environment, or
# -D cache variables of the same names):
#   MOJOLEARN_CAPI_DIR         the directory holding mojolearn_core.h (the repository's src/capi/)
#   MOJOLEARN_LIB_DIR          the directory holding libmojolearn_core.so (Linux) or .dylib (macOS)
#   MOJOLEARN_RUNTIME_LIB_DIR  the directory holding the Mojo runtime libraries libmojolearn_core links by @rpath
#                              (libKGENCompilerRTShared, libAsyncRTMojoBindings): <repo>/.pixi/envs/default/lib
#   MOJOLEARN_LIB_NAME         (optional) the core library: mojolearn_core or mojolearn_core_<target>_<identical|fast>
#                              (default: the one MOJOLEARN_LIB_DIR/mojolearn_select chooses: the present GPU's
#                              identical library, else the CPU column): every model of a program
#                              linked against it runs on that column (mojolearn::column() answers which)
# Both library directories are written into the program as run-time search paths (rpath).
cmake_minimum_required(VERSION 3.20)
project(mojolearn_cpp
        VERSION 0.9.1.9000
        HOMEPAGE_URL "https://mojolearn.org"
        DESCRIPTION "Mojolearn for C++: a header-only C++17 adapter over the Mojolearn core library"
        LANGUAGES CXX)

set(MOJOLEARN_CAPI_DIR "$ENV{MOJOLEARN_CAPI_DIR}" CACHE PATH "the directory of mojolearn_core.h")
set(MOJOLEARN_LIB_DIR "$ENV{MOJOLEARN_LIB_DIR}" CACHE PATH "the directory of libmojolearn_core")
set(MOJOLEARN_RUNTIME_LIB_DIR "$ENV{MOJOLEARN_RUNTIME_LIB_DIR}" CACHE PATH
    "the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings")

# The target, its library choice and its checks: one body with the installed CMake package (cmake/mojolearnConfig.cmake,
# which the release's native archive and the Homebrew formula install at <prefix>/lib/cmake/mojolearn/)
set(_mojolearn_cpp_include "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(_mojolearn_imported OFF)
set(_mojolearn_how "set MOJOLEARN_CAPI_DIR (the directory of mojolearn_core.h), MOJOLEARN_LIB_DIR (the directory of \
libmojolearn_core) and MOJOLEARN_RUNTIME_LIB_DIR (the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, \
<repo>/.pixi/envs/default/lib) in the environment or as -D cache variables; see cpp/README.md")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/mojolearn_target.cmake")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_mojolearn_tests_default ON)
else()
  set(_mojolearn_tests_default OFF)
endif()
option(MOJOLEARN_CPP_TESTS "build and register the C++ adapter's tests" ${_mojolearn_tests_default})

if(MOJOLEARN_CPP_TESTS)
  enable_testing()
  # The tests' own flags (never the INTERFACE target's, never global): g++ and clang++ (Apple clang included)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(_mojolearn_warnings -Wall -Wextra -Wpedantic -Werror)
  else()
    set(_mojolearn_warnings "")
    message(STATUS "mojolearn C++: the warning gate (-Wall -Wextra -Wpedantic -Werror) is written for g++ and clang++; "
                   "${CMAKE_CXX_COMPILER_ID} builds the tests without it")
  endif()

  # The header check: every header (the runtime and the three generated ones) compiles warning-free as C++17, C++20
  # and C++23 (an object library: compiled, never linked or run).
  foreach(_std 17 20 23)
    add_library(mojolearn_cpp_headers_cxx${_std} OBJECT tests/header_only.cpp)
    set_target_properties(mojolearn_cpp_headers_cxx${_std} PROPERTIES CXX_STANDARD ${_std} CXX_STANDARD_REQUIRED ON
                                                                      CXX_EXTENSIONS OFF)
    target_compile_options(mojolearn_cpp_headers_cxx${_std} PRIVATE ${_mojolearn_warnings})
    target_link_libraries(mojolearn_cpp_headers_cxx${_std} PRIVATE mojolearn_cpp)
  endforeach()

  # (2026-12-14: the conformance runner, tests/conformance.cpp with its registry tests/registry_generated.hpp and
  # interpreter tests/member_cases_run.hpp, is deleted: the C++ adapter's test is its forms test over the stub library,
  # tests/stub_forms.cpp and the generated tests/stub_forms_typed.cpp, built by tools/ops/adapter_forms.sh; the hand
  # tests over the real library, tests/runtime.cpp, went the same day: their adapter part is stub_forms.cpp's
  # the_adapters_own_forms)
endif()
