# SPDX-License-Identifier: Apache-2.0
#
# The C++ adapter of Mojolearn: a header-only INTERFACE target over the core's C library.
#
#   find_package-free use:  add_subdirectory(cpp)  then  target_link_libraries(app PRIVATE mojolearn::cpp)
#
# The core's C API is found as r/mojolearn/configure finds it, through four variables (the environment, or -D cache
# variables of the same names):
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
        VERSION 0.9.1
        HOMEPAGE_URL "https://mojolearn.org"
        DESCRIPTION "Mojolearn for C++ (beta): a header-only C++17 adapter over the Mojolearn core library"
        LANGUAGES CXX)

set(MOJOLEARN_CAPI_DIR "$ENV{MOJOLEARN_CAPI_DIR}" CACHE PATH "the directory of mojolearn_core.h")
set(MOJOLEARN_LIB_DIR "$ENV{MOJOLEARN_LIB_DIR}" CACHE PATH "the directory of libmojolearn_core")
set(MOJOLEARN_RUNTIME_LIB_DIR "$ENV{MOJOLEARN_RUNTIME_LIB_DIR}" CACHE PATH
    "the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings")
# WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
# MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library;
# else an error), run here as the program tools/ops/capi_build.sh builds beside the libraries
if(NOT "$ENV{MOJOLEARN_LIB_NAME}" STREQUAL "")
  set(_mojolearn_lib_name "$ENV{MOJOLEARN_LIB_NAME}")
elseif(NOT "${MOJOLEARN_LIB_DIR}" STREQUAL "" AND EXISTS "${MOJOLEARN_LIB_DIR}/mojolearn_select")
  execute_process(COMMAND "${MOJOLEARN_LIB_DIR}/mojolearn_select" "${MOJOLEARN_LIB_DIR}"
                  OUTPUT_VARIABLE _mojolearn_lib_name ERROR_VARIABLE _mojolearn_select_error
                  RESULT_VARIABLE _mojolearn_select_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _mojolearn_select_rc EQUAL 0)
    message(FATAL_ERROR "mojolearn C++: ${_mojolearn_select_error}")
  endif()
else()
  set(_mojolearn_lib_name "mojolearn_core")
endif()
set(MOJOLEARN_LIB_NAME "${_mojolearn_lib_name}" CACHE STRING
    "the core library: mojolearn_core or mojolearn_core_<target>_<identical|fast>")

function(_mojolearn_fail what)
  message(FATAL_ERROR "mojolearn C++: ${what}\n"
                      "  set MOJOLEARN_CAPI_DIR (the directory of mojolearn_core.h), MOJOLEARN_LIB_DIR (the directory "
                      "of libmojolearn_core) and MOJOLEARN_RUNTIME_LIB_DIR (the directory of libKGENCompilerRTShared "
                      "and libAsyncRTMojoBindings, <repo>/.pixi/envs/default/lib) in the environment or as -D cache "
                      "variables; see cpp/README.md")
endfunction()

if(NOT MOJOLEARN_LIB_NAME MATCHES "^mojolearn_core(_(metal|sm_[0-9]+|gfx[0-9][0-9a-z]*)_(identical|fast))?$")
  _mojolearn_fail("MOJOLEARN_LIB_NAME '${MOJOLEARN_LIB_NAME}' is not a core library name (mojolearn_core, or "
                  "mojolearn_core_<target>_<identical|fast>)")
endif()
if(MOJOLEARN_CAPI_DIR STREQUAL "")
  _mojolearn_fail("MOJOLEARN_CAPI_DIR is not set")
endif()
if(MOJOLEARN_LIB_DIR STREQUAL "")
  _mojolearn_fail("MOJOLEARN_LIB_DIR is not set")
endif()
if(MOJOLEARN_RUNTIME_LIB_DIR STREQUAL "")
  _mojolearn_fail("MOJOLEARN_RUNTIME_LIB_DIR is not set")
endif()
if(NOT EXISTS "${MOJOLEARN_CAPI_DIR}/mojolearn_core.h")
  _mojolearn_fail("no mojolearn_core.h in ${MOJOLEARN_CAPI_DIR}")
endif()
if(EXISTS "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.dylib")
  set(MOJOLEARN_CORE_LIBRARY "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.dylib")
elseif(EXISTS "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.so")
  set(MOJOLEARN_CORE_LIBRARY "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.so")
else()
  _mojolearn_fail("no lib${MOJOLEARN_LIB_NAME}.so or .dylib in ${MOJOLEARN_LIB_DIR}")
endif()
foreach(_rt libKGENCompilerRTShared libAsyncRTMojoBindings)
  if(NOT EXISTS "${MOJOLEARN_RUNTIME_LIB_DIR}/${_rt}.dylib" AND NOT EXISTS "${MOJOLEARN_RUNTIME_LIB_DIR}/${_rt}.so")
    _mojolearn_fail("no ${_rt}.dylib or .so in ${MOJOLEARN_RUNTIME_LIB_DIR}")
  endif()
endforeach()
foreach(_generated estimators.hpp functions.hpp constants.hpp)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/mojolearn/${_generated}")
    message(FATAL_ERROR "mojolearn C++: include/mojolearn/${_generated} is not generated yet: run "
                        "python3 tools/ops/gen_adapters.py --lang cpp from the repository")
  endif()
endforeach()

# The runtime's family and function locks are std::mutex (capi/mojolearn_core.h "THREADS"): the platform's threads
# library, which older glibc needs linked explicitly.
find_package(Threads REQUIRED)

add_library(mojolearn_cpp INTERFACE)
add_library(mojolearn::cpp ALIAS mojolearn_cpp)
target_include_directories(mojolearn_cpp INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${MOJOLEARN_CAPI_DIR}")
target_compile_features(mojolearn_cpp INTERFACE cxx_std_17)
target_link_libraries(mojolearn_cpp INTERFACE "${MOJOLEARN_CORE_LIBRARY}" Threads::Threads)
target_link_options(mojolearn_cpp INTERFACE "LINKER:-rpath,${MOJOLEARN_LIB_DIR}"
                    "LINKER:-rpath,${MOJOLEARN_RUNTIME_LIB_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The Mojo runtime libraries are a dependency of libmojolearn_core, not of the program: a DT_RUNPATH (the GNU
  # linkers' default) is not searched for a library's own dependencies, a DT_RPATH is. macOS resolves the core
  # library's @rpath entries against the program's rpaths already.
  target_link_options(mojolearn_cpp INTERFACE "LINKER:--disable-new-dtags")
endif()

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

  # lane thin2-g1 (Layer 3): the conformance runner reads the ONE shared case file (src/capi/tests/conformance.cases,
  # beside mojolearn_core.h: $MOJOLEARN_CASES names another copy) through src/capi/tests/conformance_reader.h; the
  # template writes only the runner's registry (tests/registry_generated.hpp: what the generated classes are)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/registry_generated.hpp")
    message(FATAL_ERROR "mojolearn C++: tests/registry_generated.hpp is not generated yet: run "
                        "python3 tools/ops/gen_adapters.py --lang cpp from the repository")
  endif()
  foreach(_test runtime conformance)
    add_executable(mojolearn_cpp_${_test} tests/${_test}.cpp)
    set_target_properties(mojolearn_cpp_${_test} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                                                            CXX_EXTENSIONS OFF)
    target_compile_options(mojolearn_cpp_${_test} PRIVATE ${_mojolearn_warnings})
    target_include_directories(mojolearn_cpp_${_test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(mojolearn_cpp_${_test} PRIVATE mojolearn_cpp)
    target_compile_definitions(mojolearn_cpp_${_test} PRIVATE
                               MOJOLEARN_CASES_FILE="${MOJOLEARN_CAPI_DIR}/tests/conformance.cases")
  endforeach()

  # PARALLEL PLAN (AGENTS.md, 2026-11-07): the conformance cases run as one process per shard, as many shards as the
  # host has cores (`ctest -j <cores>`); processes, not threads, because a family without MOJOLEARN_GIL_FREE runs one
  # operation at a time per process (capi/mojolearn_core.h "THREADS").
  cmake_host_system_information(RESULT _mojolearn_cores QUERY NUMBER_OF_LOGICAL_CORES)
  set(MOJOLEARN_CPP_TEST_SHARDS "${_mojolearn_cores}" CACHE STRING "conformance shards (default: the host's cores)")
  add_test(NAME mojolearn_cpp_runtime COMMAND mojolearn_cpp_runtime)
  math(EXPR _mojolearn_last "${MOJOLEARN_CPP_TEST_SHARDS} - 1")
  # parity-api audit (2026-12-09): the shards run at the repository root (cpp/ is one level below it): a function case
  # text naming a repository file or output directory ("src/..." or "build/...": lm_corpus.prepare's corpus, rank file
  # and cache in capi/tests/function_conformance.json) is relative to the root; ctest's default, the build directory,
  # could not open them.
  foreach(_shard RANGE ${_mojolearn_last})
    add_test(NAME mojolearn_cpp_conformance_${_shard}
             COMMAND mojolearn_cpp_conformance ${_shard} ${MOJOLEARN_CPP_TEST_SHARDS}
             WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
  endforeach()
endif()
