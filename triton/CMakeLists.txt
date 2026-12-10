# SPDX-License-Identifier: Apache-2.0
#
# The Mojolearn backend of Triton Inference Server: libtriton_mojolearn.so, a thin adapter over the core's C library
# (src/capi/mojolearn_core.h, libmojolearn_core). triton/README.md is the narrative.
#
# What it needs, and nothing else:
#   - Triton's backend headers and stubs: the triton-inference-server repositories core, common and backend at ONE
#     release tag (TRITON_REPO_TAG, default r24.12, the tag the source was written against), FETCHED AT BUILD TIME by
#     FetchContent (not vendored). Build in the matching Triton container (nvcr.io/nvidia/tritonserver:24.12-py3) or
#     with a server of the same release. The common repository needs RapidJSON (apt: rapidjson-dev).
#   - the core: MOJOLEARN_CAPI_DIR (the directory of mojolearn_core.h: the repository's src/capi/), MOJOLEARN_LIB_DIR
#     (the directory of libmojolearn_core*.so), MOJOLEARN_RUNTIME_LIB_DIR (the directory of the Mojo runtime libraries
#     libKGENCompilerRTShared and libAsyncRTMojoBindings), MOJOLEARN_LIB_NAME (optional: the core library;
#     default the one MOJOLEARN_LIB_DIR/mojolearn_select chooses, as every adapter: adapters/select/mojolearn_select.c),
#     each from the environment or a -D cache variable of the same name (cpp/CMakeLists.txt reads the same four).
#
#   cmake -S triton -B build -DMOJOLEARN_CAPI_DIR=... -DMOJOLEARN_LIB_DIR=... -DMOJOLEARN_RUNTIME_LIB_DIR=...
#   cmake --build build -j"$(nproc)"
#   cmake --install build --prefix /opt/tritonserver      # backends/mojolearn/libtriton_mojolearn.so
#
# The core library is linked when the backend is built (the column is chosen then: every model the server loads with
# this backend runs on that column; device='cpu' and numeric_mode='identical' are forwarded by the core itself), and
# found at run time through the rpath: $ORIGIN (install the core libraries beside the backend), then
# MOJOLEARN_LIB_DIR and MOJOLEARN_RUNTIME_LIB_DIR.
cmake_minimum_required(VERSION 3.17)
project(tritonmojolearnbackend
        DESCRIPTION "Mojolearn backend of Triton Inference Server: a thin adapter over the Mojolearn core library"
        LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "mojolearn triton: Triton Inference Server backends are Linux shared libraries")
endif()

set(TRITON_REPO_ORGANIZATION "https://github.com/triton-inference-server" CACHE STRING
    "where the core, common and backend repositories are fetched from")
set(TRITON_REPO_TAG "r24.12" CACHE STRING "the Triton release tag of the core, common and backend repositories")
set(TRITON_CORE_REPO_TAG "${TRITON_REPO_TAG}" CACHE STRING "tag of triton-inference-server/core")
set(TRITON_COMMON_REPO_TAG "${TRITON_REPO_TAG}" CACHE STRING "tag of triton-inference-server/common")
set(TRITON_BACKEND_REPO_TAG "${TRITON_REPO_TAG}" CACHE STRING "tag of triton-inference-server/backend")
# The backend utilities' CUDA code is not used: the core does its own device work, and a GPU input reaches it as a
# borrowed device array (nothing is copied on the device here). Off, so no CUDA toolkit is needed to build.
set(TRITON_ENABLE_GPU OFF CACHE BOOL "CUDA in Triton's backend utilities (not used by this backend)" FORCE)

include(FetchContent)
FetchContent_Declare(repo-common
                     GIT_REPOSITORY "${TRITON_REPO_ORGANIZATION}/common.git"
                     GIT_TAG "${TRITON_COMMON_REPO_TAG}"
                     GIT_SHALLOW ON)
FetchContent_Declare(repo-core
                     GIT_REPOSITORY "${TRITON_REPO_ORGANIZATION}/core.git"
                     GIT_TAG "${TRITON_CORE_REPO_TAG}"
                     GIT_SHALLOW ON)
FetchContent_Declare(repo-backend
                     GIT_REPOSITORY "${TRITON_REPO_ORGANIZATION}/backend.git"
                     GIT_TAG "${TRITON_BACKEND_REPO_TAG}"
                     GIT_SHALLOW ON)
FetchContent_MakeAvailable(repo-common repo-core repo-backend)

# ---- the core library (the same four variables and the same choice as cpp/CMakeLists.txt) ----
set(MOJOLEARN_CAPI_DIR "$ENV{MOJOLEARN_CAPI_DIR}" CACHE PATH "the directory of mojolearn_core.h")
set(MOJOLEARN_LIB_DIR "$ENV{MOJOLEARN_LIB_DIR}" CACHE PATH "the directory of libmojolearn_core")
set(MOJOLEARN_RUNTIME_LIB_DIR "$ENV{MOJOLEARN_RUNTIME_LIB_DIR}" CACHE PATH
    "the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings")
function(_mojolearn_fail what)
  message(FATAL_ERROR "mojolearn triton: ${what}\n"
                      "  set MOJOLEARN_CAPI_DIR (the directory of mojolearn_core.h), MOJOLEARN_LIB_DIR (the directory "
                      "of libmojolearn_core) and MOJOLEARN_RUNTIME_LIB_DIR (the directory of the Mojo runtime "
                      "libraries) in the environment or as -D cache variables; see triton/README.md")
endfunction()
if(MOJOLEARN_CAPI_DIR STREQUAL "" OR NOT EXISTS "${MOJOLEARN_CAPI_DIR}/mojolearn_core.h")
  _mojolearn_fail("no mojolearn_core.h in MOJOLEARN_CAPI_DIR '${MOJOLEARN_CAPI_DIR}'")
endif()
if(MOJOLEARN_LIB_DIR STREQUAL "")
  _mojolearn_fail("MOJOLEARN_LIB_DIR is not set")
endif()
if(MOJOLEARN_RUNTIME_LIB_DIR STREQUAL "")
  _mojolearn_fail("MOJOLEARN_RUNTIME_LIB_DIR is not set")
endif()
# WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives (an explicit MOJOLEARN_LIB_NAME wins;
# else the installed identical GPU library whose device is present; else the CPU library; else an error)
if(NOT "$ENV{MOJOLEARN_LIB_NAME}" STREQUAL "")
  set(_mojolearn_lib_name "$ENV{MOJOLEARN_LIB_NAME}")
elseif(EXISTS "${MOJOLEARN_LIB_DIR}/mojolearn_select")
  execute_process(COMMAND "${MOJOLEARN_LIB_DIR}/mojolearn_select" "${MOJOLEARN_LIB_DIR}"
                  OUTPUT_VARIABLE _mojolearn_lib_name ERROR_VARIABLE _mojolearn_select_error
                  RESULT_VARIABLE _mojolearn_select_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _mojolearn_select_rc EQUAL 0)
    message(FATAL_ERROR "mojolearn triton: ${_mojolearn_select_error}")
  endif()
else()
  set(_mojolearn_lib_name "mojolearn_core")
endif()
set(MOJOLEARN_LIB_NAME "${_mojolearn_lib_name}" CACHE STRING
    "the core library: mojolearn_core or mojolearn_core_<target>_<identical|fast>")
if(NOT MOJOLEARN_LIB_NAME MATCHES "^mojolearn_core(_(sm_[0-9]+|gfx[0-9][0-9a-z]*)_(identical|fast))?$")
  _mojolearn_fail("MOJOLEARN_LIB_NAME '${MOJOLEARN_LIB_NAME}' is not a Linux core library name (mojolearn_core, or "
                  "mojolearn_core_<target>_<identical|fast>)")
endif()
if(NOT EXISTS "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.so")
  _mojolearn_fail("no lib${MOJOLEARN_LIB_NAME}.so in ${MOJOLEARN_LIB_DIR}")
endif()
foreach(_rt libKGENCompilerRTShared libAsyncRTMojoBindings)
  if(NOT EXISTS "${MOJOLEARN_RUNTIME_LIB_DIR}/${_rt}.so")
    _mojolearn_fail("no ${_rt}.so in ${MOJOLEARN_RUNTIME_LIB_DIR}")
  endif()
endforeach()
message(STATUS "mojolearn triton: core library ${MOJOLEARN_LIB_NAME}, Triton repositories at ${TRITON_REPO_TAG}")

add_library(triton-mojolearn-backend SHARED src/mojolearn_backend.cc)
target_compile_features(triton-mojolearn-backend PRIVATE cxx_std_17)
target_compile_options(triton-mojolearn-backend PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_include_directories(triton-mojolearn-backend PRIVATE "${MOJOLEARN_CAPI_DIR}")
target_link_libraries(triton-mojolearn-backend
                      PRIVATE triton-core-serverapi triton-core-backendapi triton-core-serverstub triton-backend-utils
                              "${MOJOLEARN_LIB_DIR}/lib${MOJOLEARN_LIB_NAME}.so")
set_target_properties(triton-mojolearn-backend PROPERTIES
                      POSITION_INDEPENDENT_CODE ON
                      OUTPUT_NAME triton_mojolearn
                      SKIP_BUILD_RPATH TRUE
                      BUILD_WITH_INSTALL_RPATH TRUE
                      INSTALL_RPATH "\$ORIGIN;${MOJOLEARN_LIB_DIR};${MOJOLEARN_RUNTIME_LIB_DIR}"
                      LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/libtriton_mojolearn.ldscript"
                      LINK_FLAGS "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/libtriton_mojolearn.ldscript")
# The Mojo runtime libraries are a dependency of libmojolearn_core, not of the backend: a DT_RUNPATH (the GNU linkers'
# default) is not searched for a library's own dependencies, a DT_RPATH is (as cpp/CMakeLists.txt).
target_link_options(triton-mojolearn-backend PRIVATE "LINKER:--disable-new-dtags")

install(TARGETS triton-mojolearn-backend LIBRARY DESTINATION backends/mojolearn)
