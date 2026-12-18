# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# THE C++ ADAPTER AS AN INSTALLED CMAKE PACKAGE: find_package(mojolearn) gives the imported target mojolearn::cpp (the
# header-only adapter, its include directories, the core library, its rpaths and the threads library). Installed at
# <prefix>/lib/cmake/mojolearn/ by the release's native archive (tools/ops/native_archive.py: this file, the target
# body mojolearn_target.cmake and the version file written from mojolearnConfigVersion.cmake.in) and so by the
# Homebrew formula, beside <prefix>/include (mojolearn_core.h and mojolearn/*.hpp) and <prefix>/lib (the libraries and
# the selector program, mojolearn_select):
#
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=<the unpacked archive, or $(brew --prefix mojolearn)>
#
#   find_package(mojolearn REQUIRED)
#   target_link_libraries(my_program PRIVATE mojolearn::cpp)
#
# The directories are this package's own prefix's unless the variables every adapter reads name others (the
# environment, or -D cache variables): MOJOLEARN_CAPI_DIR, MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR (default: the
# library directory, where the archive keeps the Mojo runtime libraries). The library is the one <lib>/mojolearn_select
# chooses when the project is configured: MOJOLEARN_LIB_NAME when set, else the identical library of the GPU present on
# the configuring machine when its vendor archive (mojolearn-nvidia-..., mojolearn-amd-...) is unpacked into the same
# directory, else the CPU library (mojolearn_target.cmake).
if(TARGET mojolearn::cpp)
  return()
endif()
get_filename_component(_mojolearn_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
foreach(_mojolearn_var MOJOLEARN_CAPI_DIR MOJOLEARN_LIB_DIR MOJOLEARN_RUNTIME_LIB_DIR)
  if(NOT DEFINED ${_mojolearn_var} OR "${${_mojolearn_var}}" STREQUAL "")
    set(${_mojolearn_var} "$ENV{${_mojolearn_var}}")
  endif()
endforeach()
if(MOJOLEARN_CAPI_DIR STREQUAL "")
  set(MOJOLEARN_CAPI_DIR "${_mojolearn_prefix}/include")
endif()
if(MOJOLEARN_LIB_DIR STREQUAL "")
  set(MOJOLEARN_LIB_DIR "${_mojolearn_prefix}/lib")
endif()
if(MOJOLEARN_RUNTIME_LIB_DIR STREQUAL "")
  set(MOJOLEARN_RUNTIME_LIB_DIR "${MOJOLEARN_LIB_DIR}")
endif()
set(_mojolearn_cpp_include "${_mojolearn_prefix}/include")
set(_mojolearn_imported ON)
set(_mojolearn_how "the package at ${_mojolearn_prefix} is incomplete, or MOJOLEARN_CAPI_DIR, MOJOLEARN_LIB_DIR or \
MOJOLEARN_RUNTIME_LIB_DIR names another directory; unpack the release's native archive again (cpp/README.md)")
include("${CMAKE_CURRENT_LIST_DIR}/mojolearn_target.cmake")
