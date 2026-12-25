# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# THE C++ ADAPTER'S TARGET, one body for its two forms: cpp/CMakeLists.txt (add_subdirectory of a checkout, the target
# mojolearn_cpp with its alias mojolearn::cpp) and the CMake package (mojolearnConfig.cmake beside this file, installed
# at <prefix>/lib/cmake/mojolearn/ by the release's native archive and the Homebrew formula: the imported target
# mojolearn::cpp). The adapter is header-only: the target carries the include directories, the core library, its rpaths
# and the threads library; nothing is compiled for it.
#
# The includer sets, before include():
#   MOJOLEARN_CAPI_DIR, MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR   the directories (cpp/CMakeLists.txt: from the
#                                        environment or -D; the package: those when set, else its own prefix's)
#   _mojolearn_cpp_include               the directory holding mojolearn/mojolearn.hpp and the generated headers
#   _mojolearn_imported                  ON: the imported target mojolearn::cpp (the package); OFF: mojolearn_cpp and
#                                        its alias (the checkout)
#   _mojolearn_how                       what the failure messages tell the user to do
#
# WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
# MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library;
# else an error), run here as the program beside the libraries (<lib>/mojolearn_select: tools/ops/capi_build.sh builds
# it into a build tree, the release ships it in the native archive and the Homebrew keg). The choice is made when the
# project is CONFIGURED, on the machine that configures it: a program configured on a machine with no GPU links the
# CPU library, and it runs on that column wherever it is copied. An explicit name goes to the selector too, which
# refuses a name that is no installed library (naming the installed ones): CMake has no name pattern of its own.
# Without the selector (a hand-made directory): the name as given, else the CPU library.
#
# THE EXPLICIT NAME, in this order:
#   1. -DMOJOLEARN_LIB_NAME=<library> on the CMake command line (or MOJOLEARN_LIB_NAME set before this file is
#      included). As every -D, it stays in the build directory's cache until another is given or it is removed
#      (-UMOJOLEARN_LIB_NAME), and it wins over the environment at every configure.
#   2. the environment's MOJOLEARN_LIB_NAME, read at EVERY configure: with no -D, a newly exported name takes effect at
#      the next configure of the same build directory, and an unset one gives the choice back to the selector.
# This file never writes MOJOLEARN_LIB_NAME, so the cache holds it only when the user gave it: a library chosen at an
# earlier configure is never read back as a given name. The library taken, and why, is said at every configure (the
# STATUS line) and kept in the cache as MOJOLEARN_LIB_CHOSEN, for reading only.
set(_mojolearn_lib_asked "${MOJOLEARN_LIB_NAME}")
set(_mojolearn_lib_why "named by -DMOJOLEARN_LIB_NAME")
if("${_mojolearn_lib_asked}" STREQUAL "")
  set(_mojolearn_lib_asked "$ENV{MOJOLEARN_LIB_NAME}")
  set(_mojolearn_lib_why "named by the environment's MOJOLEARN_LIB_NAME")
endif()
if(NOT "${MOJOLEARN_LIB_DIR}" STREQUAL "" AND EXISTS "${MOJOLEARN_LIB_DIR}/mojolearn_select")
  execute_process(COMMAND "${MOJOLEARN_LIB_DIR}/mojolearn_select" "${MOJOLEARN_LIB_DIR}" "${_mojolearn_lib_asked}"
                  OUTPUT_VARIABLE _mojolearn_lib_name ERROR_VARIABLE _mojolearn_select_error
                  RESULT_VARIABLE _mojolearn_select_rc OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT _mojolearn_select_rc EQUAL 0)
    message(FATAL_ERROR "mojolearn C++: ${_mojolearn_select_error}")
  elseif(NOT "${_mojolearn_select_error}" STREQUAL "")
    # what the program says beside its answer (adapters/select/mojolearn_select.c: a test variable in use; with
    # SEL_LINKED_AMD 0, the CPU library linked where an AMD library is present)
    message(WARNING "mojolearn C++: ${_mojolearn_select_error}")
  endif()
  if("${_mojolearn_lib_asked}" STREQUAL "")
    set(_mojolearn_lib_why "chosen by ${MOJOLEARN_LIB_DIR}/mojolearn_select for this machine")
  endif()
elseif(NOT "${_mojolearn_lib_asked}" STREQUAL "")
  set(_mojolearn_lib_name "${_mojolearn_lib_asked}")
else()
  set(_mojolearn_lib_name "mojolearn_core")
  set(_mojolearn_lib_why "no name given and no mojolearn_select in the library directory")
endif()
set(MOJOLEARN_LIB_CHOSEN "${_mojolearn_lib_name}" CACHE INTERNAL
    "the core library this build directory links (written at every configure; MOJOLEARN_LIB_NAME names another)")
message(STATUS "mojolearn C++: core library ${_mojolearn_lib_name} (${_mojolearn_lib_why})")

function(_mojolearn_fail what)
  message(FATAL_ERROR "mojolearn C++: ${what}\n  ${_mojolearn_how}")
endfunction()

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
if(EXISTS "${MOJOLEARN_LIB_DIR}/lib${_mojolearn_lib_name}.dylib")
  set(MOJOLEARN_CORE_LIBRARY "${MOJOLEARN_LIB_DIR}/lib${_mojolearn_lib_name}.dylib")
elseif(EXISTS "${MOJOLEARN_LIB_DIR}/lib${_mojolearn_lib_name}.so")
  set(MOJOLEARN_CORE_LIBRARY "${MOJOLEARN_LIB_DIR}/lib${_mojolearn_lib_name}.so")
else()
  _mojolearn_fail("no lib${_mojolearn_lib_name}.so or .dylib in ${MOJOLEARN_LIB_DIR}")
endif()
foreach(_rt libKGENCompilerRTShared libAsyncRTMojoBindings)
  if(NOT EXISTS "${MOJOLEARN_RUNTIME_LIB_DIR}/${_rt}.dylib" AND NOT EXISTS "${MOJOLEARN_RUNTIME_LIB_DIR}/${_rt}.so")
    _mojolearn_fail("no ${_rt}.dylib or .so in ${MOJOLEARN_RUNTIME_LIB_DIR}")
  endif()
endforeach()
foreach(_generated estimators.hpp functions.hpp session_functions.hpp constants.hpp words.hpp)
  if(NOT EXISTS "${_mojolearn_cpp_include}/mojolearn/${_generated}")
    message(FATAL_ERROR "mojolearn C++: ${_mojolearn_cpp_include}/mojolearn/${_generated} is not there: in a checkout, "
                        "run python3 tools/ops/gen_adapters.py --lang cpp from the repository")
  endif()
endforeach()

# The runtime's family and function locks are std::mutex (capi/mojolearn_core.h "THREADS"): the platform's threads
# library, which older glibc needs linked explicitly.
if(_mojolearn_imported)
  # (a package's dependency: find_dependency forwards QUIET / REQUIRED and, when it is missing, makes
  # find_package(mojolearn) report the package as not found instead of stopping inside it; CMake's documented form)
  include(CMakeFindDependencyMacro)
  find_dependency(Threads)
else()
  find_package(Threads REQUIRED)
endif()

if(_mojolearn_imported)
  add_library(mojolearn::cpp INTERFACE IMPORTED)
  set(_mojolearn_target mojolearn::cpp)
else()
  add_library(mojolearn_cpp INTERFACE)
  add_library(mojolearn::cpp ALIAS mojolearn_cpp)
  set(_mojolearn_target mojolearn_cpp)
endif()
# (target properties, set alike on the imported and the plain target: the same include directories, standard,
# libraries and link options in both forms)
set(_mojolearn_link_options "LINKER:-rpath,${MOJOLEARN_LIB_DIR}" "LINKER:-rpath,${MOJOLEARN_RUNTIME_LIB_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The Mojo runtime libraries are a dependency of libmojolearn_core, not of the program: a DT_RUNPATH (the GNU
  # linkers' default) is not searched for a library's own dependencies, a DT_RPATH is. macOS resolves the core
  # library's @rpath entries against the program's rpaths already.
  list(APPEND _mojolearn_link_options "LINKER:--disable-new-dtags")
endif()
set_target_properties(${_mojolearn_target} PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_mojolearn_cpp_include};${MOJOLEARN_CAPI_DIR}"
  INTERFACE_COMPILE_FEATURES cxx_std_17
  INTERFACE_LINK_LIBRARIES "${MOJOLEARN_CORE_LIBRARY};Threads::Threads"
  INTERFACE_LINK_OPTIONS "${_mojolearn_link_options}")
