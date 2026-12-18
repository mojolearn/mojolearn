# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
#
# THE MOJOLEARN LIBRARY, FOUND AND OPENED AT LOAD (CRAN preparation, 2026-12-15).
#
# The package compiles and installs with no Mojolearn library and no Mojolearn header (src/mojolearn_core_api.h is its
# own generated copy of the header's constants; src/mojolearn_glue.c calls the core through a table of pointers). The
# library is compiled Mojo, built by the Mojolearn release and far larger than a CRAN package may be, so it is never
# downloaded at installation or at library(mojolearn): it is found at load, in this order,
#
#   1. getOption("mojolearn.lib_dir"), else MOJOLEARN_LIB_DIR: a directory given by the user (a development build, a
#      library unpacked by hand); MOJOLEARN_RUNTIME_LIB_DIR names the Mojo runtime libraries' directory when they are
#      not beside it, MOJOLEARN_LIB_NAME the library to load (a GPU column, the fast mode);
#   2. the library install_mojolearn() put into tools::R_user_dir("mojolearn", "data")/<version>/lib;
#   3. a Homebrew installation of Mojolearn (the keg's lib/: HOMEBREW_PREFIX, /opt/homebrew, /usr/local,
#      /home/linuxbrew/.linuxbrew),
#
# then opened with dyn.load (the two Mojo runtime libraries first, by full path, as every adapter that opens the core at
# run time does), the library chosen by the selector beside it (libmojolearn_select: adapters/select/mojolearn_select.c,
# the one rule for every language), and the address of every core function the glue calls handed to the glue once
# (ml_bind). When none is found, every call refuses with ONE sentence saying how to get it (or, on a platform the
# release builds no library for, saying so); mojolearn_available() is FALSE. Nothing here writes outside the R
# session's temporary directory except install_mojolearn(), which asks first in an interactive session.
#
# dyn.load's defaults (local = TRUE, now = TRUE: RTLD_LOCAL | RTLD_NOW) are the flags every adapter uses for these
# libraries (python_capi/mojolearn_capi/_runtime.py `_MODE`): the core's functions are reached only through the
# addresses handed to the glue, and a GPU library finds its CPU sibling and the runtime by its own run path, not
# through global symbols. NOTHING IS UNLOADED when the namespace is unloaded (no .onUnload): the Mojo runtime keeps
# worker threads running inside its library, so dyn.unload of it (or of the core it serves) could pull code from
# under a running thread, and the glue's finalizers (models still referenced from R) call the core through the
# table at the next garbage collection. A namespace loaded again reuses the open libraries (dyn.load of a loaded path
# returns the same handle) and binds the table again.

.ml_lib <- new.env(parent = emptyenv())

# The platforms the release builds a library for: the key of each in R/native_archives.R.
.ml_platform <- function() {
  info <- Sys.info()
  sys <- if (is.null(info)) "" else info[["sysname"]]
  machine <- if (is.null(info)) "" else info[["machine"]]
  if (identical(sys, "Linux") && machine %in% c("x86_64", "amd64")) return("linux-x86_64")
  if (identical(sys, "Darwin") && machine %in% c("arm64", "aarch64")) return("macos-arm64")
  NA_character_
}

.ml_lib_ext <- function() if (identical(Sys.info()[["sysname"]], "Darwin")) ".dylib" else ".so"

.ml_sentence_absent <- function() {
  if (is.na(.ml_platform())) {
    info <- Sys.info()
    return(sprintf(paste0("mojolearn: the Mojolearn library is built for Linux x86-64 and macOS arm64 only, not for ",
                          "%s %s, so this package cannot fit or call anything here"),
                   if (is.null(info)) R.version$os else info[["sysname"]],
                   if (is.null(info)) R.version$arch else info[["machine"]]))
  }
  sprintf(paste0("mojolearn: the Mojolearn library %s is not installed: run mojolearn::install_mojolearn() once ",
                 "(or set MOJOLEARN_LIB_DIR to a directory holding libmojolearn_core)"), .ml_package_version)
}

# The directory install_mojolearn() writes, for this package's version.
.ml_user_lib_root <- function() tools::R_user_dir("mojolearn", which = "data")
.ml_user_lib_dir <- function() file.path(.ml_user_lib_root(), .ml_package_version)

.ml_has_library <- function(dir) {
  ext <- .ml_lib_ext()
  nzchar(dir) && (file.exists(file.path(dir, paste0("libmojolearn_core", ext))) ||
                    file.exists(file.path(dir, paste0("libmojolearn_select", ext))))
}

# (directory, how it was found) of the first place that holds a library, or NULL. A directory the user named that holds
# none is an error naming it (never passed over for another).
.ml_find_library <- function() {
  given <- getOption("mojolearn.lib_dir", "")
  how <- "the option mojolearn.lib_dir"
  if (!nzchar(given)) {
    given <- Sys.getenv("MOJOLEARN_LIB_DIR")
    how <- "MOJOLEARN_LIB_DIR"
  }
  if (nzchar(given)) {
    if (!.ml_has_library(given)) {
      stop(sprintf("mojolearn: %s is %s, which holds no libmojolearn_core", how, given), call. = FALSE)
    }
    return(list(dir = normalizePath(given), how = how))
  }
  mine <- file.path(.ml_user_lib_dir(), "lib")
  if (.ml_has_library(mine)) return(list(dir = mine, how = "install_mojolearn()"))
  brew <- unique(c(Sys.getenv("HOMEBREW_PREFIX"), "/opt/homebrew", "/usr/local", "/home/linuxbrew/.linuxbrew"))
  for (prefix in brew[nzchar(brew)]) {
    keg <- file.path(prefix, "opt", "mojolearn", "lib")
    if (.ml_has_library(keg)) return(list(dir = keg, how = "Homebrew"))
  }
  NULL
}

# The library's name in `dir`: the selector's choice (adapters/select/mojolearn_select.c) when it is there, else the
# explicit name (MOJOLEARN_LIB_NAME) or the CPU library.
.ml_choose <- function(dir, explicit) {
  path <- file.path(dir, paste0("libmojolearn_select", .ml_lib_ext()))
  if (!file.exists(path)) return(if (nzchar(explicit)) explicit else "mojolearn_core")
  dll <- dyn.load(path)
  .ml_lib$dlls <- c(.ml_lib$dlls, list(dll))
  entry <- getNativeSymbolInfo("mojolearn_select_library", dll)$address
  chosen <- .Call(C_ml_select, entry, dir, explicit)
  if (chosen$rc != 0L) stop(chosen$text, call. = FALSE)
  chosen$text
}

# Opens the library and binds the glue to it; on any failure leaves the glue refusing with the reason. Never raises:
# it runs at load, and the package must load without the library. TRUE when bound.
.ml_open_library <- function() {
  .ml_lib$bound <- FALSE
  .ml_lib$dir <- NULL
  .ml_lib$name <- NULL
  .ml_lib$reason <- .ml_sentence_absent()
  .Call(C_ml_bind, NULL, .ml_lib$reason)
  if (is.na(.ml_platform()) && !nzchar(Sys.getenv("MOJOLEARN_LIB_DIR")) && !nzchar(getOption("mojolearn.lib_dir", ""))) {
    return(FALSE)
  }
  outcome <- tryCatch({
    found <- .ml_find_library()
    if (is.null(found)) return(FALSE)
    ext <- .ml_lib_ext()
    rtdir <- Sys.getenv("MOJOLEARN_RUNTIME_LIB_DIR")
    for (rt in c("libKGENCompilerRTShared", "libAsyncRTMojoBindings")) {
      path <- file.path(if (nzchar(rtdir)) rtdir else found$dir, paste0(rt, ext))
      if (file.exists(path)) {
        .ml_lib$dlls <- c(.ml_lib$dlls, list(dyn.load(path)))
      } else if (nzchar(rtdir)) {
        stop(sprintf("mojolearn: no %s%s in MOJOLEARN_RUNTIME_LIB_DIR (%s)", rt, ext, rtdir), call. = FALSE)
      }
    }
    name <- .ml_choose(found$dir, Sys.getenv("MOJOLEARN_LIB_NAME"))
    path <- file.path(found$dir, paste0("lib", name, ext))
    if (!file.exists(path)) stop(sprintf("mojolearn: no lib%s%s in %s", name, ext, found$dir), call. = FALSE)
    dll <- dyn.load(path)
    .ml_lib$dlls <- c(.ml_lib$dlls, list(dll))
    symbols <- .Call(C_ml_core_symbols)
    addresses <- lapply(symbols, function(s) {
      tryCatch(getNativeSymbolInfo(s, dll)$address, error = function(e) {
        stop(sprintf("mojolearn: %s has no function %s: it is not the library of version %s", path, s,
                     .ml_package_version), call. = FALSE)
      })
    })
    # ml_bind checks the library's C API version and schema hash against the glue's before it binds (a library of
    # another version raises here and is not used); ml_abi_check then compares the schema the R wrappers were
    # generated from
    .Call(C_ml_bind, addresses, NULL)
    abi <- .Call(C_ml_abi_check, .ml_schema_hash)
    if (!identical(as.integer(abi), as.integer(.ml_abi_version))) {
      stop(sprintf("mojolearn: %s has C API version %d but this package was made for version %d", path,
                   as.integer(abi), as.integer(.ml_abi_version)), call. = FALSE)
    }
    .ml_lib$dir <- found$dir
    .ml_lib$name <- name
    .ml_lib$how <- found$how
    TRUE
  }, error = function(e) {
    .ml_lib$reason <- conditionMessage(e)
    .Call(C_ml_bind, FALSE, .ml_lib$reason)
    FALSE
  })
  .ml_lib$bound <- isTRUE(outcome)
  .ml_lib$bound
}

# R CMD check allows a package at most two threads at once: the library's host thread ceiling, MOJOLEARN_CPU_THREADS
# (read once per process, at the core's first split; every host split of the core goes through it,
# src/core/host_parallel.mojo), is set to 2 before the library is opened, unless the user set it. R CMD check is seen
# by _R_CHECK_LIMIT_CORES_ (set by --as-cran) or _R_CHECK_PACKAGE_NAME_ (set by every R CMD check for the processes
# that run the examples and tests). Elsewhere nothing is changed.
.ml_limit_check_threads <- function() {
  limit <- Sys.getenv("_R_CHECK_LIMIT_CORES_")
  checking <- (nzchar(limit) && !identical(tolower(limit), "false")) || nzchar(Sys.getenv("_R_CHECK_PACKAGE_NAME_"))
  if (checking && !nzchar(Sys.getenv("MOJOLEARN_CPU_THREADS"))) {
    Sys.setenv(MOJOLEARN_CPU_THREADS = "2")
  }
}

#' Is the Mojolearn library loaded?
#'
#' @return TRUE when the package found and opened the Mojolearn library; FALSE otherwise.
mojolearn_available <- function() isTRUE(.ml_lib$bound)

#' Where the Mojolearn library was found
#'
#' @return a list: available, directory, library, found_by, reason.
mojolearn_library <- function() {
  list(available = mojolearn_available(), directory = .ml_lib$dir, library = .ml_lib$name, found_by = .ml_lib$how,
       reason = if (mojolearn_available()) NULL else .ml_lib$reason)
}

# The sha256 of a file: tools::sha256sum (R 4.5 and later), else the digest package.
.ml_sha256 <- function(path) {
  tools_ns <- asNamespace("tools")
  if (exists("sha256sum", envir = tools_ns, inherits = FALSE)) {
    return(unname(tolower(get("sha256sum", envir = tools_ns)(path))))
  }
  if (requireNamespace("digest", quietly = TRUE)) {
    return(tolower(digest::digest(path, algo = "sha256", file = TRUE)))
  }
  stop("mojolearn: checking the download needs R 4.5 or later (tools::sha256sum) or the digest package",
       call. = FALSE)
}

#' Download and install the Mojolearn library
#'
#' @return the directory installed into, invisibly; FALSE when the user declined.
install_mojolearn <- function(gpu = c("none", "nvidia", "amd"), from = NULL, ask = TRUE) {
  gpu <- match.arg(gpu)
  if (!is.logical(ask) || length(ask) != 1L || is.na(ask)) {
    stop("mojolearn: ask is TRUE or FALSE", call. = FALSE)
  }
  # CRAN's policy allows writing to the user's file space only with the user's confirmation in an interactive
  # session: asked by default, and refused in a non-interactive session unless the caller said ask = FALSE
  if (ask && !interactive()) {
    stop(paste0("mojolearn: install_mojolearn() asks before it writes into ", .ml_user_lib_dir(), "; in a ",
                "non-interactive session call install_mojolearn(ask = FALSE) to install without asking"),
         call. = FALSE)
  }
  plat <- .ml_platform()
  if (is.na(plat)) stop(.ml_sentence_absent(), call. = FALSE)
  if (gpu != "none" && plat != "linux-x86_64") {
    stop("mojolearn: the NVIDIA and AMD libraries are built for Linux x86-64 only", call. = FALSE)
  }
  # the release's own record of its archives (R/native_archives.R, written from the release's NATIVE-SHA256SUMS):
  # the file of each platform and its sha256, for this package's version only
  record <- .ml_native_archives
  if (!identical(record$version, .ml_package_version)) {
    stop(sprintf("mojolearn: the archive record is of version %s, the package %s", record$version,
                 .ml_package_version), call. = FALSE)
  }
  keys <- c(plat, if (gpu != "none") paste0(gpu, "-", plat))
  pick <- function(table) vapply(keys, function(k) if (k %in% names(table)) table[[k]] else "", "")
  files <- pick(record$files)
  sums <- pick(record$sha256)
  if (!all(nzchar(files)) || !all(nzchar(sums))) {
    stop(sprintf(paste0("mojolearn: this build of the package records no release archive for %s (a development ",
                        "build): set MOJOLEARN_LIB_DIR to a directory holding libmojolearn_core"),
                 paste(keys[!nzchar(files) | !nzchar(sums)], collapse = ", ")), call. = FALSE)
  }
  base <- if (is.null(from)) record$url else from
  remote <- grepl("^[a-zA-Z][a-zA-Z0-9+.-]*://", base)
  if (remote && !grepl("^(https|file)://", base)) {
    stop("mojolearn: the library is downloaded over https:// only (or read from a file:// or a directory)",
         call. = FALSE)
  }
  target <- .ml_user_lib_dir()
  if (ask) {
    answer <- utils::askYesNo(sprintf("Install the Mojolearn library %s (%s) from %s into %s?", .ml_package_version,
                                      paste(files, collapse = ", "), base, target))
    if (!isTRUE(answer)) {
      message("mojolearn: nothing was installed")
      return(invisible(FALSE))
    }
  }
  root <- .ml_user_lib_root()
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile("staging-", tmpdir = root)
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE), add = TRUE)
  old <- options(timeout = max(3600, getOption("timeout")))
  on.exit(options(old), add = TRUE)
  for (k in seq_along(keys)) {
    if (remote) {
      path <- tempfile(fileext = ".tar.gz")
      on.exit(unlink(path), add = TRUE)
      url <- paste0(sub("/*$", "/", base), files[[k]])
      if (utils::download.file(url, path, mode = "wb", quiet = !interactive()) != 0) {
        stop(sprintf("mojolearn: the download of %s failed", url), call. = FALSE)
      }
    } else {
      path <- file.path(base, files[[k]])
      if (!file.exists(path)) stop(sprintf("mojolearn: no %s in %s", files[[k]], base), call. = FALSE)
    }
    got <- .ml_sha256(path)
    if (!identical(got, tolower(sums[[k]]))) {
      stop(sprintf("mojolearn: %s has sha256 %s, not the release's %s: nothing was installed", files[[k]], got,
                   sums[[k]]), call. = FALSE)
    }
    # every member under mojolearn-<version>/, none absolute and none with a `..` part, before anything is unpacked
    # (R's untar writes where a member's name says; the release's archives hold only regular files and directories)
    members <- utils::untar(path, list = TRUE, tar = "internal")
    top_name <- paste0("mojolearn-", .ml_package_version)
    parts <- strsplit(members, "[/\\\\]")
    unsafe <- grepl("^([/\\\\]|[A-Za-z]:)", members) |
      vapply(parts, function(p) any(p == ".."), logical(1)) |
      vapply(parts, function(p) length(p) == 0L || p[[1L]] != top_name, logical(1))
    if (length(members) == 0L || any(unsafe)) {
      stop(sprintf("mojolearn: %s holds a member outside %s/ (%s): nothing was installed", files[[k]], top_name,
                   if (any(unsafe)) members[unsafe][[1L]] else "no member"), call. = FALSE)
    }
    rc <- utils::untar(path, exdir = staging, tar = "internal")
    if (!is.null(rc) && !identical(as.integer(rc), 0L)) {
      stop(sprintf("mojolearn: %s did not unpack", files[[k]]), call. = FALSE)
    }
  }
  top <- file.path(staging, paste0("mojolearn-", .ml_package_version))
  if (!.ml_has_library(file.path(top, "lib"))) {
    stop(sprintf("mojolearn: %s holds no mojolearn-%s/lib/libmojolearn_core", files[[1L]], .ml_package_version),
         call. = FALSE)
  }
  unlink(target, recursive = TRUE)
  if (!file.rename(top, target)) stop(sprintf("mojolearn: could not move the library into %s", target), call. = FALSE)
  # the directory holds this version only: the libraries of other versions are removed
  for (other in setdiff(list.dirs(root, recursive = FALSE), c(target, staging))) {
    unlink(other, recursive = TRUE)
    message(sprintf("mojolearn: removed %s", other))
  }
  if (mojolearn_available()) {
    message(sprintf("mojolearn: installed into %s; this session keeps the library it loaded from %s until R restarts",
                    target, .ml_lib$dir))
  } else if (.ml_open_library()) {
    message(sprintf("mojolearn: installed into %s and loaded", target))
  } else {
    message(sprintf("mojolearn: installed into %s, but it did not load: %s", target, .ml_lib$reason))
  }
  invisible(target)
}

#' Remove the Mojolearn library install_mojolearn() installed
#'
#' @return TRUE when something was removed, invisibly.
uninstall_mojolearn <- function() {
  root <- .ml_user_lib_root()
  had <- dir.exists(root)
  unlink(root, recursive = TRUE)
  if (had) message(sprintf("mojolearn: removed %s (a library already loaded stays in use until R restarts)", root))
  invisible(had)
}
