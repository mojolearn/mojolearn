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
#   2. the library install_mojolearn() put into tools::R_user_dir("mojolearn", "data")/<library version>/lib;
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
#
# WHICH LIBRARY THE PACKAGE WORKS WITH (2026-12-19; the way the R package 'torch' obtains its library). The package
# pins no library release and carries no checksum of one. It works with every Mojolearn library whose C API version
# is `.ml_abi_version` and whose estimator schema hash is `.ml_schema_hash` (the two numbers the wrappers and the
# glue were generated from; ml_bind and ml_abi_check refuse any other library at load). install_mojolearn() finds the
# releases that match from the manifest each release publishes (NATIVE-ARCHIVES.txt on the GitHub release
# v<version>): the release's own C API version and schema hash, the same two numbers of every earlier release, the
# address of its archives, the archive of each platform and the sha256 of each archive. One request reads the newest
# release's manifest; a second one is made only when the newest matching release is an earlier one.

.ml_lib <- new.env(parent = emptyenv())

# The platforms the release builds a library for: the key of each in a release's manifest (`# platform` lines).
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
  paste0("mojolearn: the Mojolearn library is not installed: run mojolearn::install_mojolearn() once ",
         "(or set MOJOLEARN_LIB_DIR to a directory holding libmojolearn_core)")
}

# Where install_mojolearn() writes: one directory per library version under the root, and one version at a time (an
# installation removes the others). The installed one is the directory there that holds a library; were there
# several (left by hand), the highest version.
.ml_user_lib_root <- function() tools::R_user_dir("mojolearn", which = "data")
.ml_user_lib_dir <- function() {
  root <- .ml_user_lib_root()
  dirs <- if (dir.exists(root)) list.dirs(root, recursive = FALSE) else character(0)
  dirs <- dirs[vapply(dirs, function(d) .ml_has_library(file.path(d, "lib")), logical(1))]
  if (length(dirs) == 0L) return("")
  if (length(dirs) > 1L) dirs <- dirs[order(.ml_version_rank(basename(dirs)), decreasing = TRUE)]
  dirs[[1L]]
}

# Versions as sortable values: a plain version ("0.9.2") by its numbers; anything else (a pre-release such as
# "0.9.2rc1", a name that is no version) ranks below every plain version, so it is never taken as the newest.
.ml_version_rank <- function(versions) {
  plain <- grepl("^[0-9]+(\\.[0-9]+)*$", versions)
  value <- rep(-1, length(versions))
  if (any(plain)) value[plain] <- xtfrm(numeric_version(versions[plain]))
  value
}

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
  mine <- .ml_user_lib_dir()
  if (nzchar(mine)) return(list(dir = file.path(mine, "lib"), how = "install_mojolearn()"))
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
  note <- getNativeSymbolInfo("mojolearn_select_note", dll)$address
  chosen <- .Call(C_ml_select, entry, note, dir, explicit)
  if (chosen$rc != 0L) stop(chosen$text, call. = FALSE)
  # the message of a fall-back to the CPU library (a Mac whose Metal cannot run the installed Metal library), as a
  # package's startup message: an R GUI shows no standard error, and a message never stops the load
  if (nzchar(chosen$note)) packageStartupMessage(chosen$note)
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
        stop(sprintf(paste0("mojolearn: %s has no function %s: it is not a library this package works with (C API ",
                            "version %d): run mojolearn::install_mojolearn()"), path, s,
                     as.integer(.ml_abi_version)), call. = FALSE)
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

# THE RELEASE MANIFEST. Each Mojolearn release publishes one small text file, NATIVE-ARCHIVES.txt, on its GitHub
# release v<version> (tools/ops/native_archive.py manifest writes it; docs/release/R.md "The manifest"). Its lines:
#   # release <version> c_api <n> schema <hash>    the release it belongs to and what its library is
#   # earlier <version> c_api <n> schema <hash>    the same for each release before it (one line each)
#   # archives <https address>                     where this release's archives are downloaded from
#   # platform <key> <file>                        the archive of each platform key (.ml_platform, "<gpu>-<platform>")
#   <sha256>  <file>                               the sha256 of each archive (the format of sha256sum)
# Any other line is skipped. The newest release's manifest is at a fixed address (GitHub's "latest" redirect), so
# one request says which releases this package works with.
.ml_manifest_name <- "NATIVE-ARCHIVES.txt"
.ml_release_base <- "https://github.com/mojolearn/mojolearn/releases"

.ml_is_address <- function(x) grepl("^[a-zA-Z][a-zA-Z0-9+.-]*://", x)

# NAME under BASE (an https:// or file:// address, or a directory) as a local file: list(path, temporary). A download
# goes into the R session's temporary directory.
.ml_fetch <- function(base, name) {
  if (!.ml_is_address(base)) {
    path <- file.path(base, name)
    if (!file.exists(path)) stop(sprintf("mojolearn: no %s in %s", name, base), call. = FALSE)
    return(list(path = path, temporary = FALSE))
  }
  if (!grepl("^(https|file)://", base)) {
    stop(sprintf(paste0("mojolearn: the library is downloaded over https:// only (or read from a file:// address ",
                        "or a directory), not from %s"), base), call. = FALSE)
  }
  path <- tempfile(fileext = if (grepl("\\.tar\\.gz$", name)) ".tar.gz" else ".txt")
  url <- paste0(sub("/*$", "/", base), name)
  rc <- tryCatch(suppressWarnings(utils::download.file(url, path, mode = "wb", quiet = !interactive())),
                 error = function(e) conditionMessage(e))
  if (!is.numeric(rc) || rc != 0) {
    unlink(path)
    stop(sprintf("mojolearn: the download of %s failed%s", url,
                 if (is.character(rc)) paste0(" (", rc, ")") else ""), call. = FALSE)
  }
  list(path = path, temporary = TRUE)
}

# A manifest read: list(release = list(version, c_api, schema), releases (the release and every earlier one, each
# such a list), archives (the address), platform (file by key), sha256 (hash by file)).
.ml_read_manifest <- function(path, what) {
  release <- NULL
  releases <- list()
  archives <- ""
  platform <- character(0)
  sums <- character(0)
  for (w in strsplit(trimws(readLines(path, warn = FALSE)), "[ \t]+")) {
    if (length(w) == 0L) next
    if (identical(w[[1L]], "#")) {
      if (length(w) == 7L && w[[2L]] %in% c("release", "earlier") && identical(w[[4L]], "c_api") &&
            identical(w[[6L]], "schema")) {
        entry <- list(version = w[[3L]], c_api = w[[5L]], schema = w[[7L]])
        if (identical(w[[2L]], "release")) release <- entry
        releases[[length(releases) + 1L]] <- entry
      } else if (length(w) == 3L && identical(w[[2L]], "archives")) {
        archives <- w[[3L]]
      } else if (length(w) == 4L && identical(w[[2L]], "platform")) {
        platform[[w[[3L]]]] <- w[[4L]]
      }
    } else if (length(w) == 2L && grepl("^[0-9a-fA-F]{64}$", w[[1L]])) {
      sums[[sub("^\\*", "", w[[2L]])]] <- tolower(w[[1L]])
    }
  }
  if (is.null(release)) {
    stop(sprintf("mojolearn: %s is not a Mojolearn release manifest (it has no `# release` line)", what),
         call. = FALSE)
  }
  list(release = release, releases = releases, archives = archives, platform = platform, sha256 = sums)
}

# Does this package work with the library of a manifest entry? The same C API version and the same estimator schema
# hash (compared as text: the hash is a 64-bit number), the two things the library itself is checked for at load.
.ml_matches <- function(entry) {
  identical(entry$c_api, as.character(as.integer(.ml_abi_version))) &&
    identical(entry$schema, as.character(.ml_schema_hash))
}

.ml_says <- function(entry) {
  sprintf("the library %s has C API version %s and estimator schema %s", entry$version, entry$c_api, entry$schema)
}

.ml_wants <- function() {
  sprintf("this R package (%s) works with C API version %d and estimator schema %s", .ml_package_version,
          as.integer(.ml_abi_version), as.character(.ml_schema_hash))
}

# The release to install: list(manifest, base (where its archives are read from), note (a sentence for the user when
# it is not the newest release, else NULL)). VERSION NULL: the newest release this package works with. FROM NULL:
# GitHub; else one release's manifest and archives, kept in one place (a mirror, a directory copied by hand).
.ml_choose_release <- function(from, version) {
  mirror <- !is.null(from)
  read <- function(v) {
    base <- if (mirror) {
      from
    } else if (is.null(v)) {
      paste0(.ml_release_base, "/latest/download")
    } else {
      paste0(.ml_release_base, "/download/v", v)
    }
    got <- .ml_fetch(base, .ml_manifest_name)
    if (got$temporary) on.exit(unlink(got$path), add = TRUE)
    .ml_read_manifest(got$path, paste0(sub("/*$", "/", base), .ml_manifest_name))
  }
  manifest <- read(version)
  own <- manifest$release
  note <- NULL
  fits <- Filter(.ml_matches, manifest$releases)
  fitting <- vapply(fits, function(e) e$version, "")
  others <- if (length(fitting) > 0L) {
    sprintf("the releases it works with: %s", paste(fitting, collapse = ", "))
  } else {
    "no release listed there works with it: update the R package (install.packages(\"mojolearn\"))"
  }
  if (!is.null(version) && !identical(own$version, version)) {
    stop(sprintf("mojolearn: the manifest read is of the library %s, not of %s: nothing was installed", own$version,
                 version), call. = FALSE)
  }
  if (!.ml_matches(own)) {
    # never a library the package cannot load: a named version, or a mirror's one release, is refused; otherwise the
    # newest earlier release that matches is taken, and the user is told which and why
    if (!is.null(version) || mirror || length(fitting) == 0L) {
      stop(sprintf("mojolearn: %s; %s; %s. Nothing was installed", .ml_says(own), .ml_wants(), others),
           call. = FALSE)
    }
    best <- fitting[[which.max(.ml_version_rank(fitting))]]
    note <- sprintf(paste0("mojolearn: the newest release is %s, and %s; %s. Installing %s, the newest release ",
                           "this package works with (a newer R package works with %s)"), own$version, .ml_says(own),
                    .ml_wants(), best, own$version)
    manifest <- read(best)
    if (!identical(manifest$release$version, best) || !.ml_matches(manifest$release)) {
      stop(sprintf("mojolearn: the manifest of the release %s says %s; %s. Nothing was installed", best,
                   .ml_says(manifest$release), .ml_wants()), call. = FALSE)
    }
  }
  base <- if (mirror) from else manifest$archives
  if (!mirror && !grepl("^https://", base)) {
    stop(sprintf("mojolearn: the manifest of the release %s names no https:// address for its archives",
                 manifest$release$version), call. = FALSE)
  }
  list(manifest = manifest, base = base, note = note)
}

#' Download and install the Mojolearn library
#'
#' @return the directory installed into, invisibly; FALSE when the user declined.
install_mojolearn <- function(gpu = c("none", "nvidia", "amd"), version = NULL, sha256 = NULL, from = NULL,
                              ask = TRUE) {
  gpu <- match.arg(gpu)
  if (!is.logical(ask) || length(ask) != 1L || is.na(ask)) {
    stop("mojolearn: ask is TRUE or FALSE", call. = FALSE)
  }
  if (!is.null(version) && !(is.character(version) && length(version) == 1L &&
                               grepl("^[0-9]+\\.[0-9]+\\.[0-9]+((a|b|rc)[0-9]+)?$", version))) {
    stop("mojolearn: version is NULL (the newest release this package works with) or one release, such as \"0.9.2\"",
         call. = FALSE)
  }
  if (!is.null(sha256) && !(is.character(sha256) && length(sha256) >= 1L &&
                              all(grepl("^[0-9a-fA-F]{64}$", sha256)))) {
    stop("mojolearn: sha256 is NULL or the SHA-256 of each archive to install, 64 hexadecimal digits each",
         call. = FALSE)
  }
  if (!is.null(from) && !(is.character(from) && length(from) == 1L && nzchar(from))) {
    stop("mojolearn: from is NULL or one https:// or file:// address or directory", call. = FALSE)
  }
  # CRAN's policy allows writing to the user's file space only with the user's confirmation in an interactive
  # session: asked by default, and refused in a non-interactive session unless the caller said ask = FALSE
  if (ask && !interactive()) {
    stop(paste0("mojolearn: install_mojolearn() asks before it writes into ", .ml_user_lib_root(), "; in a ",
                "non-interactive session call install_mojolearn(ask = FALSE) to install without asking"),
         call. = FALSE)
  }
  plat <- .ml_platform()
  if (is.na(plat)) stop(.ml_sentence_absent(), call. = FALSE)
  if (gpu != "none" && plat != "linux-x86_64") {
    stop("mojolearn: the NVIDIA and AMD libraries are built for Linux x86-64 only", call. = FALSE)
  }
  old <- options(timeout = max(3600, getOption("timeout")))
  on.exit(options(old), add = TRUE)
  # which release: its manifest (a small text file) is read first, into the session's temporary directory
  chosen <- .ml_choose_release(from, version)
  manifest <- chosen$manifest
  base <- chosen$base
  library_version <- manifest$release$version
  keys <- c(plat, if (gpu != "none") paste0(gpu, "-", plat))
  pick <- function(table, names_wanted) {
    vapply(names_wanted, function(k) if (k %in% names(table)) table[[k]] else "", "", USE.NAMES = FALSE)
  }
  files <- pick(manifest$platform, keys)
  if (!all(nzchar(files))) {
    stop(sprintf("mojolearn: the release %s has no archive for %s", library_version,
                 paste(keys[!nzchar(files)], collapse = ", ")), call. = FALSE)
  }
  sums <- pick(manifest$sha256, files)
  if (!all(nzchar(sums))) {
    stop(sprintf("mojolearn: the manifest of the release %s gives no sha256 for %s: nothing was installed",
                 library_version, paste(files[!nzchar(sums)], collapse = ", ")), call. = FALSE)
  }
  # THE PINNED FORM: the caller's own sha256 of each archive (named by the archive's file name or its platform key,
  # or unnamed in the order core, GPU). Every archive to install must have one, and the manifest must agree with it
  # before anything is downloaded; the download is then checked against it as well.
  if (!is.null(sha256)) {
    pins <- tolower(sha256)
    if (is.null(names(sha256))) {
      if (length(pins) != length(files)) {
        stop(sprintf("mojolearn: sha256 has %d values for the %d archives to install (%s)", length(pins),
                     length(files), paste(files, collapse = ", ")), call. = FALSE)
      }
    } else {
      named <- names(sha256)
      at <- ifelse(files %in% named, match(files, named), match(keys, named))
      if (anyNA(at)) {
        stop(sprintf("mojolearn: sha256 names no value for %s", paste(files[is.na(at)], collapse = ", ")),
             call. = FALSE)
      }
      pins <- pins[at]
    }
    if (!identical(unname(pins), unname(sums))) {
      bad <- which(pins != sums)[[1L]]
      stop(sprintf("mojolearn: the release %s publishes sha256 %s for %s, not the %s given: nothing was installed",
                   library_version, sums[[bad]], files[[bad]], pins[[bad]]), call. = FALSE)
    }
  }
  root <- .ml_user_lib_root()
  target <- file.path(root, library_version)
  if (!is.null(chosen$note)) message(chosen$note)
  if (ask) {
    answer <- utils::askYesNo(sprintf("Install the Mojolearn library %s (%s) from %s into %s?", library_version,
                                      paste(files, collapse = ", "), base, target))
    if (!isTRUE(answer)) {
      message("mojolearn: nothing was installed")
      return(invisible(FALSE))
    }
  }
  # every archive downloaded and its sha256 checked BEFORE anything is unpacked
  paths <- character(0)
  for (k in seq_along(files)) {
    got <- .ml_fetch(base, files[[k]])
    if (got$temporary) on.exit(unlink(got$path), add = TRUE)
    have <- .ml_sha256(got$path)
    if (!identical(have, sums[[k]])) {
      stop(sprintf("mojolearn: %s has sha256 %s, not the %s the release %s publishes: nothing was installed",
                   files[[k]], have, sums[[k]], library_version), call. = FALSE)
    }
    paths[[k]] <- got$path
  }
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile("staging-", tmpdir = root)
  dir.create(staging)
  on.exit(unlink(staging, recursive = TRUE), add = TRUE)
  top_name <- paste0("mojolearn-", library_version)
  for (k in seq_along(files)) {
    path <- paths[[k]]
    # every member under mojolearn-<version>/, none absolute and none with a `..` part, before anything is unpacked
    # (R's untar writes where a member's name says; the release's archives hold only regular files and directories)
    members <- utils::untar(path, list = TRUE, tar = "internal")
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
  top <- file.path(staging, top_name)
  if (!.ml_has_library(file.path(top, "lib"))) {
    stop(sprintf("mojolearn: %s holds no %s/lib/libmojolearn_core", files[[1L]], top_name), call. = FALSE)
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
