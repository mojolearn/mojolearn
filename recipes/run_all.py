#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Run every recipe and say which hold: one line a recipe, exit 1 when any fails.

    python recipes/run_all.py                       # the Python recipes, with the installed `mojolearn`
    python recipes/run_all.py --language rust       # rust, cpp, julia, r or go; `all` for every language
    python recipes/run_all.py --only same_bits      # some of them, by name
    python recipes/run_all.py --with NAME           # also the recipes whose recipe.json says "needs": "NAME"
    python recipes/run_all.py --list                # what there is; nothing runs

A recipe passes when its program exits 0: it asserts its own check. Recipes are independent processes and run side by
side, as many as the cores and the free memory allow (WORKER_MB each). The compiled languages are built first, by their
own parallel build tools, against the library that MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR and MOJOLEARN_CAPI_DIR
name (the variables every language package reads); Julia's package is taken from this checkout and R's must be installed.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
#: language: the extension of its recipe
LANGUAGES = {"python": "py", "rust": "rs", "cpp": "cpp", "julia": "jl", "r": "R", "go": "go"}
FIELDS = ("title", "keywords", "operations", "device", "expects", "languages")
WORKER_MB = 1024
#: one C++ compiler process over the package's headers (an estimate, to be replaced by a measurement)
COMPILER_MB = 3072
GO_PACKAGE = "github.com/mojolearn/mojolearn/go/mojolearn"


def cores():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def workers(each_mb=WORKER_MB):
    try:
        free_mb = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2 ** 20
    except (ValueError, OSError):
        free_mb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2 ** 21   # half of what there is
    return max(1, min(cores(), free_mb // each_mb))


def recipes():
    """{name: its recipe.json}, each checked against the files beside it."""
    found, wrong = {}, []
    for name in sorted(os.listdir(HERE)):
        path = os.path.join(HERE, name, "recipe.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            about = json.load(f)
        wrong += ["%s: recipe.json has no %s" % (name, k) for k in FIELDS if not about.get(k)]
        there = {l for l, ext in LANGUAGES.items() if os.path.isfile(os.path.join(HERE, name, "recipe." + ext))}
        if there != set(about.get("languages", ())):
            wrong.append("%s: recipe.json lists %s, the files are %s" % (name, about.get("languages"), sorted(there)))
        found[name] = about
    if wrong:
        sys.exit("\n".join(wrong))
    return found


def source(name, language):
    return os.path.join(HERE, name, "recipe." + LANGUAGES[language])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def build(language, names, folder):
    """Build a language's recipes in `folder`: {name: the command that runs it}. A recipe that did not build has a command
    whose program is missing, and fails by that; the build's own output is in <folder>/build.log."""
    steps, commands, cwd = [], {}, folder
    os.makedirs(folder, exist_ok=True)
    if language == "python":
        return {n: [sys.executable, source(n, language)] for n in names}
    if language == "r":
        return {n: ["Rscript", source(n, language)] for n in names}
    if language == "julia":
        steps = [["julia", "--project=" + folder, "-e", "using Pkg; Pkg.develop(path = ARGS[1]); Pkg.instantiate()",
                  os.path.join(ROOT, "julia", "Mojolearn.jl")]]
        commands = {n: ["julia", "--project=" + folder, source(n, language)] for n in names}
    elif language == "cpp":
        text = ("cmake_minimum_required(VERSION 3.20)\nproject(recipes LANGUAGES CXX)\nset(CMAKE_CXX_STANDARD 17)\n"
                "set(CMAKE_RUNTIME_OUTPUT_DIRECTORY \"${CMAKE_BINARY_DIR}/bin\")\nadd_subdirectory(\"%s\" adapter)\n"
                % os.path.join(ROOT, "cpp"))
        for n in names:
            text += ("add_executable(%s \"%s\")\ntarget_link_libraries(%s PRIVATE mojolearn::cpp)\n"
                     % (n, source(n, language), n))
        write(os.path.join(folder, "CMakeLists.txt"), text)
        # (make's own -k: a recipe that does not compile leaves the others to be built)
        steps = [["cmake", "-G", "Unix Makefiles", "-S", folder, "-B", os.path.join(folder, "out")],
                 ["cmake", "--build", os.path.join(folder, "out"), "-j", str(workers(COMPILER_MB)), "--", "-k"]]
        commands = {n: [os.path.join(folder, "out", "bin", n)] for n in names}
    elif language == "rust":
        text = ("[package]\nname = \"recipes\"\nversion = \"0.0.0\"\nedition = \"2021\"\npublish = false\n\n[dependencies]\n"
                "mojolearn = { path = \"%s\" }\n\n[workspace]\n" % os.path.join(ROOT, "rust", "mojolearn"))
        for n in names:
            text += "\n[[bin]]\nname = \"%s\"\npath = \"%s\"\n" % (n, source(n, language))
        write(os.path.join(folder, "Cargo.toml"), text)
        # (the library's directories as the programs' run-time search paths)
        shutil.copyfile(os.path.join(ROOT, "rust", "install_check", "build.rs"), os.path.join(folder, "build.rs"))
        steps = [["cargo", "build", "--keep-going"]]
        commands = {n: [os.path.join(folder, "target", "debug", n)] for n in names}
    elif language == "go":
        adapter = os.path.join(ROOT, "go", "mojolearn")
        write(os.path.join(folder, "go.mod"), "module recipes\n\ngo 1.21\n\nrequire %s v0.0.0\n\nreplace %s => %s\n"
              % (GO_PACKAGE, GO_PACKAGE, adapter))
        for n in names:
            os.makedirs(os.path.join(folder, n), exist_ok=True)
            shutil.copyfile(source(n, language), os.path.join(folder, n, "main.go"))
        # (mojolearn_env.sh names the library to cgo; the package once, then every recipe, go's own workers for both)
        script = '. "$1" && go build "$2" && shift 2 && for n in "$@"; do go build -o "bin/$n" "./$n" & done; wait'
        steps = [["bash", "-c", script, "recipes", os.path.join(adapter, "mojolearn_env.sh"), GO_PACKAGE, *names]]
        commands = {n: [os.path.join(folder, "bin", n)] for n in names}
    log = os.path.join(folder, "build.log")
    with open(log, "w", encoding="utf-8") as f:
        for step in steps:
            try:
                code = subprocess.call(step, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
            except OSError as e:
                code = e
            if code != 0:
                print("BUILD  %-6s %s: %s; see %s" % (language, step[0], code, log), flush=True)
                break
    return commands


def run(command, seconds):
    began = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:       # nothing a recipe writes stays
        try:
            done = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=seconds)
            code, text = done.returncode, done.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            code, text = "over %d s" % seconds, ""
        except OSError as e:
            code, text = "did not start", str(e)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return code, time.monotonic() - began, lines, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--language", default="python", choices=[*LANGUAGES, "all"])
    parser.add_argument("--only", nargs="+", default=None, metavar="NAME")
    parser.add_argument("--with", dest="given", nargs="+", default=[], metavar="NEED")
    parser.add_argument("--timeout", type=int, default=300, help="seconds a recipe may take")
    parser.add_argument("--build-dir", default=None, help="where the compiled languages are built and logs are kept")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()

    known = recipes()
    unknown = sorted(set(options.only or ()) - set(known))
    if unknown:
        parser.error("no such recipe: " + ", ".join(unknown))
    chosen = {n: a for n, a in known.items() if options.only is None or n in options.only}
    if options.list:
        for name, about in chosen.items():
            print("%s\t%s\t%s" % (name, about["title"], ",".join(about["languages"])))
        return 0

    waiting = {n for n, a in chosen.items() if a.get("needs") and a["needs"] not in options.given}
    for name in sorted(waiting):
        print("NEEDS  %s: %s" % (name, chosen[name]["needs"]), flush=True)
    folder = os.path.abspath(options.build_dir or tempfile.mkdtemp(prefix="mojolearn_recipes_"))
    jobs = {}
    for language in LANGUAGES if options.language == "all" else [options.language]:
        names = [n for n, a in chosen.items() if language in a["languages"] and n not in waiting]
        if names:
            jobs.update({(language, n): c for n, c in build(language, names, os.path.join(folder, language)).items()})
    if not jobs:
        print("no recipe to run")
        return 1

    failed, count = 0, workers()
    print("%d recipes, %d workers on %d cores" % (len(jobs), count, cores()), flush=True)
    began, before = time.monotonic(), os.times()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        running = {pool.submit(run, command, options.timeout): key for key, command in jobs.items()}
        for done in concurrent.futures.as_completed(running):
            language, name = running[done]
            code, seconds, lines, text = done.result()
            last = lines[-1][:160] if lines else ""
            if code == 0:
                print("PASS   %-6s %-28s %6.1f s  %s" % (language, name, seconds, last), flush=True)
                continue
            failed += 1
            log = os.path.join(folder, language, name + ".log")
            write(log, text)
            print("FAIL   %-6s %-28s %6.1f s  exit %s: %s; see %s" % (language, name, seconds, code, last, log), flush=True)
    after = os.times()
    used = after.children_user + after.children_system - before.children_user - before.children_system
    print("busy cores: %.1f of %d" % (used / max(time.monotonic() - began, 1e-9), cores()))
    print("%d passed, %d failed, %d waiting" % (len(jobs) - failed, failed, len(waiting)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
