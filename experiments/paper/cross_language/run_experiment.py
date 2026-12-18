#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The paper's cross-language experiment: four estimators through all ten language interfaces of Mojolearn, against one
released native library, with the same input bytes and the same settings; the fitted-state digests and the prediction
bytes compared. It is not a test, a gate, a tier or a release step; nothing imports it and nothing runs it but this
command, on Andrew's express word (experiments/paper/cross_language/README.md).

    MOJOLEARN_PAPER_EXPERIMENT_PERMISSION=express \\
        python3 experiments/paper/cross_language/run_experiment.py --andrew-said-run <YYYY-MM-DD> \\
        --library <the release's CPU library: .../mojolearn/lib/libmojolearn_core.dylib or .so> \\
        [--runtime-lib-dir <dir>] [--python <a Python with numpy>] [--workers 1] [--timeout 1800]

    python3 experiments/paper/cross_language/run_experiment.py --plan [--library <path>]
        prints the 40 combinations and what each would execute; runs nothing and writes nothing

Without both the flag `--andrew-said-run <the date he said it>` and the variable
MOJOLEARN_PAPER_EXPERIMENT_PERMISSION=express it prints one sentence and exits 2 before doing anything.

The 40 combinations are the ten languages (c, cpp, go, rust, julia, python, r, matlab, lean, mojo) times the four
estimators (kmeans, random_forest, gradient_boosting, mlp). Each language has one small program beside this file that
reads the same three input files, makes one estimator with the settings of SETTINGS below (every work-changing
setting and every seed stated), fits it in `identical` mode on the CPU device, predicts, and writes the fitted-state
digest the library returns (mojolearn_member_digest, reached through that language's adapter), the prediction's raw
bytes, its dtype and shape, and the settings text it used. One execution per combination.

EVIDENCE, ONLY IN THE REPOSITORY (Andrew, 2026-12-15): docs/paper/cross_language/ is replaced whole by this tool at the
end of a run: README.md (the header and the result), results.tsv (one row per combination), inputs/ (the three input
files and their SHA256SUMS), logs/ (one small log per combination and one per language build: the last 200 lines). No
dated or sha-named file, no upload, nothing under ~/mojolearn-evidence/. The run writes its evidence into one temporary
directory first (with the builds, the programs' outputs and every other working file); only when the run has finished
is the repository's directory emptied and the new evidence copied in (`replace_evidence`), so a run stopped half way
leaves the repository as it was. The temporary directory is removed at the end, on success and on failure. The
evidence directory is never a path from an argument or the environment: it is this checkout's own
docs/paper/cross_language, checked (`evidence_place`) before the run starts and again before it is emptied.

THE COMPARE is the experiment's one place of judgment (not a product verdict): per estimator, every language's state
digest equal to the reference language's (C; when C did not run, the first language that ran, in the order above, and
the summary names it), and every prediction file byte-identical to the reference's. A language whose adapter hands the values back in a wider type than the library
returned (R holds float32 answers as doubles, 4-byte ints as R integers) is compared by EXACT WIDENING: the
reference's float32 values widened to float64 (an exact operation) against that language's float64 bytes, and the row
says so. A difference is a result, written as such (the language, the estimator, the first differing byte or element);
nothing is retried, rounded or excluded.

PARALLEL PLAN (AGENTS.md hard rules). The units are the ten language builds, then the 40 combinations; each is
independent (its own scratch directory and output files) and they run --workers at a time. The default is ONE worker:
the experiment runs on the laptop, whose one-job rule allows one process at a time (it needs the ten toolchains, which
the laptop has); a machine that allows more gives --workers N. Each language program is serial by nature (one fit and
one prediction over one library load).

Exit status: 0 every combination ran and agreed; 1 a combination failed or differed (the evidence is written either
way); 2 refused (no permission, a date after today, a bad argument, a missing library, an evidence directory that is not this
checkout's own, a temporary directory inside the repository or ~/mojolearn-evidence/); a refusal writes nothing.
"""
import argparse
import concurrent.futures
import ctypes
import datetime
import hashlib
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE_PARTS = ("docs", "paper", "cross_language")
EVIDENCE = ROOT.joinpath(*EVIDENCE_PARTS)
PERMISSION_VAR = "MOJOLEARN_PAPER_EXPERIMENT_PERMISSION"
PERMISSION_WORD = "express"
REFUSAL = ("This paper experiment runs only on Andrew's express word: give --andrew-said-run <the date he said it, "
           "YYYY-MM-DD> and set MOJOLEARN_PAPER_EXPERIMENT_PERMISSION=express; nothing was run and nothing was written.")

LANGUAGES = ("c", "cpp", "go", "rust", "julia", "python", "r", "matlab", "lean", "mojo")
ALGORITHMS = ("kmeans", "random_forest", "gradient_boosting", "mlp")

# The inputs: little-endian float32 X (rows x features, row-major) and int32 class labels 0 / 1, from integer arithmetic
# only (Numerical Recipes' 32-bit LCG; every feature a whole number below 2**12 over 256, exact in float32), so the
# bytes are the same wherever this runs. Small: the whole experiment is minutes on the laptop at one worker.
N_TRAIN, N_TEST, N_FEATURES, N_CLASSES = 192, 64, 8, 2
SEED = 20261215
INPUT_FILES = ("X_train.f32", "y_train.i32", "X_test.f32")

# The settings text each program writes beside its result, the same text in all ten programs (the settings digest is
# its SHA-256; a program whose text differs from this table is a difference in the results). Every work-changing
# setting and every seed is given explicitly; what is left at its default and why: README.md beside this file.
SETTINGS = {
    "kmeans": "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean "
              "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)",
    "random_forest": "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 "
                     "min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 "
                     "bootstrap=True random_state=11 ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | "
                     "fit(X_train, y_train) | predict_proba(X_test)",
    "gradient_boosting": "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 "
                         "border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8 "
                         "leaf_estimation_method=Newton leaf_estimation_iterations=1 grow_policy=SymmetricTree "
                         "boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 "
                         "feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False "
                         "numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)",
    "mlp": "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 "
           "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 "
           "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | "
           "fit(X_train, y_train) | predict_proba(X_test)",
}

# How each language hands the same inputs to the library and what it hands back (the `notes` column of results.tsv; the
# README beside this file says the same per language). Every program reads the same three files; X reaches the library
# as float32 values in row-major order either as the file's own words (no copy) or, where the language holds matrices
# column-major or has no float32, in the language's own form, which the core casts once into the same row-major float32
# (capi/mojolearn_core.h "FLOAT64, INTEGER AND COLUMN-MAJOR X": exact for float32 values). y is the int32 labels handed
# AS GIVEN in every language (MOJOLEARN_CLASSES_GIVEN, or the adapter's call by name, which routes y the same way): the
# core encodes them, so classes_ is int64 [0, 1] in every row.
NOTES = {
    "c": "the reference; X the file's float32 words, row-major; y int32 as given (MOJOLEARN_CLASSES_GIVEN); the "
         "prediction in the dtype mojolearn_member_outputs answers",
    "cpp": "X MatrixView<const float> over the file's words, row-major; y std::vector<int32_t> as given; the prediction "
           "in the method's documented element type",
    "go": "X Matrix[float32] of the file's words, row-major; y Vector([]int32) as given; the prediction in the method's "
          "documented element type",
    "rust": "X MatrixView<f32> over the file's words, row-major; y &[i32] as given; the prediction in the method's "
            "documented element type",
    "julia": "X Matrix{Float32} column-major (the core lays it row-major once, values unchanged); y Vector{Int32} as "
             "given; the prediction written row-major",
    "python": "X numpy float32, C order; y numpy int32 as given; the prediction as the adapter returns it, C order",
    "r": "X R doubles holding the float32 values, column-major (the core narrows them to float32 once, exactly, and "
         "lays them row-major); y R integers (int32) as given; a float answer comes back as R doubles (F64), compared "
         "with the reference by exact widening",
    "matlab": "X single, column-major (the core lays it row-major once); y an int32 column as given; the prediction in "
              "its class, written row-major",
    "lean": "X and y the files' own bytes (NDArray.ofBytes f32 / i32, row-major); the prediction as the adapter "
            "answers it (an integer answer may come as int64: compared by exact widening)",
    "mojo": "X List[Float32] of the file's words, row-major; y List[Int32] as given (MEMBER_CLASSES_GIVEN); the "
            "prediction in the generated method's element type",
}

DTYPE_ITEM = {"F32": 4, "F64": 8, "I32": 4, "I64": 8}
DTYPE_STRUCT = {"F32": "f", "F64": "d", "I32": "i", "I64": "q"}
LOG_TAIL = 200


# ---- the permission (before anything else)


def permitted(args):
    """True only with BOTH the flag (a real calendar date, YYYY-MM-DD, not later than today: the day he said it) and
    the variable set to the word."""
    said = args.andrew_said_run
    if not said or os.environ.get(PERMISSION_VAR) != PERMISSION_WORD:
        return False
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", said) is None:
        return False
    try:
        day = datetime.date.fromisoformat(said)
    except ValueError:
        return False
    return day <= datetime.date.today()


def evidence_place():
    """'' when the evidence directory is this checkout's own docs/paper/cross_language, else why not. The place is
    never taken from an argument or the environment: it is ROOT (the repository this script sits in, found from the
    script's own resolved path) joined with docs/paper/cross_language; ROOT must be a git checkout of this repository
    (its .git and AGENTS.md), and no part of docs/paper/cross_language may be a symbolic link, so the directory the tool
    empties is exactly that one and lies inside the repository."""
    if not (ROOT / ".git").exists() or not (ROOT / "AGENTS.md").is_file():
        return "%s is not a checkout of this repository (no .git and AGENTS.md there)" % ROOT
    for k in range(1, len(EVIDENCE_PARTS) + 1):
        part = ROOT.joinpath(*EVIDENCE_PARTS[:k])
        if part.is_symlink():
            return "%s is a symbolic link" % part
    resolved = EVIDENCE.resolve()
    if resolved != EVIDENCE or resolved.relative_to(ROOT).parts != EVIDENCE_PARTS:
        return "the evidence directory resolves to %s, not %s" % (resolved, EVIDENCE)
    return ""


def scratch_place():
    """'' when the temporary directory lies outside the repository and outside ~/mojolearn-evidence/, else why not
    (the scratch is never written where the evidence rule forbids it)."""
    tmp = Path(tempfile.gettempdir()).resolve()
    for forbidden in (ROOT, Path.home().resolve() / "mojolearn-evidence"):
        if tmp == forbidden or forbidden in tmp.parents:
            return "the temporary directory %s is inside %s (set TMPDIR elsewhere)" % (tmp, forbidden)
    return ""


# ---- the inputs


class Sequence:
    """Numerical Recipes' 32-bit LCG; next_int(lo, hi) a whole number in [lo, hi]."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next_int(self, lo, hi):
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return lo + (self.state >> 8) % (hi - lo + 1)


def input_bytes():
    """{file name: bytes} of the three inputs. Two classes whose centres differ on every feature, with integer noise:
    rows i of class i % 2. Serial by nature: one sequence, each value from the one before."""
    seq = Sequence(SEED)

    def rows(n):
        out = []
        for i in range(n):
            c = i % N_CLASSES
            x = [(((c * 5 + j * 3) % 7) - 3) * 256 + seq.next_int(-384, 384) for j in range(N_FEATURES)]
            out.append((x, c))
        return out

    train, test = rows(N_TRAIN), rows(N_TEST)
    for x, _ in train + test:
        assert all(abs(v) < 2 ** 12 for v in x)

    def f32(rs):
        flat = [v / 256 for x, _ in rs for v in x]
        return struct.pack("<%df" % len(flat), *flat)

    return {"X_train.f32": f32(train), "y_train.i32": struct.pack("<%di" % N_TRAIN, *[c for _, c in train]),
            "X_test.f32": f32(test)}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


# ---- the library


def library_parts(lib, runtime_dir):
    """(directory, link name, runtime directory) of the given library file."""
    m = re.fullmatch(r"lib(.+)\.(so|dylib)", lib.name)
    if m is None:
        raise SystemExit("run_experiment: --library must name a lib<name>.so or lib<name>.dylib file, got %s" % lib)
    return lib.parent, m.group(1), Path(runtime_dir).resolve() if runtime_dir else lib.parent


def library_facts(lib):
    """What the library itself says it is: its C interface version, schema hash and version (the exported C
    functions mojolearn_core_abi_version, _schema_hash, _version), read once in this process."""
    try:
        h = ctypes.CDLL(str(lib))
        h.mojolearn_core_abi_version.restype = ctypes.c_int64
        h.mojolearn_core_schema_hash.restype = ctypes.c_int64
        h.mojolearn_core_version.restype = ctypes.c_int64
        h.mojolearn_core_version.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
        abi = h.mojolearn_core_abi_version()
        schema = h.mojolearn_core_schema_hash()
        buf = ctypes.create_string_buffer(256)
        length = ctypes.c_int64(0)
        rc = h.mojolearn_core_version(buf, 256, ctypes.byref(length))
        version = buf.value.decode("utf-8", "replace") if rc == 0 else "(mojolearn_core_version answered %d)" % rc
        return dict(abi=str(abi), schema_hash=str(schema), version=version)
    except (OSError, AttributeError) as e:
        return dict(abi="(not read: %s)" % e, schema_hash="(not read)", version="(not read)")


# ---- the languages: how each is built once and run once per estimator


class Ctx:
    """Everything a build or a run needs: the paths, the library, the environment the adapters read."""

    def __init__(self, args, scratch, inputs):
        self.scratch = Path(scratch)
        self.inputs = Path(inputs)
        self.lib = Path(args.library).resolve() if args.library else Path("<library>")
        if args.library:
            self.libdir, self.libname, self.rtdir = library_parts(self.lib, args.runtime_lib_dir)
        else:
            self.libdir, self.libname, self.rtdir = Path("<library dir>"), "mojolearn_core", Path("<runtime dir>")
        self.python = args.python
        self.timeout = args.timeout
        self.linux = sys.platform.startswith("linux")
        self.pixi_lib = ROOT / ".pixi/envs/default/lib"
        env = dict(os.environ)
        for k in [k for k in env if k.startswith("MOJOLEARN_")]:
            del env[k]  # (the permission variable and any other MOJOLEARN_ setting stay out of the programs)
        # PYTHONDONTWRITEBYTECODE: the python row imports the checkout's python_capi/, and nothing of a run is written
        # into the repository but the evidence directory (no __pycache__ there)
        env.update(MOJOLEARN_CAPI_DIR=str(ROOT / "src/capi"), MOJOLEARN_LIB_DIR=str(self.libdir),
                   MOJOLEARN_RUNTIME_LIB_DIR=str(self.rtdir), MOJOLEARN_LIB_NAME=self.libname,
                   PYTHONDONTWRITEBYTECODE="1")
        self.env = env
        self.octave = shutil.which("matlab") is None

    def link_flags(self):
        """The C-family linker words: the library, then rpaths to its directory and the runtime's (Linux: DT_RPATH,
        which also serves the library's own dependencies)."""
        return (["-L%s" % self.libdir, "-l%s" % self.libname] + (["-Wl,--disable-new-dtags"] if self.linux else []) +
                ["-Wl,-rpath,%s" % self.libdir, "-Wl,-rpath,%s" % self.rtdir])

    def loader_env(self, extra=()):
        """The environment with the library directories on the loader path (a program that carries no rpath)."""
        var = "LD_LIBRARY_PATH" if self.linux else "DYLD_LIBRARY_PATH"
        parts = [str(self.libdir), str(self.rtdir)] + [str(p) for p in extra]
        old = self.env.get(var)
        return dict(self.env, **{var: os.pathsep.join(parts + ([old] if old else []))})

    def program_args(self, algo, out):
        return [algo, str(self.inputs), str(out), str(N_TRAIN), str(N_TEST), str(N_FEATURES)]


def octave_or_matlab(ctx, code):
    return (["octave", "--no-gui", "--quiet", "--eval", code] if ctx.octave else ["matlab", "-batch", code])


# Per language: build_<lang>(ctx) gives its build steps, each (argv, cwd, env) or a Python callable that prepares files
# in the scratch directory; run_cmd(ctx, lang, algo, out_dir) gives one combination's (argv, cwd, env); version_cmd
# names the toolchain.


def build_c(ctx):
    d = ctx.scratch / "c"
    return [(lambda: d.mkdir(parents=True, exist_ok=True)),
            (["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-I", str(ROOT / "src/capi"), "-o", str(d / "xlang_paper"),
              str(HERE / "c/xlang_paper.c")] + ctx.link_flags() + ["-lm"], ROOT, ctx.env)]


def build_cpp(ctx):
    d = ctx.scratch / "cpp"
    return [(lambda: d.mkdir(parents=True, exist_ok=True)),
            (["c++", "-std=c++17", "-O1", "-Wall", "-I", str(ROOT / "cpp/include"), "-I", str(ROOT / "src/capi"),
              "-o", str(d / "xlang_paper"), str(HERE / "cpp/xlang_paper.cpp")] + (["-pthread"] if ctx.linux else []) +
             ctx.link_flags(), ROOT, ctx.env)]


def build_go(ctx):
    d = ctx.scratch / "go"

    def prepare():
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "go/main.go", d / "main.go")
        mod = "github.com/mojolearn/mojolearn/go/mojolearn"
        (d / "go.mod").write_text("module paper_cross_language\n\ngo 1.21\n\nrequire %s v0.0.0\n\nreplace %s => %s\n"
                                  % (mod, mod, ROOT / "go/mojolearn"))

    # go/mojolearn/mojolearn_env.sh sets CGO_CFLAGS / CGO_LDFLAGS from the MOJOLEARN_* variables; offline: the adapter
    # has no third-party module
    env = dict(ctx.env, GOPROXY="off", GOTOOLCHAIN="local", GOFLAGS="-mod=mod", GOWORK="off")
    return [prepare, (["bash", "-c", '. "%s" && go build -o xlang_paper .' % (ROOT / "go/mojolearn/mojolearn_env.sh")],
                      d, env)]


def build_rust(ctx):
    d = ctx.scratch / "rust"

    def prepare():
        (d / "src").mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "rust/main.rs", d / "src/main.rs")
        (d / "Cargo.toml").write_text('[package]\nname = "xlang_paper"\nversion = "0.1.0"\nedition = "2021"\n'
                                      'publish = false\n\n[dependencies]\nmojolearn = { path = "%s" }\n\n[workspace]\n'
                                      % (ROOT / "rust/mojolearn"))

    return [prepare, (["cargo", "build", "--release", "--offline", "-q"], d,
                      dict(ctx.env, CARGO_TARGET_DIR=str(d / "target")))]


def build_julia(ctx):
    d = ctx.scratch / "julia/env"
    return [(lambda: d.mkdir(parents=True, exist_ok=True)),
            (["julia", "--project=%s" % d, "-e",
              'using Pkg; Pkg.develop(path = ENV["ML_JL"]); Pkg.instantiate(); using Mojolearn'], d,
             dict(ctx.env, ML_JL=str(ROOT / "julia/Mojolearn.jl")))]


def build_python(ctx):
    return []  # the adapter is imported from the checkout's python_capi/ (PYTHONPATH); nothing to build


def build_r(ctx):
    d = ctx.scratch / "r"

    def prepare():
        (d / "lib").mkdir(parents=True, exist_ok=True)
        # a copy: R CMD INSTALL writes its Makevars and objects into the source tree it is given
        shutil.copytree(ROOT / "r/mojolearn", d / "pkg/mojolearn",
                        ignore=shutil.ignore_patterns("*.o", "*.so", "*.dll", "Makevars"))

    return [prepare, (["R", "CMD", "INSTALL", "--no-test-load", "--library=%s" % (d / "lib"), str(d / "pkg/mojolearn")],
                      d, ctx.env)]


def build_matlab(ctx):
    d = ctx.scratch / "matlab"

    def prepare():
        d.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / "matlab/mojolearn", d / "mojolearn")

    return [prepare, (octave_or_matlab(ctx, "addpath('%s'); build_mojolearn" % (d / "mojolearn")), d, ctx.env)]


def build_lean(ctx):
    d = ctx.scratch / "lean"

    def prepare():
        # Lake builds a path dependency inside its own directory: the adapter is required from a COPY of lean/, beside a
        # src/capi link to the checkout's header (its lakefile reads <package>/../src/capi), as tools/ops/install_checks.sh
        (d / "app").mkdir(parents=True, exist_ok=True)
        (d / "dep/src").mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / "lean", d / "dep/lean", ignore=shutil.ignore_patterns(".lake"))
        os.symlink(ROOT / "src/capi", d / "dep/src/capi")
        shutil.copy(HERE / "lean/Main.lean", d / "app/Main.lean")
        shutil.copy(ROOT / "lean/lean-toolchain", d / "app/lean-toolchain")
        (d / "app/lakefile.lean").write_text(
            "import Lake\nopen Lake DSL System\n\npackage xlang_paper where\n  moreLinkArgs := if System.Platform.isOSX "
            "then #[] else #[\"-ldl\", \"-lpthread\"]\n\nrequire mojolearn from \"%s\"\n\n@[default_target]\n"
            "lean_exe xlang_paper where\n  root := `Main\n" % (d / "dep/lean"))

    return [prepare, (["lake", "build", "xlang_paper"], d / "app", ctx.env)]


def build_mojo(ctx):
    d = ctx.scratch / "mojo"
    link = []
    for word in (["-L%s" % ctx.libdir, "-l%s" % ctx.libname] + (["--disable-new-dtags"] if ctx.linux else []) +
                 ["-rpath", str(ctx.libdir), "-rpath", str(ctx.rtdir), "-rpath", str(ctx.pixi_lib)]):
        link += ["-Xlinker", word]
    # src/mojo_api/LINKING.md: the program and the Mojo API compiled, the release's library linked; ONE compiler thread
    # (AGENTS.md "One compiler thread per unit"); --frozen: the checkout's environment as locked
    return [(lambda: d.mkdir(parents=True, exist_ok=True)),
            (["pixi", "run", "--frozen", "mojo", "build", "-j", "1", "-I", str(ROOT / "src"), "-o",
              str(d / "xlang_paper")] + link + [str(HERE / "mojo/xlang_paper.mojo")], ROOT, ctx.env)]


def run_cmd(ctx, lang, algo, out):
    """(argv, cwd, env) of one combination."""
    a = ctx.program_args(algo, out)
    s = ctx.scratch
    if lang in ("c", "cpp", "go"):
        return [str(s / lang / "xlang_paper")] + a, s, ctx.env
    if lang == "rust":
        # a dependent program gets no rpath from the crate (rust/mojolearn/build.rs): the loader path names the library
        return [str(s / "rust/target/release/xlang_paper")] + a, s, ctx.loader_env()
    if lang == "julia":
        return ["julia", "--project=%s" % (s / "julia/env"), str(HERE / "julia/xlang_paper.jl")] + a, s, ctx.env
    if lang == "python":
        old = ctx.env.get("PYTHONPATH")
        path = str(ROOT / "python_capi") + (os.pathsep + old if old else "")
        return [ctx.python, str(HERE / "python/xlang_paper.py")] + a, s, dict(ctx.env, PYTHONPATH=path)
    if lang == "r":
        old = ctx.env.get("R_LIBS")
        libs = str(s / "r/lib") + (os.pathsep + old if old else "")
        return ["Rscript", str(HERE / "r/xlang_paper.R")] + a, s, dict(ctx.env, R_LIBS=libs)
    if lang == "matlab":
        call = "addpath('%s'); addpath('%s'); exit(xlang_paper('%s', '%s', '%s', %d, %d, %d))" % (
            s / "matlab/mojolearn", HERE / "matlab", algo, ctx.inputs, out, N_TRAIN, N_TEST, N_FEATURES)
        return octave_or_matlab(ctx, call), s / "matlab", ctx.env
    if lang == "lean":
        return [str(s / "lean/app/.lake/build/bin/xlang_paper")] + a, s, ctx.env
    if lang == "mojo":
        return [str(s / "mojo/xlang_paper")] + a, s, ctx.loader_env([ctx.pixi_lib])
    raise ValueError(lang)


BUILDS = {"c": build_c, "cpp": build_cpp, "go": build_go, "rust": build_rust, "julia": build_julia,
          "python": build_python, "r": build_r, "matlab": build_matlab, "lean": build_lean, "mojo": build_mojo}


def version_cmd(ctx, lang):
    """(argv, cwd) whose first output line names the interpreter or compiler and its version."""
    return {"c": (["cc", "--version"], ROOT), "cpp": (["c++", "--version"], ROOT), "go": (["go", "version"], ROOT),
            "rust": (["rustc", "--version"], ROOT), "julia": (["julia", "--version"], ROOT),
            "python": ([ctx.python, "--version"], ROOT), "r": (["R", "--version"], ROOT),
            "matlab": ((["octave", "--version"] if ctx.octave else ["matlab", "-batch", "disp(version)"]), ROOT),
            # (from lean/, whose lean-toolchain pins the toolchain the program is built with, so elan names that one)
            "lean": ((["lean", "--version"] if shutil.which("lean") else ["lake", "--version"]), ROOT / "lean"),
            "mojo": (["pixi", "run", "--frozen", "mojo", "--version"], ROOT)}[lang]


def first_line(argv, cwd, env):
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "(not found: %s)" % e
    text = (p.stdout or p.stderr or "").strip().splitlines()
    return text[0].strip() if text else "(no output, rc %d)" % p.returncode


def toolchain(ctx, lang):
    argv, cwd = version_cmd(ctx, lang)
    name = first_line(argv, cwd, ctx.env)
    if lang == "matlab" and ctx.octave:
        name = "GNU Octave (MATLAB is not installed here): " + name
    return name.replace("\t", " ")


# ---- running


def tail(text, n=LOG_TAIL):
    lines = text.splitlines()
    return "\n".join((["(... %d earlier lines not kept)" % (len(lines) - n)] if len(lines) > n else []) + lines[-n:])


def execute(argv, cwd, env, timeout):
    """(rc, seconds, output) of one process; a timeout is rc 124 and says so."""
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, errors="replace", timeout=timeout,
                           stdin=subprocess.DEVNULL)
        return p.returncode, time.monotonic() - t0, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        return 124, time.monotonic() - t0, out + "\n(stopped at the %d s deadline)" % timeout
    except OSError as e:
        return 127, time.monotonic() - t0, "could not start %s: %s" % (argv[0], e)


def build_language(ctx, lang, logs):
    """Builds one language once; (ok, why). Its log is logs/<lang>-build.log (the last lines of every step)."""
    parts = []
    for step in BUILDS[lang](ctx):
        if callable(step):
            try:
                step()
            except OSError as e:
                parts.append("prepare failed: %s" % e)
                (logs / ("%s-build.log" % lang)).write_text("\n".join(parts) + "\n")
                return False, "prepare failed: %s" % e
            continue
        argv, cwd, env = step
        rc, secs, out = execute(argv, cwd, env, ctx.timeout)
        parts.append("$ %s\n(cwd %s; rc %d; %.1f s)\n%s" % (" ".join(argv), cwd, rc, secs, tail(out)))
        if rc != 0:
            (logs / ("%s-build.log" % lang)).write_text("\n\n".join(parts) + "\n")
            return False, "build failed (rc %d): logs/%s-build.log" % (rc, lang)
    (logs / ("%s-build.log" % lang)).write_text(("\n\n".join(parts) if parts else "nothing to build") + "\n")
    return True, ""


def read_result(out, algo):
    """What one program wrote: dict(state, pred, dtype, shape, settings) or the reason it is incomplete."""
    files = {k: out / ("%s.%s" % (algo, k)) for k in ("state", "pred", "meta", "settings")}
    missing = [k for k, p in files.items() if not p.is_file()]
    if missing:
        return None, "wrote no %s file" % ", ".join(missing)
    meta = dict(line.split("=", 1) for line in files["meta"].read_text().split() if "=" in line)
    r = dict(state=files["state"].read_text().strip(), pred=files["pred"].read_bytes(), dtype=meta.get("dtype", "?"),
             shape=meta.get("shape", "?"), settings=files["settings"].read_text().strip())
    if not re.fullmatch(r"[0-9a-f]{64}", r["state"]):
        return None, "its state digest is not 64 lowercase hex digits: %r" % r["state"][:80]
    if r["dtype"] not in DTYPE_ITEM:
        return None, "its prediction dtype %r is none of %s" % (r["dtype"], ", ".join(DTYPE_ITEM))
    if len(r["pred"]) % DTYPE_ITEM[r["dtype"]] != 0:
        return None, "its prediction is %d bytes, not whole %s elements" % (len(r["pred"]), r["dtype"])
    return r, ""


def run_one(ctx, lang, algo, logs, built):
    """One combination: its row (without the compare's outcome)."""
    row = dict(language=lang, algorithm=algo, settings_sha256="", state="", pred_sha256="", dtype="", shape="",
               seconds="", status="", result=None)
    ok, why = built[lang]
    log = logs / ("%s-%s.log" % (lang, algo))
    if not ok:
        row["status"] = "not run: " + why
        log.write_text("not run: %s\n" % why)
        return row
    out = ctx.scratch / "out" / lang
    out.mkdir(parents=True, exist_ok=True)
    argv, cwd, env = run_cmd(ctx, lang, algo, out)
    rc, secs, text = execute(argv, cwd, env, ctx.timeout)
    row["seconds"] = "%.2f" % secs
    log.write_text("$ %s\n(cwd %s; rc %d; %.2f s)\n%s\n" % (" ".join(argv), cwd, rc, secs, tail(text)))
    if rc != 0:
        err = [line for line in text.splitlines() if "XLANG_PAPER error" in line]
        row["status"] = "failed (rc %d): %s" % (rc, (err[0] if err else "logs/%s-%s.log" % (lang, algo))[:300])
        return row
    r, why = read_result(out, algo)
    if r is None:
        row["status"] = "failed: the program exited 0 but " + why
        return row
    row.update(settings_sha256=sha256_bytes(r["settings"].encode()), state=r["state"],
               pred_sha256=sha256_bytes(r["pred"]), dtype=r["dtype"], shape=r["shape"], status="ran", result=r)
    return row


# ---- the compare (the experiment's one place of judgment)


def values_of(r):
    n = len(r["pred"]) // DTYPE_ITEM[r["dtype"]]
    return struct.unpack("<%d%s" % (n, DTYPE_STRUCT[r["dtype"]]), r["pred"])


def first_byte_difference(a, b):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def compare_prediction(ref, r):
    """'' when the prediction is the reference's, else the difference in words. Same dtype: the bytes. The same kind at
    another width (F64 against F32, I64 against I32): the narrower one's values widened exactly, element by element,
    and compared as the wider type's bits (the row says so; nothing is narrowed or rounded). Anything else: a
    difference."""
    if r["dtype"] == ref["dtype"]:
        at = first_byte_difference(ref["pred"], r["pred"])
        if at is None:
            return ""
        return "prediction differs at byte %d of %d (reference %d bytes)" % (at, len(r["pred"]), len(ref["pred"]))
    if ref["dtype"][0] == r["dtype"][0]:
        a, b = values_of(ref), values_of(r)
        if len(a) != len(b):
            return "prediction has %d elements, the reference %d" % (len(b), len(a))
        wide = "<d" if r["dtype"][0] == "F" else "<q"
        for i, (x, y) in enumerate(zip(a, b)):
            # exact widening: a float32 unpacked by struct is its exact float64 (an int32 its exact int64); compared as
            # the wider type's BITS, so -0.0 and NaN payloads are told apart too
            if struct.pack(wide, x) != struct.pack(wide, y):
                return "prediction differs at element %d (%s %r against the reference's %s %r)" % (
                    i, r["dtype"], y, ref["dtype"], x)
        return "SAME_WIDENED"
    return "prediction is %s, the reference %s: not comparable without a conversion" % (r["dtype"], ref["dtype"])


def judge(rows):
    """Sets each row's outcome; returns {algorithm: summary line}."""
    summary = {}
    for algo in ALGORITHMS:
        group = [r for r in rows if r["algorithm"] == algo]
        ran = [r for r in group if r["status"] == "ran"]
        # the reference is C's row; only when C did not run, the first language that ran (LANGUAGES' order), and the
        # summary says so
        ref = next((r for r in ran if r["language"] == "c"), ran[0] if ran else None)
        named = "" if ref is None or ref["language"] == "c" else (
            " (C did not run: the reference is %s, the first language that ran)" % ref["language"])
        diffs = []
        for r in group:
            if r["status"] != "ran":
                r["outcome"] = r["status"]
                diffs.append("%s %s" % (r["language"], r["status"]))
                continue
            why = []
            if r["result"]["settings"] != SETTINGS[algo]:
                why.append("its settings text is not the table's (settings digest %s)" % r["settings_sha256"][:12])
            if r["state"] != ref["state"]:
                why.append("state digest %s, the reference (%s) %s" % (r["state"][:16], ref["language"],
                                                                       ref["state"][:16]))
            p = compare_prediction(ref["result"], r["result"])
            widened = p == "SAME_WIDENED"
            if p and not widened:
                why.append(p)
            if why:
                r["outcome"] = "DIFFERS: " + "; ".join(why)
                diffs.append("%s: %s" % (r["language"], "; ".join(why)))
            elif r is ref:
                r["outcome"] = "same (the reference)"
            elif widened:
                r["outcome"] = "same (state digest equal; prediction values equal by exact widening: this " \
                               "language's %s against the reference's %s)" % (r["dtype"], ref["dtype"])
            else:
                r["outcome"] = "same"
        if ref is None:
            summary[algo] = "no language ran"
        elif diffs:
            summary[algo] = "DIFFERENCES%s: %s" % (named, " | ".join(diffs))
        else:
            summary[algo] = "all %d languages the same: state digest %s, prediction sha256 %s (%s, shape %s)" % (
                len(group), ref["state"], ref["pred_sha256"], ref["dtype"], ref["shape"])
    return summary


# ---- the evidence (only in the repository, overwritten whole)


def machine():
    cpu = platform.processor() or "?"
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=30).stdout.strip() or cpu
        elif Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "%s; %s; %d cores" % (cpu, platform.platform(), os.cpu_count() or 0)


def commit():
    """The checkout's commit, read before the run writes anything; "with uncommitted changes" when a tracked file
    other than the evidence directory's own differs from it (the previous run's evidence is not the code that ran)."""
    p = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    sha = p.stdout.strip() or "(not a git checkout)"
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no", "--", ".",
                            ":(exclude)" + "/".join(EVIDENCE_PARTS)], capture_output=True, text=True).stdout.strip()
    return sha + (" (with uncommitted changes to tracked files)" if dirty else "")


def write_evidence(stage, args, ctx, facts, versions, rows, summary, inputs, started, sha):
    """README.md and results.tsv into the run's staged evidence directory `stage` (the repository's is replaced by it
    only at the end: `replace_evidence`)."""
    cols = ["language", "toolchain", "algorithm", "settings_sha256", "state_digest", "prediction_sha256", "dtype",
            "shape", "seconds", "outcome", "notes"]
    with open(stage / "results.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            vals = [r["language"], versions[r["language"]], r["algorithm"], r["settings_sha256"], r["state"],
                    r["pred_sha256"], r["dtype"], r["shape"], r["seconds"], r["outcome"], NOTES[r["language"]]]
            f.write("\t".join(str(v).replace("\t", " ").replace("\n", " ") for v in vals) + "\n")
    lines = [
        "# The cross-language experiment of the paper",
        "",
        "Written by `experiments/paper/cross_language/run_experiment.py` and overwritten whole each time it is run; "
        "do not edit. What it is and how it is ordered: `experiments/paper/cross_language/README.md`.",
        "",
        "The run was ordered by Andrew on %s; it started %s UTC." % (args.andrew_said_run, started),
        "",
        "- commit: %s" % sha,
        "- library: `%s`, sha256 %s; version %s; schema hash %s; C interface version %s (as the library reports "
        "them)" % (ctx.lib.name, sha256_file(ctx.lib), facts["version"], facts["schema_hash"], facts["abi"]),
        "- machine: %s; workers %d" % (machine(), args.workers),
        "- device and mode: the CPU device, `identical` mode (every program sets device=cpu and numeric_mode=identical)",
        "- inputs (`inputs/`, written by the tool from seed %d): %s" % (SEED, "; ".join(
            "%s sha256 %s" % (n, sha256_bytes(b)) for n, b in inputs.items())),
        "- shapes: X_train %d x %d float32, y_train %d int32 labels (0 and 1), X_test %d x %d float32, row-major, "
        "little-endian" % (N_TRAIN, N_FEATURES, N_TRAIN, N_TEST, N_FEATURES),
        "- the compare: per estimator, each language's state digest and prediction bytes against C's (the reference); "
        "a language that holds an answer in a wider type than the library wrote (R's doubles) is compared by exact "
        "widening and its row says so; nothing is retried, rounded or excluded",
        "",
        "## Result per estimator",
        "",
    ]
    for algo in ALGORITHMS:
        lines.append("- %s: %s" % (algo, summary[algo]))
    lines += ["", "## Settings", ""]
    for algo in ALGORITHMS:
        lines.append("- %s (settings sha256 %s): `%s`" % (algo, sha256_bytes(SETTINGS[algo].encode()), SETTINGS[algo]))
    lines += ["", "## Toolchains, and how each language hands over the inputs", ""]
    for lang in LANGUAGES:
        lines.append("- %s: %s. %s." % (lang, versions[lang], NOTES[lang]))
    lines += ["", "Every combination: `results.tsv` (one row each); its log: `logs/<language>-<estimator>.log`; each "
              "language's build: `logs/<language>-build.log`. The logs name the run's temporary directory, removed "
              "after the run; the programs read the files that are in `inputs/` (the same bytes: `inputs/SHA256SUMS`).",
              ""]
    (stage / "README.md").write_text("\n".join(lines))


def replace_evidence(stage):
    """The repository's evidence directory replaced whole by the finished run's staged one: the place checked again
    (`evidence_place`), emptied, and the new files copied in. The only place the tool deletes or writes anything in
    the repository."""
    why = evidence_place()
    if why:
        raise SystemExit("run_experiment: %s; the evidence was not written (it is in no other place)" % why)
    if EVIDENCE.exists():
        shutil.rmtree(EVIDENCE)
    shutil.copytree(stage, EVIDENCE)


# ---- the plan, and main


def plan(ctx):
    print("PLAN the paper's cross-language experiment: %d languages x %d estimators = %d combinations; one execution "
          "each; nothing is run and nothing is written by --plan" % (len(LANGUAGES), len(ALGORITHMS),
                                                                     len(LANGUAGES) * len(ALGORITHMS)))
    for lang in LANGUAGES:
        for step in BUILDS[lang](ctx):
            if not callable(step):
                print("PLAN build %s: %s" % (lang, " ".join(step[0])))
    n = 0
    for lang in LANGUAGES:
        for algo in ALGORITHMS:
            n += 1
            argv, _, _ = run_cmd(ctx, lang, algo, ctx.scratch / "out" / lang)
            print("PLAN %d/%d %s %s: %s" % (n, len(LANGUAGES) * len(ALGORITHMS), lang, algo, " ".join(argv)))
    print("PLAN the evidence would replace %s whole at the end of the run" % EVIDENCE.relative_to(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--andrew-said-run", metavar="YYYY-MM-DD", help="the date Andrew said to run it")
    ap.add_argument("--plan", action="store_true", help="print the 40 combinations and their commands; run nothing")
    ap.add_argument("--library", help="the release's CPU core library file (lib<name>.so or .dylib)")
    ap.add_argument("--runtime-lib-dir", help="the Mojo runtime libraries' directory (default: the library's own)")
    ap.add_argument("--python", default=sys.executable, help="the Python of the python row (needs numpy)")
    ap.add_argument("--workers", type=int, default=1, help="units at once (default 1: the laptop's one-job rule)")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per build step and per combination")
    args = ap.parse_args(argv)

    if args.plan:
        plan(Ctx(args, Path("<scratch>"), Path("<scratch>/evidence/inputs")))
        return 0
    if not permitted(args):
        print(REFUSAL)
        return 2
    if not args.library or not Path(args.library).is_file() or not re.fullmatch(r"lib.+\.(so|dylib)",
                                                                                  Path(args.library).name):
        print("run_experiment: --library must name the release's CPU core library file (lib<name>.so or "
              "lib<name>.dylib); nothing was run.")
        return 2
    if sys.byteorder != "little":
        print("run_experiment: the programs read and write little-endian bytes as they are; this host is big-endian.")
        return 2
    if args.workers < 1:
        print("run_experiment: --workers must be at least 1")
        return 2
    why = evidence_place() or scratch_place()
    if why:
        print("run_experiment: %s; nothing was run." % why)
        return 2

    started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    sha = commit()  # before anything is written
    scratch = Path(tempfile.mkdtemp(prefix="mojolearn-paper-xlang-"))
    try:
        # the evidence is staged in the temporary directory (the inputs first: the programs read them from there) and
        # replaces the repository's directory whole only when the run has finished (replace_evidence)
        stage = scratch / "evidence"
        (stage / "inputs").mkdir(parents=True)
        (stage / "logs").mkdir()
        inputs = input_bytes()
        for name, data in inputs.items():
            (stage / "inputs" / name).write_bytes(data)
        (stage / "inputs/SHA256SUMS").write_text("".join("%s  %s\n" % (sha256_bytes(b), n)
                                                         for n, b in inputs.items()))
        ctx = Ctx(args, scratch, stage / "inputs")
        facts = library_facts(ctx.lib)
        logs = stage / "logs"
        versions = {lang: toolchain(ctx, lang) for lang in LANGUAGES}
        print("XLANG_PAPER library %s version %s schema %s; %d workers" % (ctx.lib, facts["version"],
                                                                           facts["schema_hash"], args.workers))
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            built = dict(zip(LANGUAGES, pool.map(lambda lang: build_language(ctx, lang, logs), LANGUAGES)))
            for lang in LANGUAGES:
                print("XLANG_PAPER build %s: %s" % (lang, "ok" if built[lang][0] else built[lang][1]))
            combos = [(lang, algo) for lang in LANGUAGES for algo in ALGORITHMS]
            rows = list(pool.map(lambda la: run_one(ctx, la[0], la[1], logs, built), combos))
        summary = judge(rows)
        write_evidence(stage, args, ctx, facts, versions, rows, summary, inputs, started, sha)
        replace_evidence(stage)
        for r in rows:
            print("XLANG_PAPER %s %s: %s" % (r["language"], r["algorithm"], r["outcome"]))
        for algo in ALGORITHMS:
            print("XLANG_PAPER %s: %s" % (algo, summary[algo]))
        print("XLANG_PAPER evidence: %s" % EVIDENCE.relative_to(ROOT))
        clean = all(r["outcome"].startswith("same") for r in rows)
        return 0 if clean else 1
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
