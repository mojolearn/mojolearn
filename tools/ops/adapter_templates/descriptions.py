# SPDX-License-Identifier: Apache-2.0
"""Package copy. Edit the shared copy and interfaces here, then run
python3 tools/ops/gen_adapters.py --lang descriptions. The paper citation has its own title.
"""
import json
import re
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import macos_floor  # tools/ops, on the path of every importer of this package: the Metal library's minimum macOS

LANG = "descriptions"
REPO = Path(__file__).resolve().parents[3]
TITLE = "Bitwise-Identical Machine Learning Across GPU and CPU Vendors"
SCIENCE = (
    "Mojolearn also supports cross-vendor bitwise-identical scientific algorithms for linear algebra, "
    "optimization, statistics, signal processing, differential equations and more."
)
BODY = (
    "By default, Mojolearn produces bitwise-identical training and inference results across Apple M-series, "
    "NVIDIA and AMD GPUs and Arm and x86-64 CPUs. This goes beyond same-device determinism. Two GPUs can each "
    "produce repeatable results and still disagree with each other."
)
ALGORITHMS = (
    "Mojolearn offers over 100 machine learning algorithms, including neural networks, classification, regression, "
    "clustering, gradient boosting, time series analysis and statistical methods"
)
# Median time per tree on epsilon, 400,000 rows by 2,000 features, 128 bins
# (MLSys results/epsilon-m4-2026-08-21.json). This is independent of the mode description.
BENCHMARK = (
    "Mojolearn puts laptop and desktop GPUs to work on classical machine learning. In a benchmark on an M4 "
    "MacBook, Mojolearn trained gradient-boosted decision trees over 3× as fast per tree as CatBoost running "
    "on the CPU."
)
FAST = (
    "Mojolearn also offers a fast mode for faster training and inference without guaranteeing bitwise "
    "identity across devices."
)
PYTHON_INTERFACE = " through a scikit-learn-style API."
NO_PYTHON = "No Python installation is required."
INTERFACES = {
    "R": "Use S3 methods and integrate with tidymodels through a parsnip engine.",
    "Julia": "Train models and make predictions directly with Julia arrays using fit! and predict. "
             "Julia's package manager, Pkg, installs the native library as an artifact.",
    "Rust": "Train and deploy models through typed Rust interfaces to the compiled Mojo library.",
    "Rust (sys)": "Call the Mojolearn C API from Rust through raw bindings to the compiled Mojo library.",
    "Go": "Train and deploy models directly from Go applications through cgo.",
    "C": "Access training and inference through a shared library and public C headers.",
    "C++": "Integrate machine learning into C++17 applications through a header-only interface with CMake support.",
    "MATLAB and GNU Octave": "Train and evaluate models in MATLAB and GNU Octave through the MEX interface.",
    "Lean 4": "Access machine learning algorithms directly from Lean 4 projects using Lake.",
    "Mojo": "Import precompiled estimators and functions directly into Mojo programs with mojo_api.",
}
DEPLOY_TARGETS = {
    "Python": "Rust, Go or C++", "Rust": "Rust", "Rust (sys)": "Rust", "Go": "Go", "C++": "C++", "C": "C",
}
DEPLOY = (
    "Develop and test a model in Python on a laptop and deploy it in {target} on an NVIDIA or AMD GPU. "
    "Using the same machine learning implementation across languages and hardware helps reduce training-serving skew."
)
GUIDES = {
    "python_capi/README.md": "Python",
    "r/README.md": "R",
    "julia/Mojolearn.jl/README.md": "Julia",
    "rust/README.md": "Rust",
    "rust/mojolearn/README.md": "Rust",
    "rust/mojolearn-sys/README.md": "Rust (sys)",
    "go/mojolearn/README.md": "Go",
    "src/capi/README.md": "C",
    "cpp/README.md": "C++",
    "matlab/README.md": "MATLAB and GNU Octave",
    "lean/README.md": "Lean 4",
    "src/mojo_api/LINKING.md": "Mojo",
}
# THE METAL LIBRARY'S MINIMUM MACOS in each language's guide, one paragraph: the number is the build's
# (tools/ops/macos_floor.py METAL_MINIMUM_MACOS), the rule is the library choice's (adapters/select/mojolearn_select.c).
# {path: (is the library linked when a program is built, how the fall-back is said, what naming a Metal library that
# cannot run does)}
NAMED = "a Metal library named in `MOJOLEARN_LIB_NAME` that cannot run "
MAC = {
    "python_capi/README.md": (False, "one Python `RuntimeWarning` says why", NAMED + "is an error at import"),
    "r/README.md": (False, "one startup message says why (`mojolearn_column()` says which library runs)",
                    "when `MOJOLEARN_LIB_NAME` names a Metal library that cannot run, no library is loaded and "
                    "`mojolearn_library()` gives the reason"),
    "julia/Mojolearn.jl/README.md": (False, "one warning says why", NAMED + "is an error when the package loads"),
    "matlab/README.md": (False, "one MATLAB warning says why (`mojolearn.Model.column()` says which library runs)",
                         "a Metal library you name, with `mojolearn.Model.use('metal', 'identical')` or "
                         "`MOJOLEARN_LIB_NAME`, that cannot run is an error"),
    "lean/README.md": (False, "one message on standard error says why", NAMED + "is an error"),
    "rust/mojolearn/README.md": (True, "a cargo warning says why", NAMED + "stops the build with the reason"),
    "rust/mojolearn-sys/README.md": (True, "a cargo warning says why", NAMED + "stops the build with the reason"),
    "go/mojolearn/README.md": (True, "the environment script prints one message saying why", NAMED + "is an error"),
    "cpp/README.md": (True, "a CMake warning says why", NAMED + "stops the configure step"),
    "src/mojo_api/LINKING.md": (True, "`mojolearn_select` says why on standard error", NAMED + "is an error"),
    "src/capi/README.md": (True, "`mojolearn_select` says why on standard error", NAMED + "is an error"),
}
MAC_LINKED = (
    " A program linked with the Metal library asks again where it runs: on a Mac that cannot run it, the program uses "
    "the CPU library installed beside it and prints one message on standard error."
)
MAC_BEGIN = "<!-- generated macOS minimum (tools/ops/gen_adapters.py --lang descriptions) -->"
MAC_END = "<!-- end generated macOS minimum -->"
BEGIN = "<!-- generated by tools/ops/gen_adapters.py --lang descriptions -->"
END = "<!-- end generated introduction -->"


def paragraphs(language, *, guide=False):
    yield BODY
    if language == "Python":
        yield ALGORITHMS + PYTHON_INTERFACE
    else:
        yield f"{ALGORITHMS}. {INTERFACES[language]} {NO_PYTHON}"
    # Python uses the guide itself as its long description.
    if guide or language == "Python":
        yield SCIENCE
    yield BENCHMARK
    yield FAST
    if language in DEPLOY_TARGETS:
        yield DEPLOY.format(target=DEPLOY_TARGETS[language])


def paragraph(language):
    """Registry fields and source comments use one paragraph."""
    return " ".join(paragraphs(language))


def guide_title():
    return TITLE.replace("Machine Learning", "Machine Learning and Scientific Computation")


def introduction(language):
    body = "\n\n".join(textwrap.fill(part, 110, break_on_hyphens=False) for part in paragraphs(language, guide=True))
    return "**" + guide_title() + "**\n\n" + body


def mac_minimum(path):
    """The guide PATH's paragraph on Apple GPUs and the macOS version (MAC); the main README's names the wheels."""
    needs = "macOS " + macos_floor.minimum_words() + " or later"
    if path == "README.md":
        words = (f"macOS arm64 wheels include Apple Metal support and need {needs}. Where Metal cannot run, Mojolearn "
                 "uses the CPU library and says why in one message.")
    else:
        linked, said, named = MAC[path]
        words = (f"On a Mac, the Metal library needs {needs}. On an older macOS, or when Metal cannot run a kernel, the "
                 f"CPU library is {'linked' if linked else 'used'} and {said}; {named}.{MAC_LINKED if linked else ''}")
    return textwrap.fill(words, 110, break_on_hyphens=False)


def replace_marked(path, text, begin, end, value):
    """TEXT with what stands between the marks BEGIN and END, there exactly once, replaced by VALUE."""
    if text.count(begin) != 1 or text.count(end) != 1:
        raise ValueError(f"{path} needs one text marked {begin}")
    return replace(text, re.escape(begin) + r"\n[\s\S]*?\n" + re.escape(end), begin + "\n" + value + "\n" + end)


def replace(text, pattern, value):
    result, count = re.subn(pattern, lambda _: value, text, flags=re.M)
    if count != 1:
        raise ValueError(f"Expected one package description for {pattern!r}, found {count}")
    return result


def sentence_title():
    return " ".join(word if word.isupper() else word.lower() for word in TITLE.split())


def fields(path, text):
    if path in GUIDES or path == "README.md":
        block = "**" + guide_title() + "**" if path == "README.md" else introduction(GUIDES[path])
        text = replace_marked(path, text, BEGIN, END, block)
        if path in MAC or path == "README.md":
            text = replace_marked(path, text, MAC_BEGIN, MAC_END, mac_minimum(path))
        return text
    if path == "packaging/homebrew/mojolearn.rb.in":
        title = sentence_title()
        return replace(text, r'^  desc .*$', "  desc " + json.dumps(title[0].upper() + title[1:]))
    if path == "go/mojolearn/doc.go":
        summary = "Package mojolearn provides " + sentence_title() + "."
        body = textwrap.fill(paragraph("Go"), 105, initial_indent="// ", subsequent_indent="// ", break_on_hyphens=False)
        return replace(text, r"^// Package mojolearn [\s\S]*?(?=^// # Installing)",
                       f"// {summary}\n//\n{body}\n//\n")
    if path == "julia/Mojolearn.jl/src/Mojolearn.jl":
        return replace(text, r"(?<=    Mojolearn\n\n)[\s\S]*?(?=\n\n    KMeans\()",
                       TITLE + "\n\n" + textwrap.fill(paragraph("Julia"), 110, break_on_hyphens=False))
    if path == "r/mojolearn/DESCRIPTION":
        text = replace(text, "^Title: .*$", "Title: " + TITLE)
        body = re.sub(r"\b(Mojolearn|tidymodels|parsnip|Python|CatBoost)\b", r"'\1'", paragraph("R"))
        return replace(text, r"^Description: [\s\S]*?(?=^    Install the library separately)", textwrap.fill(
            body, 80, initial_indent="Description: ", subsequent_indent="    ", break_on_hyphens=False) + "\n")
    if path == "matlab/package_toolbox.m":
        text = replace(text, r"(?<=Linux x86-64 and macOS )[0-9.]+(?= or later on Apple silicon)",
                       macos_floor.minimum_words())
        text = replace(text, "^opts.Summary = .*;$", "opts.Summary = '" + TITLE.replace("'", "''") + "';")
        body = paragraph("MATLAB and GNU Octave").replace("'", "''").replace("%", "%%")
        lines = textwrap.wrap(body, 96, break_on_hyphens=False)
        return replace(text, r"^opts.Description = sprintf\(\[[\s\S]*?(?=    'This toolbox carries)",
                       "opts.Description = sprintf([" + "".join("'" + line + " ' ...\n    " for line in lines).rstrip(" "))
    title = TITLE
    if path == "rust/mojolearn-sys/Cargo.toml":
        title = "Raw C bindings for " + sentence_title()
    return replace(text, r'^description = ".*"$', "description = " + json.dumps(title, ensure_ascii=False))


def render(manifest=None, conformance=None, repo=REPO):
    paths = [*GUIDES, "README.md", "packaging/homebrew/mojolearn.rb.in", "go/mojolearn/doc.go",
             "julia/Mojolearn.jl/src/Mojolearn.jl", "r/mojolearn/DESCRIPTION", "matlab/package_toolbox.m",
             "rust/mojolearn/Cargo.toml", "rust/mojolearn-sys/Cargo.toml", "python_capi/pyproject.toml",
             "julia/Mojolearn.jl/Project.toml"]

    def read_fields(path):
        return path, fields(path, (repo / path).read_text())

    with ThreadPoolExecutor(max_workers=len(paths)) as pool:
        return dict(pool.map(read_fields, paths))
