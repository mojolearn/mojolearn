# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_versions.py: every place that states the package version against capi/VERSION.txt, on a fixture tree
shaped like the repository's files (lane leftovers-tools audit, 2026-12-09), and the repository itself."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ops"))
import check_versions as CV  # noqa: E402

#: each place's text in the form its file has it, with {v} for the version (repository-relative: the sources are
#: under src/ since 2026-12-09; the version file is src/capi/VERSION.txt, named capi/VERSION.txt in messages)
FORMS = {
    "src/capi/mojolearn_api.json": '{{\n  "schema": "x",\n  "package_version": "{v}",\n  "functions": []\n}}\n',
    "src/core/package_version.mojo": '# GENERATED\ncomptime PACKAGE_VERSION: StaticString = "{v}"\n',
    "python_capi/mojolearn_capi/_generated_constants.py": "# GENERATED\n__version__ = '{v}'\n",
    "src/mojo_api/estimators_generated.mojo": 'comptime MOJO_API_PACKAGE_VERSION = "{v}"\n',
    "rust/mojolearn/src/estimators.rs": 'pub const PACKAGE_VERSION: &str = "{v}";\n',
    "go/mojolearn/estimators_generated.go": 'const PackageVersion = "{v}"\n',
    "julia/Mojolearn.jl/src/constants_generated.jl": 'const _PACKAGE_VERSION = "{v}"\n',
    "cpp/include/mojolearn/estimators.hpp": 'inline constexpr std::string_view package_version = "{v}";\n',
    "r/mojolearn/R/estimators_generated.R": '.ml_package_version <- "{v}"\n',
    "lean/Mojolearn/Generated/Constants.lean": 'def packageVersion : String := "{v}"\n',
    "matlab/mojolearn/+mojolearn/+internal/ml_generated.m": "c.package_version = '{v}';\n",
    "rust/Cargo.toml": '[workspace]\nmembers = ["a"]\n\n[workspace.package]\n# the version (no bracket here)\n'
                       'version = "{v}"\nedition = "2021"\n',
    "rust/mojolearn/Cargo.toml": '[package]\nversion.workspace = true\n\n[dependencies]\n'
                                 'mojolearn-sys = {{ path = "../mojolearn-sys", version = "={v}" }}\n',
    "julia/Mojolearn.jl/Project.toml": 'name = "Mojolearn"\nversion = "{v}"\n\n[compat]\njulia = "1.9"\n',
    "r/mojolearn/DESCRIPTION": "Package: mojolearn\nVersion: {v}\nTitle: x\n",
    "cpp/CMakeLists.txt": 'cmake_minimum_required(VERSION 3.20)\nproject(mojolearn_cpp\n        VERSION {v}\n'
                          '        LANGUAGES CXX)\n',
}


def tree(root, version="0.9.2", **override):
    (root / "src" / "capi").mkdir(parents=True, exist_ok=True)
    (root / "src" / "capi" / "VERSION.txt").write_text(version + "\n")
    for path, form in FORMS.items():
        f = root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(form.format(v=override.get(path, version)))
    return root


def test_every_place_is_read_and_agreeing_passes(tmp_path):
    assert {p for p, _, _ in CV.PLACES} == set(FORMS)
    tree(tmp_path)
    assert CV.problems(tmp_path) == []
    assert CV.main(["--root", str(tmp_path)]) == 0


def test_each_differing_place_is_named(tmp_path):
    for path in FORMS:
        root = tree(tmp_path / path.replace("/", "_"), **{path: "0.9.1"})
        bad = CV.problems(root)
        assert len(bad) == 1 and bad[0].startswith("VERSION %s says 0.9.1, src/capi/VERSION.txt 0.9.2" % path), (path, bad)
    root = tree(tmp_path / "missing")
    (root / "r" / "mojolearn" / "DESCRIPTION").unlink()
    assert CV.problems(root) == ["VERSION r/mojolearn/DESCRIPTION is missing (hand place)"]
    assert CV.main(["--root", str(root)]) == 1


def test_write_sets_the_hand_places_only(tmp_path):
    hand = [p for p, _, kind in CV.PLACES if kind == "hand"]
    root = tree(tmp_path, **{p: "0.9.1" for p in hand}, **{"go/mojolearn/estimators_generated.go": "0.9.1"})
    assert sorted(CV.write(root)) == sorted(hand)
    # the generated place is the generators' to fix: still named
    assert [b.split()[1] for b in CV.problems(root)] == ["go/mojolearn/estimators_generated.go"]
    assert (root / "cpp" / "CMakeLists.txt").read_text().startswith("cmake_minimum_required(VERSION 3.20)")


def test_the_cargo_manifests_state_the_version_in_cargos_semver(tmp_path):
    assert CV.cargo_version("0.9.1") == "0.9.1"
    assert CV.cargo_version("0.9.2rc1") == "0.9.2-rc.1"
    assert CV.cargo_version("0.9.2.dev0") == "0.9.2-dev.0" and CV.cargo_version("0.9.2.dev12") == "0.9.2-dev.12"
    # no version names a maturity stage (AGENTS.md part 7): the alpha and beta forms are refused
    for bad in ("0.9.2.dev", "0.9", "0.9.2-rc.1", "1.0.0a12", "1.0.0b3"):
        try:
            CV.cargo_version(bad)
        except ValueError:
            continue
        raise AssertionError("cargo_version took %s" % bad)
    # a pre-release: the Cargo manifests say 0.9.2-rc.1, every other place 0.9.2rc1, and that agrees
    root = tree(tmp_path / "agree", version="0.9.2rc1", **{p: "0.9.2-rc.1" for p in CV.CARGO})
    assert CV.problems(root) == []
    # the version written verbatim into a Cargo manifest (Cargo cannot parse it) is named, and --write sets the semver
    root = tree(tmp_path / "verbatim", version="0.9.2rc1")
    bad = CV.problems(root)
    assert sorted(b.split()[1] for b in bad) == sorted(CV.CARGO), bad
    assert all("(here 0.9.2-rc.1)" in b for b in bad), bad
    assert sorted(CV.write(root)) == sorted(CV.CARGO)
    assert 'version = "=0.9.2-rc.1"' in (root / "rust" / "mojolearn" / "Cargo.toml").read_text()
    assert 'version = "0.9.2-rc.1"' in (root / "rust" / "Cargo.toml").read_text()
    assert CV.problems(root) == []
    # a version no Cargo manifest can carry is named for both, not written: a beta version in capi/VERSION.txt (no version names a maturity stage)
    root = tree(tmp_path / "beta", version="0.9.2b1")
    assert sorted(b.split()[1] for b in CV.problems(root)) == sorted(CV.CARGO)
    assert CV.write(root) == []


def test_a_development_build_is_said_everywhere_in_each_ecosystems_form(tmp_path):
    # 0.9.2.dev0: what a package answers says it as it is; a package manifest in the form its ecosystem reads
    hand = {"rust/Cargo.toml": "0.9.2-dev.0", "rust/mojolearn/Cargo.toml": "0.9.2-dev.0",
            "julia/Mojolearn.jl/Project.toml": "0.9.2-DEV", "r/mojolearn/DESCRIPTION": "0.9.1.9000", "cpp/CMakeLists.txt": "0.9.1.9000"}
    assert set(hand) == set(CV.FORMS) == {p for p, _, kind in CV.PLACES if kind == "hand"}
    assert CV.release_of("0.9.2.dev0") == CV.release_of("0.9.2") == "0.9.2" and CV.release_of("0.9.2rc1") == "0.9.2rc1"
    root = tree(tmp_path / "agree", version="0.9.2.dev0", **hand)
    assert CV.problems(root) == []
    # the release's own version, or the last one's, on a tree that is no release is named, and --write sets the form
    for name, said in (("next", "0.9.2"), ("last", "0.9.1")):
        root = tree(tmp_path / name, version="0.9.2.dev0", **{p: said for p in hand})
        assert sorted(b.split()[1] for b in CV.problems(root)) == sorted(hand)
        assert sorted(CV.write(root)) == sorted(hand) and CV.problems(root) == []
        assert "Version: 0.9.1.9000\n" in (root / "r" / "mojolearn" / "DESCRIPTION").read_text()
        assert 'version = "=0.9.2-dev.0"' in (root / "rust" / "mojolearn" / "Cargo.toml").read_text()
    # the release writes its version over all of them: the same three numbers everywhere
    (root / "src" / "capi" / "VERSION.txt").write_text("0.9.2\n")
    assert sorted(CV.write(root)) == sorted(hand) and "VERSION 0.9.2\n" in (root / "cpp" / "CMakeLists.txt").read_text()
    # a generated constant that still says the last release is named
    root = tree(tmp_path / "stale", version="0.9.2.dev0", **dict(hand, **{"go/mojolearn/estimators_generated.go": "0.9.1"}))
    assert [b.split()[1] for b in CV.problems(root)] == ["go/mojolearn/estimators_generated.go"]


def test_a_development_version_of_numbers_alone_lies_between_the_releases():
    def order(text):
        return tuple(int(n) for n in text.split("."))
    for line, form, before, release in (("0.9.2.dev0", "0.9.1.9000", "0.9.1", "0.9.2"), ("0.9.2.dev3", "0.9.1.9003", "0.9.1", "0.9.2"),
                                        ("0.10.0.dev0", "0.9.9000", "0.9.14", "0.10.0"), ("1.0.0.dev0", "0.9000", "0.12.3", "1.0.0")):
        assert CV.numeric_version(line) == form and order(before) < order(form) < order(release)
    assert CV.numeric_version("0.9.2") == CV.julia_version("0.9.2") == "0.9.2"
    assert CV.julia_version("0.9.2.dev0") == "0.9.2-DEV" and CV.julia_version("0.9.2.dev2") == "0.9.2-DEV.2"


def test_the_repository_agrees():
    assert CV.problems(CV.ROOT) == []
