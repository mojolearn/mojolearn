# Sphinx configuration for docs.mojolearn.org. Built against the installed release of the shipped Python adapter
# over the core's C library (`mojolearn_capi`, published as `mojolearn`), so the API reference is what users
# install. The old Python package is never imported (tools/gen_api.py documented_package).
# Documentation build tooling, never imported by the product.
import re
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent / "tools"))
from gen_api import documented_package  # noqa: E402

mojolearn = documented_package()

project = "mojolearn"
author = "Andrew Hendel"
copyright = "2026, Andrew Hendel"
# The documented release. A local build's wheel (tools/publish_sites.sh --dry-run --wheel-dir) carries a
# development or local version such as 0.9.0.dev0+1a2b3c4d5e; the pages name the release it becomes, with the
# `.dev` and `+local` parts dropped.
release = re.sub(r"(\.dev[0-9]*)?(\+.*)?$", "", mojolearn.__version__)
version = release


# Release facts the prose restates, filled in at build time so no page hand-types them: {{release}} is the
# documented version; {{nvidia_arches}} / {{amd_arches}} (and *_examples) are the GPU architectures that
# release's vendor packages ship, read from their PyPI summaries ("... binaries for mojolearn <version>
# (<arch>, <arch>); ..."), the same source mojolearn.org uses. The old package's pack_wheel.py wrote that summary;
# its packer, tools/ops/capi_wheel.py, must write it for the vendor wheels (until it does, set the two variables below).
# MOJOLEARN_DOCS_NVIDIA_ARCHES / MOJOLEARN_DOCS_AMD_ARCHES ("sm_89" or "a,b") override that for an offline build.
ARCH_EXAMPLES = {
    "sm_80": "A100, A30", "sm_86": "RTX 30, A40", "sm_89": "L40S, L40, L4, RTX 4090, RTX 6000 Ada",
    "sm_90": "H100, H200", "sm_90a": "H100, H200", "sm_100": "B200", "sm_120": "RTX 50",
    "gfx90a": "Instinct MI210, MI250X", "gfx942": "Instinct MI300X, MI325X", "gfx950": "Instinct MI350X, MI355X",
    "gfx1100": "Radeon RX 7900",
}


def _shipped_arches(package, env):
    import json
    import os
    import re
    import urllib.request
    if os.environ.get(env):
        return [a.strip() for a in os.environ[env].split(",") if a.strip()]
    url = f"https://pypi.org/pypi/{package}/{release}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            summary = json.load(r)["info"]["summary"]
    except Exception as e:
        raise RuntimeError(f"conf.py: cannot read {url} ({e}); set {env} for an offline build") from e
    m = re.search(r"mojolearn [0-9][^ ]* \(([^)]*)\)", summary)
    if not m:
        raise RuntimeError(f"conf.py: no architecture list in the {package} {release} summary: {summary!r}")
    return [a.strip() for a in m.group(1).split(",") if a.strip()]


def _macos_minimum():
    # {{macos_minimum}}: the oldest macOS the Metal libraries run on, "15", as the build states it
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "tools" / "ops"))
    import macos_floor
    return re.sub(r"\.0$", "", macos_floor.METAL_MINIMUM_MACOS)


def _facts():
    facts = {"release": release, "macos_minimum": _macos_minimum()}
    for vendor, package in (("nvidia", "mojolearn-nvidia"), ("amd", "mojolearn-amd")):
        arches = _shipped_arches(package, f"MOJOLEARN_DOCS_{vendor.upper()}_ARCHES")
        facts[f"{vendor}_arches"] = ", ".join(f"`{a}`" for a in arches)
        facts[f"{vendor}_examples"] = ", ".join(ARCH_EXAMPLES.get(a, a) for a in arches)
    return facts


FACTS = _facts()


def _fill_facts(app, docname, source):
    # Every page's source, before parsing: works in prose, tables and code blocks alike.
    for key, value in FACTS.items():
        source[0] = source[0].replace("{{" + key + "}}", value)

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
# user_guide/several_gpus.md names classes of api_exclude.txt's group "REMOVE AFTER THE GPU GATES"
# (Program.distribute, Coordinator): it is not built until that group leaves (a page out of the contents is
# still built and published by Sphinx); then this entry goes and the page joins the guide's contents.
exclude_patterns = ["_build", "_site", "site_root", "tools", "README.md", "user_guide/several_gpus.md"]
templates_path = ["_templates"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

# The generator writes the public member lists. Sphinx renders their signatures and docstrings.
autosummary_generate = False
from api_pages import filename_map
autosummary_filename_map = filename_map(f"mojolearn.{name}" for name in mojolearn.__all__)
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "_ext"))
extensions.append("mojolearn_nav")
# Docstrings write names in single backticks; render them as code, not as italic title references.
default_role = "code"
autodoc_typehints = "description"
autodoc_member_order = "bysource"
napoleon_numpy_docstring = True
# Keep the Methods overview as prose. The class page supplies each method signature.
napoleon_custom_sections = [("Methods", "params_style")]
napoleon_google_docstring = True
# Types in docstrings are prose ("float32 array of shape (n,)"); render them as text, not cross-references.
napoleon_use_param = False
napoleon_use_rtype = False
napoleon_use_ivar = True
# Keep trailing underscores in attribute names (labels_, coef_); without this rST eats them as link syntax.
strip_signature_backslash = True
# Docstrings cite source paths and references in prose; keep warnings from them non-fatal.
suppress_warnings = ["autosummary.import_cycle"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

html_theme = "pydata_sphinx_theme"
html_title = f"mojolearn {release} documentation"
html_static_path = ["_static"]
html_css_files = ["mojolearn.css"]
# Light/dark choice shared with mojolearn.org through a cookie on the parent domain.
html_js_files = ["theme-cookie.js"]
html_favicon = "_static/mojolearn-mark-full.svg"
html_theme_options = {
    "logo": {
        "text": "mojolearn",
        "image_light": "_static/mojolearn-mark.svg",
        "image_dark": "_static/mojolearn-mark-full.svg",
        "link": "https://mojolearn.org",
    },
    "external_links": [
        {"name": "Get started", "url": "https://mojolearn.org/get-started"},
        {"name": "Measurements", "url": "https://mojolearn.org/measurements"},
    ],
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/mojolearn/mojolearn", "icon": "fa-brands fa-github"},
        {"name": "PyPI", "url": "https://pypi.org/project/mojolearn/", "icon": "fa-brands fa-python"},
    ],
    "navbar_align": "left",
    # One published release (the current one), so no version switcher.
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "header_links_before_dropdown": 5,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_context = {"default_mode": "auto"}
html_show_sourcelink = False
# Publish no page sources (_sources/); the build tooling also keeps doctrees and .buildinfo out of the output.
html_copy_source = False
# The site root is the current release (older releases are not kept).
html_baseurl = "https://docs.mojolearn.org/"
# Link previews: the same card as every mojolearn.org page (_templates/layout.html writes the og:/twitter: tags).
html_context["share_image"] = "https://mojolearn.org/social-v4.png"
html_context["share_description"] = "mojolearn documentation: install, user guide and API reference for reproducible GPU machine learning."
sitemap_url_scheme = "{link}"


# Members left out of the docs: broken, unverified or build-dependent (api_exclude.txt lines with a dot,
# e.g. "KernelDensity.sample"). Public names without a dot are skipped by tools/gen_api.py.
def _excluded():
    import pathlib
    lines = (pathlib.Path(__file__).parent / "api_exclude.txt").read_text().splitlines()
    return {l.split("\t", 1)[0].strip() for l in lines if l.strip() and not l.startswith("#")}


_EXCLUDED = _excluded()
_EXCLUDED_MEMBERS = {e for e in _EXCLUDED if "." in e}
_EXCLUDED_NAMES = _EXCLUDED - _EXCLUDED_MEMBERS  # also dropped where a public module lists them


def _skip_member(app, what, name, obj, skip, options):
    qualname = getattr(obj, "__qualname__", "")                     # Class.method
    module = (getattr(obj, "__module__", "") or "").rsplit(".", 1)[-1]  # module.function
    if qualname in _EXCLUDED_MEMBERS or f"{module}.{name}" in _EXCLUDED_MEMBERS or name in _EXCLUDED_NAMES \
            or name == "__init__":
        return True
    return None


def _unlink_prose_types(app, doctree):
    # Docstring types are prose ("float32 array of shape (n,)"). A lowercase word there is not a class:
    # left as a cross-reference, "shape" would link to whichever class has a .shape. Keep links only for
    # capitalized names (our classes) and Python builtins (intersphinx).
    import builtins
    from docutils import nodes
    from sphinx import addnodes
    for ref in list(doctree.findall(addnodes.pending_xref)):
        target = ref.get("reftarget", "")
        if ref.get("refdomain") == "py" and target[:1].islower() and "." not in target \
                and not hasattr(builtins, target):
            ref.replace_self(nodes.Text(ref.astext()))


def _plain_prose(app, what, name, obj, options, lines):
    # Docstrings are prose first: `offset_` is a fitted attribute, not a link to "offset" (written as code), |x| is a
    # norm, not a substitution, and a lone * is a product or an argument, not emphasis. Text in backticks is kept.
    import re
    for i, line in enumerate(lines):
        lead, line = re.match(r"(\s*(?::[^:]+:\s*)?(?:\* )?)(.*)", line, re.S).groups()   # a field or bullet stays
        parts = re.split(r"(``.*?``|`[^`]*`_{0,2})", line)
        parts[::2] = [re.sub(r"(?<![\w`:.*<|])([A-Za-z]\w*_)(?![\w`*|>])", r"``\1``", p) for p in parts[::2]]
        if not line.lstrip().startswith(("|", "+")):
            lone = sum(p.count("*") for p in parts[::2]) % 2
            parts[::2] = [p.replace("|", r"\|").replace("*", r"\*" if lone else "*") for p in parts[::2]]
        lines[i] = lead + "".join(parts)


def setup(app):
    app.connect("source-read", _fill_facts)
    app.connect("autodoc-process-docstring", _plain_prose, priority=900)
    app.connect("autodoc-skip-member", _skip_member)
    app.connect("doctree-read", _unlink_prose_types)

