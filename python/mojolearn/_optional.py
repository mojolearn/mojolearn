# SPDX-License-Identifier: Apache-2.0
"""The one refusal for an optional dependency that is not installed.

Importing this module needs only Python. Every optional front-end (the
framework adapters, the `python -m mojolearn` commands that need NumPy, the
verification tools behind `mojolearn.check` and `mojolearn.recipe`) refuses
the same way: an `ImportError` whose `name` is the missing module and whose
message names the feature, the package and the extra that installs it::

    mojolearn.adapters.anndata needs AnnData. Install it with: pip install "mojolearn[anndata]"

A dependency that is installed but fails to import is not absent: its own
error propagates unchanged, so a broken installation is never reported as a
missing one. The adapter pattern (the import stays a literal statement inside
a function, where the wheel's dependency audit sees it,
packaging/portable_math/wheel.py `ADAPTER_LAZY_IMPORTS`)::

    def _import_anndata():
        try:
            import anndata
        except ImportError as exc:
            from .._optional import refuse_missing
            refuse_missing(exc, "anndata", feature=__name__, package="AnnData", extra="anndata")
        return anndata

The helper is imported inside the `except` block, so a caller whose
dependency is installed imports nothing more than before.
"""


def absent(error, module):
    """True when `error` (raised by importing `module`) says that `module`
    itself, or a package it lives in, is not installed. Any other import
    error (a dependency of the module missing, a native library that does not
    load) is a broken installation, not an absent one."""
    name = getattr(error, "name", None)
    return (isinstance(error, ModuleNotFoundError) and isinstance(name, str)
            and (module == name or module.startswith(name + ".")))


def refusal(module, *, feature, package, extra, hint=""):
    """The `ImportError` for `feature` when `module` is not installed:
    '<feature> needs <package>. Install it with: pip install "mojolearn[<extra>]"',
    then `hint` when one is given. Its `name` is the top-level missing module."""
    message = f'{feature} needs {package}. Install it with: pip install "mojolearn[{extra}]"'
    if hint:
        message += " " + hint
    return ImportError(message, name=module.partition(".")[0])


def refuse_missing(error, module, *, feature, package, extra, hint=""):
    """Raise the refusal for `module` (from `error`) when `error` says it is
    not installed; otherwise raise `error` itself, unchanged. Never returns."""
    if not absent(error, module):
        raise error
    raise refusal(module, feature=feature, package=package, extra=extra, hint=hint) from error
