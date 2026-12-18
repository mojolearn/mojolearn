# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The one refusal of a front-end whose framework is not installed (the old package's _optional.py, moved by lane
old-python-core): an ImportError whose `name` is the missing module and whose message names the front-end, the
package and the extra that installs it. A framework that is installed but fails to import is not absent: its own
error propagates unchanged, so a broken installation is never reported as a missing one."""


def absent(error, module):
    """True when `error` (raised by importing `module`) says that `module` itself, or a package it lives in, is not
    installed."""
    name = getattr(error, "name", None)
    return (isinstance(error, ModuleNotFoundError) and isinstance(name, str)
            and (module == name or module.startswith(name + ".")))


def refuse_missing(error, module, *, feature, package, extra, hint=""):
    """Raise the refusal for `module` when `error` says it is not installed, else `error` itself. Never returns."""
    if not absent(error, module):
        raise error
    message = f'{feature} needs {package}. Install it with: pip install "mojolearn[{extra}]"'
    if hint:
        message += " " + hint
    raise ImportError(message, name=module.split(".")[0]) from error
