# Constants (`constants/`)

scipy.constants: the named constants, CODATA's table and the conversions. Schema: `src/core/schema/functions/constants.json`
and `src/core/schema/constants/scipy_constants.json`; table `mojolearn.constants.functions.v1`; unit `constants`.

| File | What it holds |
|---|---|
| `codata_table.mojo` | the table, a line a constant (written by `tools/ops/gen_constants.py`) |
| `lookup.mojo` | one constant by its name, or the names that hold a text |
| `convert.mojo` | the conversions, one body of the host's loop and of the kernel |
| `constants_entry.mojo` | the seven operations |
| `rules_constants.mojo` | the conversions' derivatives |

## One table, three files

NIST's 2022 CODATA text is in the public domain. `tools/ops/gen_constants.py` takes it from the installed SciPy, checks its reading
against SciPy's own, and writes `src/core/schema/codata/codata_2022.json` (the table), `scipy_constants.json` (the 170 or so names, and
`physical_constants`, whose rows are the table's by reference) and `codata_table.mojo` (the table as the library reads it, the numbers
as their float64 bits). A new CODATA year is one run of the tool and rebuilds this unit alone. A value printed cut short is exact and
is computed from the exact ones, as SciPy computes it.

A name of an older table that the 2022 one has not is refused with the nearest names; SciPy answers the older value with a warning.

## The conversions

A temperature goes through kelvins in SciPy's order of operations. Its derivative is 1, 9/5 or 5/9, applied as a product and a
quotient so that the factor is not rounded first. A wavelength and a frequency are the speed of light over one another: y = c / x has
the derivative -y / x.
