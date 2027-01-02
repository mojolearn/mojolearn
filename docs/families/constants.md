# Constants (`constants/`)

scipy.constants: the named constants, CODATA's table and the conversions. Schema: `src/core/schema/functions/constants.json`
and `src/core/schema/constants/scipy_constants.json`; table `mojolearn.constants.functions.v1`; unit `constants`.

| File | What it holds |
|---|---|
| `data/codata_2022_allascii.txt` | NIST's text, the one source of every number |
| `codata_table.mojo` | the table, a line a constant (written by `tools/ops/gen_constants.py`) |
| `lookup.mojo` | one constant by its name, or the names that hold a text |
| `convert.mojo` | the conversions, each a stored program that the unit `composed` runs (`docs/families/usermodel.md` "Functions whose body is a program") |
| `constants_entry.mojo` | the seven operations |
| `rules_constants.mojo` | the conversions' derivatives |

## One source, three files

The source is NIST's own listing of the 2022 CODATA values, kept as `src/constants/data/codata_2022_allascii.txt` (its README says
where it is from). `tools/ops/gen_constants.py` parses it with Python's standard library alone and writes
`src/core/schema/codata/codata_2022.json` (the table), `scipy_constants.json` (the 170 or so names, and `physical_constants`, whose
rows are the table's by reference) and `codata_table.mojo` (the table as the library reads it, the numbers as their float64 bits). A
new CODATA year is a new text and one run of the tool, and rebuilds this unit alone.

A value NIST prints cut short is exact: the tool states its formula in the constants the SI fixes and requires NIST's digits to be
the first ones of the result. The named constants (an inch, a pound, a Btu) are worked out from their definitions, each written in
the tool. All of it is decimal arithmetic with 60 digits, rounded once to the nearest float64; SciPy multiplies float64 numbers, so a
derived constant of its may differ in the last bit.

`constants.g` and `constants.G` differ by letter case alone. The schema key `one_case` names the first `standard_gravity` where a
language writes its constants in one case (Mojo, Go, MATLAB's files); the schema generator refuses such a pair without it.

A name of an older table that the 2022 one has not is refused with the nearest names; SciPy answers the older value with a warning.

## The conversions

A temperature goes through kelvins in SciPy's order of operations. Its derivative is 1, 9/5 or 5/9, applied as a product and a
quotient so that the factor is not rounded first. A wavelength and a frequency are the speed of light over one another: y = c / x has
the derivative -y / x.
