# The CODATA table

`codata_2022_allascii.txt` is NIST's complete listing of the fundamental physical constants, the 2022 CODATA adjustment:

- source: https://physics.nist.gov/cuu/Constants/Table/allascii.txt, fetched 2026-12-31;
- a work of the United States government, public;
- 355 constants in fixed columns: the name at 0, the value at 60, the uncertainty or `(exact)` at 85, the unit at 110. A value
  that ends in `...` is exact and cut short;
- NIST's text as fetched, but for the blanks at the ends of lines, which are left out.

It is the one source of every number of `mojolearn.constants`. `tools/ops/gen_constants.py` reads it and nothing else. For
another adjustment, replace the file, set `YEAR` in that tool and run it.
