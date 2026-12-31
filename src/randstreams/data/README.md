# Joe and Kuo's Sobol' direction numbers

`new-joe-kuo-6.21201.txt` is S. Joe and F. Y. Kuo's own file of primitive polynomials and initial direction numbers for a
Sobol' sequence of 21,201 dimensions:

- source: https://web.maths.unsw.edu.au/~fkuo/sobol/new-joe-kuo-6.21201 (the page: https://web.maths.unsw.edu.au/~fkuo/sobol/);
- S. Joe and F. Y. Kuo, "Constructing Sobol sequences with better two-dimensional projections", SIAM Journal on Scientific
  Computing 30(5), 2635-2654, 2008;
- Copyright (c) 2008, Frances Y. Kuo and Stephen Joe, BSD 3-clause. The licence's text is the first of
  `python_capi/mojolearn_capi/models/SOBOL-NOTICE.txt`, which every package carries;
- a line of headings, `d s a m_i`, then a line a dimension from 2 on: the dimension, the degree s of its polynomial, the
  polynomial's inner coefficients as the number a, and m_1 .. m_s;
- the authors' bytes as fetched, with nothing changed. Their sha256 is in `src/randstreams/sobol_file.mojo`.

It is the one source of the packaged `sobol_directions.bin`: `tools/ops/gen_sobol_table.py` reads it and nothing else.
