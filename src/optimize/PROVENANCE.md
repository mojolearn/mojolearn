# Provenance of the optimize family's linear programming methods

What the float64 methods of `mojolearn.optimize.linprog` and `milp` were written from. Every source is a public
description of an algorithm (a paper, a book or a library's documented behaviour). No source code of another library
was read to write them, and no Modular source (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX
licensing"). The arithmetic, the stages, the fold orders and the tie rules are Mojolearn's own and are stated in
each file's module note.

| What | File | Source |
| --- | --- | --- |
| Dual simplex method, bounded variables, the box subproblem of phase 1 | `dual_simplex_body.mojo` | A. Koberstein, *The dual simplex method, techniques for a fast and stable implementation*, dissertation, Universität Paderborn, 2005 (sections 3, 4.4); P.-Q. Pan's composite phase 1 as described there |
| Dual steepest-edge pricing (D1) | `dual_simplex_body.mojo` | J. J. Forrest and D. Goldfarb, "Steepest-edge simplex algorithms for linear programming", *Mathematical Programming* 57 (1992), 341-374. The weights here are the exact squared row norms of the explicit inverse, which their recurrence tracks for a factored basis |
| Bound-flipping ratio test (D2) | `dual_simplex_body.mojo` | E. Kostina, "The long step rule in the bounded-variable dual simplex method: numerical experiments", *Optimization* 51 (2002); I. Maros, "A generalized dual phase-2 simplex algorithm", *European Journal of Operational Research* 149 (2003), 1-16; Koberstein 2005, section 6.2. Finding the step by bisection on the word of the breakpoint, over a fold in index order, is Mojolearn's own |
| Two-phase revised primal simplex method, the artificials driven out between the phases | `primal_simplex_body.mojo` | G. B. Dantzig, *Linear Programming and Extensions*, Princeton University Press, 1963; V. Chvátal, *Linear Programming*, W. H. Freeman, 1983 (chapters 7 and 8) |
| Bland's rule for the primal (S1, S2) and the dual (D3) | `primal_simplex_body.mojo`, `dual_simplex_body.mojo` | R. G. Bland, "New finite pivoting rules for the simplex method", *Mathematics of Operations Research* 2 (1977) |
| LU with partial pivoting, the two substitutions, right-looking Cholesky | `dual_simplex_body.mojo`, `ipm_body.mojo` | G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th edition, 2013 (sections 3.4, 4.2) |
| Interior-point method on the homogeneous self-dual embedding | `ipm_body.mojo` | E. D. Andersen and K. D. Andersen, "The MOSEK interior point optimizer for linear programming: an implementation of the homogeneous algorithm", in *High Performance Optimization*, Kluwer, 2000; X. Xu, P.-F. Hung and Y. Ye, "A simplified homogeneous and self-dual linear programming algorithm and its implementation", *Annals of Operations Research* 62 (1996) |
| Predictor and corrector | `ipm_body.mojo` | S. Mehrotra, "On the implementation of a primal-dual interior point method", *SIAM Journal on Optimization* 2 (1992), 575-601 |
| Proximal term of a free column (I2) | `ipm_body.mojo` | A. Altman and J. Gondzio, "Regularized symmetric indefinite systems in interior point methods for linear and quadratic optimization", *Optimization Methods and Software* 11 (1999) |
| Dependent rows found by the factorization (I3) | `ipm_body.mojo` | The rule as described for PCx (J. Czyzyk, S. Mehrotra, M. Wagner and S. J. Wright, "PCx: an interior-point code for linear programming", *Optimization Methods and Software* 11 (1999)) and LIPSOL (Y. Zhang, "Solving large-scale linear programs by interior-point methods under the MATLAB environment", *Optimization Methods and Software* 10 (1998)) |
| Normal equations from the rows' nonzeros | `ipm_body.mojo` | The standard formation of A Θ Aᵀ over the nonzero pattern of A, as in the papers above. The proof that skipping a zero entry changes no word of a fold that began at +0 is Mojolearn's own (module note) |
| Branch and bound, depth first | `milp_body.mojo` | A. H. Land and A. G. Doig, "An automatic method of solving discrete programming problems", *Econometrica* 28 (1960); the branching and order rules are Mojolearn's own (module note, B3, B4) |
| Names, parameters, status codes and result fields | `optimize_fn_entry.mojo` | The public documentation of `scipy.optimize.linprog` and `scipy.optimize.milp` (SciPy 1.18) and of the HiGHS options they pass |
| Levenberg-Marquardt first region (`factor`) | `lsq_body.mojo`, `root_fn_entry.mojo` | J. J. Moré, B. S. Garbow and K. E. Hillstrom, *User Guide for MINPACK-1*, Argonne National Laboratory report ANL-80-74, 1980 (`lmder`, `lmpar`) |
| Sinkhorn scaling of the randomized start | `qap_body.mojo` | R. Sinkhorn, "A relationship between arbitrary positive matrices and doubly stochastic matrices", *Annals of Mathematical Statistics* 35 (1964); the public documentation of `scipy.optimize.quadratic_assignment` |
