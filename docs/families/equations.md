# Equation systems (`src/equations`)

`integrate.EquationSystem` and `EquationModel`: a model as named quantities and equations, analyzed, checked and written as the saved program a solver
takes. Lane S13, audited and repaired by lane S13a, 2027-01-01. Written, not compiled, not run.

| file | what it holds |
|---|---|
| `expr.mojo` | the nodes of an expression, folding where a node is made, substitution, the linear rule, the text of an expression |
| `parse.mojo` | an equation's text read |
| `units.mojo` | units read, the dimensions of an equation |
| `system.mojo` | what is declared, components, connections, the array an object holds |
| `structure.mojo` | the connections' equations, the graph, matching, subsystems, blocks, the structural index, what is missing |
| `orders.mojo` | how often each equation is differentiated, the structural index |
| `reduction.mojo` | the quantities and the differentiated equations, the states chosen, the start, the system of index 1, the programs `projection` and `selection` |
| `asked.mojo` | `linalg.qr` and `optimize.root`, called by name |
| `compiled.mojo` | the elimination, the forms, the program, the compiled system's array, the description |
| `equations_entry.mojo` | the table `mojolearn.integrate.equations.v1` |

**Host by nature of the data.** The input is a model's text, a few words. No array of data enters, nothing of it is left for a solver's step but the
program, and the program runs where its solver runs. The matching and the components are the library's own graph functions, called by name.

**When an equation is solved for an unknown.** It is linear in it, and the coefficient is not 0 whatever `args` become: by its number, by its sign
(`1 + x ** 2`), or by the bounds of its parameters. A parameter without such bounds is divided by only where its 0 would leave the equations of the block
without a solution in any form (the equation holds no other unknown of the block, or no other equation of the block holds this one), and it is not 0 as
declared. So `m * D(v) == f` becomes `f / m`, and in a loop `R * i + w == x`, `w == 2 * i` nothing is divided by `R`. Otherwise the unknown stays in `y`
with its equation (`compiled.mojo` THE PIVOTS).

**The program** holds slices, the operations and one concatenation: no constant matrix, so its size grows as the equations do. Operations of numbers
alone are folded in float64 where the expression is built. A number that float32 cannot hold is refused.

**An index above 1** (lane S14, 2027-01-01; written, not compiled, not run). Where `Structure.index` is 2, `_compile` goes through `reduction.mojo` and on with a
system of index 1, which the elimination takes like any other. `orders.mojo`: how often each equation is differentiated (C. C. Pantelides, 1988),
each round one matching, over `Structure.held`. `expr.mojo` `Pool.moved`: the derivative of an expression by the chain rule over its nodes; the time's for the
differentiated equations, a symbol's for the Jacobians. Three methods, one choice of states (`Reduction.chosen`):

| `index_reduction` | what is integrated | the constraint |
|---|---|---|
| `dummy_derivatives` | as many quantities as there are degrees of freedom, chosen by QR with pivoting at the start | kept, with its derivatives: no drift |
| `stabilization` | every declared state | its last derivative with Baumgarte's terms: an error dies out |
| `projection` | every declared state | its last derivative; the program `projection` takes y back at the end of every step, as a solver's `reset` with `reset_steps` |

A choice of states holds as long as the chosen columns stay independent. The program `selection` is an event that crosses 0 before they do not; the rule is to
end the integration there, compile again with `initial_names` and `initial`, and go on. A motion that leaves every choice is one solve by `projection`, which
chooses none (`reduction.mojo` WHERE THE CHOICE STOPS BEING GOOD says why a choice does not change inside one). `fixed` names the quantities that hold at the start; a matching of the
rest says first whether the equations and all their derivatives determine it, and `optimize.root` finds it. `asked.mojo` holds the two calls of other families
(`linalg.qr`, `optimize.root`), by name.

Limits. A constraint whose projection would move a state that the equations give in no closed form is refused for `projection`. Where `abs`, `relu`, `minimum` or `maximum` turn, a derivative in time is that of one side.

**Gradients.** None of these functions has one: they answer words. The compiled program is differentiated by every solver, in `y0` and `args`.

Tests: `core/schema/verify_lanes.d/equations_s13.json`, `equations_s14.json`, `equations_s14a.json`, and `residual.dae-pendulum` of `property_tests.tsv`; fault arms `equations/sabotage/`; the Python operators `python_capi/tests/test_equation_symbols.py`.
