# Mojolearn architecture

This file says how the code is arranged and why. The rules that bind every change are in
[AGENTS.md](../AGENTS.md); this file is the picture those rules add up to. It describes the arrangement we build
toward; where the code has not reached it yet, the open work is listed in
[docs/plans/OPEN_WORK_0.9.2.md](plans/OPEN_WORK_0.9.2.md).

## The objective

> An algorithm should be independently extensible, independently compilable and independently verifiable to the
> maximum extent its actual mathematical and implementation dependencies permit.

Four aims, held together:

1. Each mathematical operation is written once.
2. A new algorithm is inexpensive to add.
3. A change compiles only what actually changed.
4. A change is reverified only where its result could have been affected.

The first two alone lead to one large shared core that everything imports, where one edit rebuilds and reverifies
hundreds of algorithms. The last two alone lead to copies that drift. The arrangement below serves all four.

The question asked before any abstraction is added or moved:

> If this implementation changes tomorrow, how many otherwise unrelated algorithms are rebuilt and reverified?

A refactor that removes lines and widens what a routine edit rebuilds is a loss. A refactor that adds a small stable
interface and stops unrelated rebuilds and reverification is a gain.

### Reachable by a program, not only by a person

Every supported public operation is discoverable, describable, composable where appropriate, diagnosable and
verifiable through machine-readable interfaces. The catalog an agent searches is generated from the same schemas the
bindings come from and is data beside the library, never compiled into a unit (docs/plans/OPEN_WORK_0.9.2.md
"Helping AI agents use Mojolearn").

## The shape

```
              Python · C · R · Rust · Julia · Go · C++ · MATLAB · Lean · Mojo
                                      │
                       the C interface (generic, by name)
                                      │
                 ┌────────────────────┴────────────────────┐
        standalone operations                     composed programs
                 │                     (Session, Sequential, Pipeline, saved program)
                 │                     differentiation · graph planning · device memory
                 └────────────────────┬────────────────────┘
                                      │
        family units, each compiled and verified on its own
     linear · trees · neural · signal · statistics · linalg · ...
                                      │
                  a small shared numerical core (stable, elementary)
                                      │
                        Apple · NVIDIA · AMD · CPU
```

- The binary interface is narrow and generic: an estimator is made, fitted and called by name; a function is called
  by its path. Adding an algorithm adds a row, not a symbol.
- The public surface is fine-grained: every meaningful, independently useful mathematical operation is offered
  (AGENTS.md "What we compute and is useful, we expose").
- Other frameworks meet Mojolearn where data, a finished model or a result crosses, never inside a computation
  (AGENTS.md "Where Mojolearn meets other frameworks").

## Where a thing lives

| Thing | Where it lives | Why |
|---|---|---|
| An algorithm's own mathematics (a Ridge solve, a tree split, an FFT butterfly, a distribution's density) | Its family's directory, one body shared by that family's CPU and GPU forms | One body per operation; a change rebuilds that family only |
| Elementary numerical primitives (rounded add and multiply, the square-root and transcendental seams, NaN and order words, bit casts) | The small shared core (`src/core`, `src/checks/numerics.mojo`) | They must inline into every kernel and must be the same everywhere; they change rarely, and when they do everything that uses them is rightly rebuilt and reverified |
| A numerical routine several families use (a factorization, a shared optimizer, a k-means step) | The family that owns it, behind a narrow interface its users import; as its own compiled unit where the call sits at a whole-operation boundary | Its users do not carry its implementation; a change to it rebuilds its unit and reverifies its users |
| A derivative rule | With the operation it differentiates, in that operation's family, registered through the rule interface | The differentiation engine does not change when a function is added, and a statistics rule does not rebuild neural code |
| Save and load of a family's state | That family's archive module, importing layouts only, never the fit | A reader of one family's file does not pull another family's fit into its unit |
| The differentiation engine, the graph planner, the member interface, the C front | The shared core, kept small and stable | Every unit runs through them; each line here is in every unit's key |
| The C declarations, dispatch tables, language packages, argument validation, verify tables | Generated, per unit, from each family's own schema | Written once as a description; a change to one family's description rewrites that family's outputs and no other file |
| Verify tests and their fixtures | Data, per family, outside product units | A new test or fixture rebuilds no product code and invalidates only the groups that read it |
| `fast` implementations | Marked fast-only modules | A `fast` change rebuilds and reverifies nothing in `identical` |
| Hand-tuned and fused kernels | Where they are, with their mathematics inline | They exist for speed; they are not replaced by a generic composition |

What never exists: a registry of every algorithm's implementation that every unit imports; one shared mathematics
module holding unrelated algorithms; a differentiation module that contains every rule; a schema change that
rewrites every generated file; one verification key over unrelated algorithms; a lookup, copy, wait or indirect call
inside a numerical loop for the sake of a boundary.

## Compiling and verifying are two different questions

| Change | Recompiled | Reverified |
|---|---|---|
| One family's own mathematics | That family's unit | That family and the compositions that use it |
| A routine behind a stable interface, in its own unit | That unit | It and every user of it |
| A shared numerical primitive | Every unit that compiles it | Every identity result it reaches |
| A new verify test, or a fixture | Nothing | The groups that read it |
| A `fast`-only implementation | The fast units | Nothing in `identical` |
| Documentation | Nothing | Nothing |

Compilation independence and numerical independence are separate properties. Evidence is reused only for bytes that
did not change: two algorithms in one changed library are both reverified, whatever their file names say. Tracking is
made finer only by tools that derive what a group actually reads, never by a hand list, and never by weakening a key
to raise a reuse count. Cross-vendor agreement is always checked over the whole of the newly recorded and the reused
results.

## Composition

Fine-grained operations become fast and differentiable when they are composed inside Mojolearn. A composed program
is ours to differentiate, plan and keep on the device. The planner works from what each operation DECLARES (shapes,
types, device needs, whether it changes state, uses randomness, has a derivative, may join a given fusion, its
memory and lifetime needs), not from the operation's implementation, so it can plan a program of FFTs and
regressions without containing either. A fused kernel depends on the operations fused into it and on nothing else.
In `identical`, no planning decision depends on the vendor or the hardware.

Differentiation has three levels: composed expressions are differentiated automatically; a specialized operation
states its derivative rule; a performance-critical operation keeps its own backward kernel. All three register the
same way, beside the operation.

## Health measures

Read from the actual build and verification keys (`tools/ops/untangle_demo.py`,
`tools/ops/verify_untangle_demo.py`, `tools/ops/core_reach.py`), as counts. They are tracked as the code evolves;
no separate timing campaign is run for them.

Extending:
- hand-written lines and existing files touched to add one operation;
- share of gradients derived automatically; share of operations that compose natively.

Compiling, per example edit:
- libraries rebuilt, and how many of them are unrelated to the edit;
- the size of what each library compiles from the shared core.

Verifying, per example edit:
- verify tests run again, and how many belong to unrelated algorithms: a test keeps its verdict while its own data, the
  front and the libraries its last run opened are the same (`tools/release_changed.py`, THE TESTS OF A CHANGED UNIT);
- tests invalidated by a test-only or fixture-only change (the aim is only the groups that read it);
- verify groups invalidated, counted from a group's key alone: the front, the group's own library and every library
  its tests could run in. This is the worst case, which is what runs where no recorded column says which libraries a
  group's process opened; with such a record the tests' count above is what runs. An edit of the call core (the host
  door, the resident store) is related to every group.

A module that holds only `comptime` words (a topic of the member interface, a leaf of numbers) is in a library's key
by the names that library's files import from it (`tools/ops/mojo_words.py`), so a word added for one family rebuilds
and reverifies nothing that does not read it.

The counts of the example edits below are recorded in `docs/ARCHITECTURE_HEALTH.tsv`, written by
`bash tools/ops/untangle_demo.sh --health write`; the merge check `health` makes each edit in a scratch copy again and
fails when a count has grown past its row, or when an edit leaves still a key it must move (the library that compiles the
edited code, a group whose tests read the changed fixture).

The example edits, each with the outcome the keys should show:

| Example edit | Outcome |
|---|---|
| Change Ridge's arithmetic | No unrelated family rebuilt |
| Add a parameter to Ridge | Only the groups that name or run Ridge's family invalidated |
| Add a statistical distribution | No neural unit rebuilt |
| Change an FFT derivative rule | No unrelated forward implementation rebuilt |
| Add a verify test | No product library rebuilt |
| Change one fixture | Only the groups that read it invalidated |
| Change a `fast` kernel | No `identical` library rebuilt or reverified |
| Add a language package | No numerical library rebuilt |
| Add a word to one topic of the member interface | No library rebuilt and no group invalidated until a file reads the word |
| Change a device I/O body | Only the library that owns the device store rebuilt |
| Say that one family reads one more thing from a slot | Only that family's library rebuilt |
| Refuse one family's removed experiment | Only that family's libraries rebuilt, and no front |
| Change a body of the host door | Only the front rebuilt |
