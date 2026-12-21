# Reference alignment: change the import, keep the workflow (2026-12-21)

Andrew, 2026-12-21, on a review he pasted and accepted for planning: Mojolearn follows the established reference
library of each area so that a researcher changes the import and keeps the workflow. The rule is AGENTS.md part 2,
"The interface hierarchy"; this file is the plan under it. It is updated as each audit reports.

## The reference of each area

| Area | Reference | How close |
|---|---|---|
| Classical machine learning | scikit-learn | as close as possible |
| Scientific computing | SciPy | as close as possible |
| Array operations | NumPy | as close as possible |
| Neural networks | PyTorch | familiar syntax and semantics; more divergence is acceptable if warranted |
| Statistical modeling | statsmodels | where appropriate |
| Gradient boosting | CatBoost / scikit-learn | according to the estimator |
| Language models | Hugging Face | where appropriate |

Other languages keep the same mathematical vocabulary in their own conventions (R, Julia, MATLAB, Rust typed
builders, Go typed parameters and explicit errors, C++ native classes): the adapters are generated from the one
schema, so an alignment fix is made once, in the schema.

## What does not change

- One body per operation; an additional form builds the same native representation and calls that body.
- The core is Mojo only: a model declaration compiles to our representation; a user's Python `forward` never runs.
- Bits match across vendors; where our guarantees force a difference from the reference (float32, fixed reduction
  order, seeded unseeded fits) the parameter keeps the reference's name and the docstring states the difference.
- Mojolearn's own parameters (`device`, `devices`, `numeric_mode`) are optional and keyword-only, after the
  reference's.
- The reference library never runs inside a test or the product: an offline tool pins its outputs (library and
  version) as fixtures, and verify lanes and member cases judge against them, with fault arms.

## The audits

| Audit | State | Output |
|---|---|---|
| scikit-learn names, parameters, defaults | done 2026-12-20, being implemented (lanes w520, w550) | `SKLEARN_ALIGNMENT_2026-12-20.md` |
| Coverage by capability, SciPy and scikit-learn | done 2026-12-21 (lane w592) | `CAPABILITY_AUDIT_2026-12-21.md` |
| SciPy and NumPy signatures of what we already serve: every argument, order, default, shape, return and refusal | done 2026-12-21 (lane w593): 249 names, 2 wrong answers, fix tasks T1-T13, decisions D1-D8 | `SCIPY_NUMPY_ALIGNMENT_2026-12-21.md` |
| PyTorch: layers, optimizers, losses, model construction, serialization, namespaces | done 2026-12-21 (lane w594): 507 rows, 10 correctness differences, construction option D recommended, decisions D1-D6 | `PYTORCH_ALIGNMENT_2026-12-21.md` |
| statsmodels, CatBoost, Hugging Face forms | after the two above | to be written |

## Order of work

1. The integration branch compiles and its native checks run (in progress).
2. Verify's tables leave the product libraries' compile closures (lane w591), so alignment and coverage work that
   adds verify tests does not rebuild product libraries.
3. Alignment fixes of what is already served (from the audits above) before new names: a wrong default or argument
   order is cheaper to fix now than after 1.0.
4. New capabilities in the capability audit's priority order, each as a parameter or variant of an existing body
   where one fits, each with its verify lane and fault arm, each landing in one library unit.

## Additions of 2026-12-21 (Andrew, second review: "Approved. Continue with this plan ... Do not rush the release")

Three things are judged separately for every operation, never merged into one word:

- **Reference correctness:** the mathematically right answer, consistent with the reference.
- **Cross-hardware identity:** the same bits on every supported vendor within a release (in verify, with a fault arm).
- **API compatibility:** existing code migrates by changing the import.

The alignment audits therefore check, beyond names and signatures: data types and promotion, broadcasting, NaN and
infinity handling, boundary conditions, numerical accuracy, convergence and stopping behaviour, fitted attributes and
result fields, error types. Matching error wording has the lowest priority; numerical correctness the highest.

Model construction (PyTorch audit): useful existing construction interfaces are preserved where they compile to the
same native representation at no added run-time cost. The option under study beside A, B and C is D: both styles
kept as native front ends to one model representation, with ONE canonical documented style; the preliminary
preference is PyTorch-style declarations as the primary Python interface and the builder for C++, Rust, Go and the
other compiled languages. A working builder is not removed merely to resemble PyTorch.

Verification's tables as data (lane w591) are accepted on four conditions, each proven by a run before the merge is
kept: every one of the 4,087 lanes survives with its inputs, expected results and checks; integrity is independent
(a trusted release manifest, not a digest the table itself carries); tables load only when verification is
requested (no cost to import, training or inference); a missing, corrupted, incompatible or substituted table fails
in words. A measured demonstration shows that changing one verify fixture rebuilds no product library. The verify
runner stays in the front library for now; it moves only if it measurably raises installed size, import latency,
memory or product compile time.

