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
| statsmodels, statsforecast, Hugging Face, Prophet, PyKrige, shap forms | done 2026-12-28 (lane w1045), read side by side | `OTHER_REFERENCES_ALIGNMENT_2026-12-28.tsv` |
| Every public name after the 0.9.2 wave, compared by a program with the installed references | 2026-12-29 (lane w1104): 5,526 rows judged by group; what is open is marked OPEN there | `PROBED_ALIGNMENT_2026-12-29.tsv` |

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

## Decisions (Andrew, 2026-12-21, third review: "absolutely would not rush 0.9.2"; depth before further expansion)

SciPy and NumPy (the audit's D1-D8):

| Question | Decision |
|---|---|
| Linear algebra | follow SciPy's conventions |
| FFT | follow SciPy's signatures |
| Module locations | move functions to their corresponding SciPy modules (no alias kept) |
| Frozen distributions | add them |
| Duplicate bf16 functions | consolidate, after the rounding difference is resolved |
| Additional signal functions | keep them |
| `linprog` | work toward the HiGHS default; `'simplex'` stays the explicit method until HiGHS is properly served |
| `RandomStream(seed=None)` | the fixed seed 0 (2026-12-22; was fresh entropy) |

`minimize`: L-BFGS-B supports bounds by design; our refusing them is an implementation deficiency to fix, not a
difference to document.

PyTorch (the audit's D1-D6):

| Question | Decision |
|---|---|
| Construction | option D: declarations and the builder, one native representation, one canonical style per language |
| `nn`, `nn.functional`, `nn.init`, `optim` modules | yes |
| `compile` | renamed `configure` |
| Real `torch.nn` layer objects | interoperability stays within the whole-model adapter |
| `batch_first` | both served; the default matches PyTorch's |
| The two convolution bodies | measure both before removing either |

Incorrect behaviour and intentional difference are different things and get different priorities: an optimizer
that silently updates copies is a defect; Glorot initialization is mathematically legitimate and is a documented
difference (or a default to align), never an emergency.

## Order of the fixes, after the branch compiles

1. PyTorch defects, in this order: optimizers silently updating copies of parameters; transposed linear weights;
   cross-entropy weighting and `ignore_index`; gradient accumulation; learning-rate schedules and positional
   arguments.
2. SciPy / NumPy: the two wrong answers (`bootstrap` defaults, `solve` on a singular matrix), then `qr`, `minimize`
   bounds, `cumsum` / `cumprod` dtypes, `fft`'s signature, the module moves, Mojolearn's parameters out of positional
   slots, frozen distributions, bf16.
3. The 12 scikit-learn estimators that refuse parameters which change the mathematics.
4. Only then new capabilities, in the capability audit's order.

## Before alignment is called complete

- The 78 unaudited PyTorch (Session) operations are audited (lane w595).
- NaN, infinity, empty inputs, ties and dtype behaviour are read for every row marked "not read" (lanes w595, w596).
- Native fault tests are reconciled with verify coverage BEFORE any fault arm is added, so nothing is tested twice
  (lane w597: one table of every name with its verify lane, its verify fault arm and its native-check arm).
- Actual training behaviour is tested against pinned reference fixtures (loss curves and final weights of small
  models under each optimizer, pinned offline from PyTorch; judged in verify with fault arms).
- Every intentional compatibility difference is documented in the public docs, per name.
- A migration guide lists renamed functions, moved modules and changed defaults (0.9.1 -> 0.9.2).

## Related plan (2026-12-22)

Cross-language GPU buffer interoperability, the data transformations still done in Python, device copies and
synchronization, and equivalent framework workflows in every language: `CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md`
(Andrew: "i do not want to lose this plan"). It follows the alignment defects in the order of work.

