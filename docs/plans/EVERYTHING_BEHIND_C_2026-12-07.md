# Everything behind the C interface (Andrew, 2026-12-07)

The rule (AGENTS.md "One release carries every improvement in progress"): the next release does not ship until every
public operation is Mojo code in the core, exposed through the C interface, and generated from the manifest into
every adapter (C, C++, Python, R, Rust, Go, Julia, Mojo, MATLAB). An adapter computes nothing. Each operation has a
CPU and a GPU column, a light verify lane inside the core, a digest by the core digest, and a fault injection.

## Where it stood this morning

`docs/plans/PYTHON_ADAPTER_PARITY.md` (generated; `python3 tools/ops/python_adapter_parity.py`) is the measure: 938
public names of the old Python package; 398 served through C with nothing lacking; 290 served with something
lacking (a method such as save / load / check, an attribute, a method argument, a return form); 250 not served.

## The lanes (all launched 2026-12-07, in parallel; briefs in `~/mojolearn-evidence/briefs-20261207/`)

| lane | what it puts behind C | design |
|---|---|---|
| nn1 | ops.Session and every session operation, programs, batch sources, imported programs, gradcheck (composition) | C_LIBRARY_NN_SURFACE.md 14 |
| nn2a | Sequential and its layer methods, UNet, LanguageModel, the standalone layers, SCVI | same |
| nn2b | optimizers, schedules, Generator, the 21 training and import functions | same |
| nn3 | Mamba 1 / 2 / 3 and Transformer blocks, decode sessions, state records | same |
| lm1 | tokenizers, vocabulary training, corpora | same |
| lm2 | the byte language-model trainers, inference, checkpoints | same |
| lm3 | Hugging Face causal models, safetensors, catalog | same |
| p1a | parallel_classical (22 multi-GPU functions) | C_LIBRARY_PASS3_SPEC.md 7 |
| p1b | the other multi-GPU modules and the four multi-GPU classes | same |
| p1c | cross_vendor coordination, the parallel LM trainer and causal model, distributed / partitioned programs | same |
| causal | the causal family (17 names) | same |
| mlpseq | MLP partial_fit and list attributes, the sequence estimators' refused values | same |
| misc-a | cross-validation functions, conformal classes, explainers, host and imported tree models, optimize | NOT_IN_C.txt |
| misc-b | mixed-model results and families, AFT fitters, result classes, idwt, lowbit.pack, run names (check, digest, recipe) | NOT_IN_C.txt |
| lack-a, lack-b | everything the 290 served names lack | the parity table's last column |
| sparse | sparse input through C | C_LIBRARY_SPARSE_INPUT.md |
| verify-cover (merged) | verify lanes for the estimators and functions that had none: 638 lanes | core/core_verify.mojo |

Then, in order: one WIRE lane (the shared files: header, families, routes, generators, adapter templates and
runtimes); one audit-and-fix lane per build lane (Care: nothing added per call or per step; reversions); the
orchestrator's compile rounds; CPU build and smokes; the CPU verify references; the NVIDIA and AMD builds and their
smoke, verify, cross-language identity and fault-injection runs on rented GPUs (two GPUs for the multi-GPU cases).

## Done when

The parity table shows every public name served with an empty last column (or one sentence saying why a name is a
Python idiom of the adapter and not an operation); the verify coverage has a lane for every estimator and function;
every lane MATCHES its CPU reference on NVIDIA and AMD; the fault runner sees every injection move its digest.
