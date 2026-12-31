# When a call fails

Every error of the library has a stable identifier beside its words, and these fields: `error`, `operation`, `argument`,
`reason`, `supported`, `see`. In Python they are `e.code` and `e.details`; `languages/<language>.md` says how the others give
them; the command line prints them with `--json`. Decide by `error`. Run what `see` says.

| `error` | What it says | Do |
|---|---|---|
| `INVALID_ARGUMENT` | a value, type or shape the operation does not take | describe the operation; use `supported`; compare the array's shape and type with the parameter's |
| `UNSUPPORTED_OPERATION` | the operation is not here, or not for this request | search again; check the version with `mojolearn installed` |
| `NO_DEVICE_FORM` | it does not run on the device asked for | run it on the device in `supported`, or install that GPU's library |
| `UNSUPPORTED_GRADIENT` | a backward needs a derivative that has no rule | see [autograd.md](autograd.md); `supported` has the arguments with a rule |
| `NOT_CONVERGED` | an iteration ended before its tolerance | scale the data, start nearer, allow more iterations; do not only loosen the tolerance |
| `OUT_OF_MEMORY` | the answer or its working memory does not fit | smaller batches, fewer paths or rows at once |
| `NOT_FITTED` | the estimator was not fitted | call `fit` first, on the object you use |
| `WRONG_STATE` | closed, in use, or an earlier call is missing | check the order of calls and the session's life |
| `IO_ERROR` | a file or connection could not be opened, read or written | check the path and its permissions |
| `NO_VERIFICATION_EVIDENCE` | no recorded reference to verify against | say that it is unverified |
| `VERIFICATION_FAILED` | a check ran and its results disagree | report it with `mojolearn verify --json-out FILE`; do not retry until it passes |
| `LIBRARY_NOT_FOUND` | the program found no Mojolearn library, or could not load it | look at `searched`, the places it tried; install the package, or name the directory in `MOJOLEARN_LIB_DIR` |
| `INTERNAL` | a condition the library does not expect | make the smallest program that shows it and report it |

## Often seen

- **A function was refused.** The library never calls back into your language. Capture the function as a `Program`; see
  [composition.md](composition.md).
- **"is not in the user-model language".** A program given to a solver holds an operation the solver does not run. The words
  list those it does; rewrite the program from them, see [composition.md](composition.md).
- **A result is `(value, info)`.** The iterative solvers answer a status instead of an error. Test `info == 0`.
- **The answer came from the CPU on a machine with a GPU.** `mojolearn env` says which library is loaded.
  `MOJOLEARN_LIB_NAME` names another.
- **`describe` and the library disagree.** `mojolearn installed` shows `catalog_matches_library` false: reinstall the package.
- **Warnings are not errors, and are not noise.** A fit that stopped at its iteration limit says so in a warning,
  whose identifier is `NOT_CONVERGED` (`w.code` in Python, `w.details` the fields). Report it.
