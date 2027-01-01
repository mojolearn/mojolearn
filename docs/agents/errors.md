# Errors: act on the identifier

An error's sentence is for people and may change. Its identifier is for programs and does not. Every error of the library has
these fields:

| Field | Content |
|---|---|
| `error` | the identifier |
| `operation` | what was called: `linalg.solve`, `Ridge`, `Ridge.fit` |
| `argument` | the argument the error names |
| `reason` | the sentence |
| `supported` | what is taken instead: an argument's values, the arguments with a derivative, the device that runs it |
| `see` | the command that says more |
| `given` | the value the call gave, or its type where that is what is wrong |
| `nearest` | the accepted word nearest to the one given; for an argument the operation does not have, the one it has |
| `instead` | the operation to call instead, where the error names one |

A field the error does not state is empty (`None` in Python).

```python
import mojolearn as ml

try:
    ml.catalog.search("ridge", device="gpuu")
except ValueError as e:
    print(e.code, e.details["argument"])        # INVALID_ARGUMENT device
    print(e.details["supported"])               # 'gpu' and 'cpu'
    print(e.details["nearest"])                 # gpu
```

To repair a call: take `nearest` when there is one, else a value of `supported`, else read what `see` prints.

In Python `e.code` is the identifier and `e.details` the fields, and the exception's class is the one the reference library
raises. The other languages give the same identifier and fields with their own errors; the `conventions` of
`mojolearn describe PATH --language NAME` say how to read them. A refused command prints them as a JSON object with `--json`.

## The identifiers

| Identifier | Meaning | What to do |
|---|---|---|
| `INVALID_ARGUMENT` | an argument's value, type or shape is not one the operation takes | describe the operation and use `supported` |
| `UNSUPPORTED_OPERATION` | the operation does not exist here, or not for this request | search for another; compare versions with `mojolearn installed` |
| `NO_DEVICE_FORM` | the operation or this installation does not run on the device asked for | use the device in `supported` |
| `UNSUPPORTED_GRADIENT` | a backward needs a derivative the operation has no rule for | learn an argument in `supported`, `detach` a constant, or write a rule with `custom_op` |
| `NOT_CONVERGED` | an iteration ended without reaching its tolerance | scale the problem, improve the start, allow more iterations |
| `OUT_OF_MEMORY` | the answer or its working memory does not fit | split the work into smaller batches |
| `NOT_FITTED` | the estimator has to be fitted before this call | call `fit` |
| `NO_VERIFICATION_EVIDENCE` | there is no recorded reference to verify against | report the result as unverified |
| `INTERNAL` | the library met a condition it does not expect | report it with the smallest program that shows it |
| `IO_ERROR` | a file or a connection could not be opened, read or written | check the path and the permissions |
| `WRONG_STATE` | the object is closed, in use, or an earlier call is missing | check the order of calls |
| `VERIFICATION_FAILED` | a check ran and its results disagree | keep the evidence and report it |
| `LIBRARY_NOT_FOUND` | the program could not find or load the library; `searched` says where it looked | install the package, or name the library's directory in `MOJOLEARN_LIB_DIR` |

Warnings are separate. A fit that stopped at its iteration limit, or a value that was adjusted, is told as a warning of the
language, and the call still answers. A warning has the same fields: in Python `w.code` and `w.details` of the warning caught.
`NOT_CONVERGED` is the identifier of a fit that stopped early; a warning about none of these conditions has none. The iterative solvers of `sparse.linalg` return a status beside the solution: 0 is
success.
