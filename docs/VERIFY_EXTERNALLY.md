# Verify Mojolearn's identity claims yourself

Four recipes at four costs. Each ends in a verdict you can read without trusting a sentence in this repository.
What each one proves, and what it does not, is stated beside it.

Recipes 1 to 3 end in a comparison against references we recorded, so they rest on our records being honest.
Recipe 4 does not, and it is the strongest evidence here: two people who have never met run the shipped verifier on
their own machines and compare with us absent. Read it even if you only ever run Recipe 1.

The claim under test: in `identical` mode, every lane of the core verify (one per public estimator and one per public
function with a conformance case, plus the lanes for paths those do not reach) gives the same digest on every
column: the CPU, Apple, NVIDIA and AMD GPUs. A lane's digest covers the fitted state an estimator keeps, or the result
a call or function returns. The lanes, their inputs and their references ship in the package you install, as data
files beside its models (`verify_index.rows`, `verify_table_<unit>.rows`), generated from `src/core/schema/` and
`src/core/verify_references/`; a release compiles the index's sha256 into the library, which refuses tables changed
after it. A configuration no lane runs is not inside the claim.

## Recipe 1, no GPU, free: your CPU against the recorded references

```sh
python3 -m pip install mojolearn==<version>
python3 -m mojolearn verify --json-out mine.json
```

On a machine with no supported GPU, the CPU library runs every lane and compares each digest with its recorded
reference. The references are recorded from the CPU column, and every GPU column is checked against the same values
before a release is published.

What a green run proves: your CPU reproduces the recorded bits for every lane. What it does not: anything about the
GPU columns themselves.

## Recipe 2, one supported GPU: reproduce one column

Use hardware supported by the selected package, as listed in [SUPPORT_MATRIX.md](../SUPPORT_MATRIX.md).

```sh
python3 -m pip install mojolearn==<version>
python3 -m mojolearn env                        # the library, column, vendor and mode this process selected
python3 -m mojolearn verify --json-out mybox.json
```

The installed package loads the `identical` library for the GPU it finds and runs every lane on it.

Reading the result. The run prints one line per lane and ends with its verdict:

| verdict | exit | meaning |
|---|---|---|
| `VERIFIED` | 0 | every lane gave its recorded digest (a lane the column does not serve is listed as such and is no failure) |
| `MISMATCH` | 1 | a lane's digest differs from its reference, or (with `--repeats`) a lane gave two different digests: a finding; keep the JSON and open an issue with it and the output of `python -m mojolearn env` |
| `CANNOT RUN` | 4 | a lane was refused on this machine; its message says why |
| `NO REFERENCE` | 5 | a lane has no recorded reference in this library |

A run with a usage error exits 2.

What it proves: the installed library's bytes on your box reproduce the recorded bits for every lane. What it does
not: other configurations or shapes, the `fast` mode (which makes no identity promise), or architectures the
package does not carry.

## Recipe 3, three vendors: compare the columns directly

Run Recipe 2 on one box of each kind, then compare the documents pairwise on any machine:

```sh
python3 -m mojolearn verify --compare apple.json nvidia.json
python3 -m mojolearn verify --compare nvidia.json amd.json
```

`--compare` runs nothing. Every lane is `AGREE` (the same digest), `DIFFER`, or `INCOMPARABLE` (in one document only,
or without a digest on one side); the two provenance blocks are printed side by side with whether the documents come
from different columns or vendors. It exits 1 when a lane differs. The Apple column needs a physical Mac; hosted
macOS virtual machines have no Metal.

## Recipe 4, no GPU, free: two strangers compare their own documents

This is the only recipe we are not part of. Two people who have never met each run the shipped verifier on their own
machine, swap one file by any means, and compare. Nothing we wrote is an input to the answer except the code they
both installed from PyPI.

```sh
# 1. each party, on their own machine, on their own hardware
python3 -m pip install mojolearn==<version>
python3 -m mojolearn verify --json-out mine.json

# 2. SEAL IT BEFORE YOU SEE THEIRS. This writes a random nonce into the document and prints a 64-character
#    commitment over its cells, its provenance, its contract and its verdict. Publish that line anywhere, by any
#    means, BEFORE the exchange.
python3 -m mojolearn verify --commitment mine.json

# 3. EXCHANGE THE TWO COMMITMENT LINES. Not the documents yet.

# 4. answer the challenge those two lines hash to. This reruns your document's lanes with their inputs moved by an
#    amount neither of you could have known before step 3, and prints a SECOND line. Publish that one too, still
#    before the documents are exchanged.
python3 -m mojolearn verify --challenge mine.json --challenge-from <your line> <their line>

# 5. now swap the documents, nonces included: email, a gist, a USB stick

# 6. either party, on any machine; this step runs nothing
python3 -m mojolearn verify --compare mine.json theirs.json \
    --commitment-a <the line you published> \
    --commitment-b <the line they published> \
    --challenge-commitment-a <your second line> \
    --challenge-commitment-b <their second line>
```

**Step 2 is not optional ceremony.** Without it, whoever receives the other's file first can paste its digests into
a document carrying their own provenance, and the comparison reads a clean `AGREE` across two "independent" machines.
A party who has published a commitment cannot copy, because what they were bound to was fixed before there was
anything to copy from. `--compare` checks each published line against its document (`MATCH` or `MISMATCH`); a
comparison run without the lines is not an error, and it is labelled a weaker result.

**What a commitment does not prove is that a document came from a run.** The library carries the expected digest of
every lane, so a party could write a well-formed document from those references and commit to it without executing
anything. A commitment on its own is evidence about order, not about execution.

**Steps 3 and 4 close that.** The challenge is

    challenge = sha256("mojolearn.core-verify-challenge.v1\n" || min(c_a, c_b) || "\n" || max(c_a, c_b) || "\n")

over the two commitments published in step 2. Neither party can compute it before both are published, neither
controls it alone, and checking it needs no network and no third party. Step 4 reruns the document's own lanes with
each lane's first input word moved by 1 to 255 units derived from the challenge (and further, by a fixed rule, where
the lane's digest does not move with them), and appends the answers to the document. Those digests are in no reference the library carries and could not have been written before step 3.
`--compare` is peer to peer and reads no reference, so such lanes can be compared there and nowhere else.

The second published line, in step 4, is not ceremony either. Two honest challenge responses are identical, which is
what makes them comparable, so a response nobody was bound to could be copied out of the other party's file by
whoever receives it first. The challenge commitment binds each party to their response before the exchange.

**What this does not close, stated plainly.**

1. **It does not prove two people.** One party with one machine can play both sides and publish all four lines in
   the right order. Two parties being two parties is established outside the software or not at all.
2. **Whoever publishes their commitment last can steer the challenge.** A reseal draws a fresh nonce and costs
   nothing, so the second publisher can grind commitments until the challenge is one they like. Every candidate
   challenge still has to be run before it can be answered, but the challenge is not an unbiased draw. If that
   matters to you, publish first.
3. **It proves execution of what it covers.** The challenge runs the document's whole lane set with one moved input
   per lane; it says nothing about inputs no lane runs.

What it proves: two machines neither of us controls computed the same bits for every lane both ran. What it does
not: anything about a lane only one side ran (that is `INCOMPARABLE`, not a pass), and nothing at all when a lane
differs. The output also says whether the two documents come from different columns or vendors; agreement between
two runs of the same column shows repeatability, not cross-hardware identity.

## Smaller checks

- `python -m mojolearn env` prints the loaded library's version, numeric mode, column, vendor and schema, without
  running a lane.
- `python -m mojolearn verify --report` lists the references the library carries and the lanes they back, without
  running anything.
- `python -m mojolearn verify --tamper-test` shows that the verify can fail: each lane runs untouched and with its
  first input word moved by one unit in the last place (further where the operation drops that unit), and passes only if
  the first matches and a moved run differs.
- `python -m mojolearn verify --cross-check quick|default|all` on a GPU column asks the same lanes of the CPU
  library and compares them lane by lane.

## What "identical" does and does not claim

`identical` covers the configurations the lanes run. A parameter value that selects a different kernel and is not run
by any lane is outside the claim until a lane runs it. The `fast` mode makes no repeatability promise. Unsupported
parameters are refused by name rather than run a different algorithm quietly.
