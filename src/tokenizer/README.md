# Byte-level BPE tokenizer

`encode` and `decode` for byte-level BPE, in Mojo, over a vocabulary the
caller supplies or trains with `BpeVocabularyTrainer`. mojolearn ships no
vocabulary and tracks no tokenizer data file (2026-09-15).

The class is `BpeTokenizer` (the Mojo struct and the Python class alike).
Its old public name stays importable as a deprecated alias of the same class
(src/core/schema/lm_tokenizer.json; kept because a user may already call it).

NAMES. No identifier, file, comment or error in the tokenizer names a model or
a model family; a name says what the thing does. The split patterns with a
fast body are named by their property (`impl/pretokenize.mojo`:
`PATTERN_SPACE_LED`, `PATTERN_CASELESS_DIGITS3`, `PATTERN_CASELESS_DIGIT1`;
`encoding.mojo` `SPACE_LED_PAT_STR`, `END_OF_TEXT`). Kept, because a user may
already pass them: the public spellings of the `pattern` argument
(src/core/schema/imports/tokenizers.json) and the deprecated class alias. Step
kinds keep the format's own names (`BertNormalizer`, `RobertaProcessing`, ...),
which is how a file spells them. Test data may name the published file it
came from.

## One cut path, compiled

Pre-tokenization (cutting text into the pieces BPE merges inside) runs in
Mojo for every file:

| door | cuts | merges |
|---|---|---|
| `BpeTokenizer` (`encoding.mojo`) | the space-led pattern | `impl/bpe.mojo` |
| `mojolearn.models.Tokenizer` fast tables (`vocab.mojo`) | the three patterns with a fast body (`impl/pretokenize.mojo::pretokenize_pattern`) | `impl/bpe.mojo` |
| `mojolearn.models.Tokenizer`, any other file (`pipeline.mojo`) | the file's pre-tokenizer steps, the general regex engine (`impl/regex.mojo`) | the file's model step |

The vocabulary checks are `impl/vocab_build.mojo`.
`BpeVocabularyTrainer` and `train/bpe_train.mojo` cut with the space-led
pattern, so a vocabulary WE train is a space-led-pattern vocabulary.

```mojo
from tokenizer.encoding import load_bpe_tokenizer_from

var tok = load_bpe_tokenizer_from("ranks.tsv")   # rank<TAB>hex lines
var ids = tok.encode("hello world", False)
var back = tok.decode(ids)
```

From Python, `mojolearn.BpeTokenizer.from_files(encoder_json, vocab_bpe)`
loads the two-file format (token spellings and the merge list), which users download themselves;
`BpeTokenizer(ranks_file)` and `from_token_bytes(tokens)` load a rank table.
`BpeTokenizer()` with no vocabulary refuses by name.

## Verify

```bash
pixi run check-tokenizer
```

The task writes `build/tokenizer_synthetic/` with
`tools/oracle/tokenizer_synthetic.py`: a synthetic vocabulary mojolearn
trains itself (the 256 byte tokens plus 256 merges learned from a
deterministic corpus) and 22 cases whose ids come from that module's second,
pure Python encoder of the same algorithm. The check asserts EXACT id-sequence
equality and byte-exact decode round trips; there is no tolerance and no
skipped case, because an id is an index into an embedding table and a
tokenizer that is nearly right is wrong.

## What the property is, and what it is not

This is integer and table work: a byte buffer, three Unicode range tables, a
hash probe and an argmin over small integers, with no floating-point
arithmetic on the host or in the GPU kernels (`gpu/`). What can actually be
wrong, and is therefore asserted, is that the algorithm is the one stated
(the checks below) and that the GPU kernels give the host's ids and the host's
trained vocabulary (`checks/native_tests/bpe_gpu_identity.mojo`,
`corpus_gpu_identity.mojo`).

## The pieces

| file | what it holds |
| --- | --- |
| `encoding.mojo` | the public surface: `load_bpe_tokenizer_from`, `encode`/`encode_bytes`, `decode`/`decode_bytes`, `token_spelling`, and the `<|endoftext|>` rule |
| `impl/byte_unicode.mojo` | the format's byte-to-unicode bijection, built from the recipe: 188 printable Latin-1 fixed points, the other 68 bytes at U+0100..U+0143 |
| `impl/unicode_class.mojo` | `\p{L}`, `\p{N}` and `\s` as binary searches over range tables, the pinned Unicode version and table sha256, plus the UTF-8 decoder |
| `impl/pretokenize.mojo` | three byte-level cuts, written out by hand (the GPU kernels have the same rule); any other pattern is `impl/regex.mojo`'s |
| `impl/ranks.mojo` | a rank file as a raw-byte-keyed open-addressing table plus the id -> bytes table `decode` reads |
| `impl/bpe.mojo` | the merge loop: repeatedly merge the adjacent pair of lowest rank |
| `checks/tokenizer_check.mojo` | THE GATE |
| `checks/json_lite.mojo` | just enough JSON to read the fixture. Not a JSON library |
| `tools/oracle/tokenizer_synthetic.py`, `tools/oracle/tokenizer_bpe_trainer.py` (repository root) | the standalone Python oracles the two gates hold the Mojo encoder and trainer to (standard library only; test tooling, never product code) |
| `tools/tokenizer/gen_unicode_table.sh`, `tools/tokenizer/gen_unicode_categories.py` (repository root) | generate `impl/unicode_table_generated.mojo` (not tracked) at build time; `--check` writes nothing and compares |

`NOT_IMPLEMENTED.tsv` lists what is deliberately absent.

## A tokenizer.json is a pipeline

`models.Tokenizer` reads a Hugging Face `tokenizer.json` as its steps and runs them in the file's order, any step after
any other (`pipeline.mojo`; the reader `pipeline_json.mojo`; the values steps pass `step_types.mojo`; the model's
vocabulary `token_model.mojo`). No file is recognized by its name, its size or its layout. The steps of the two sections
after this one belong to the same list.

`encode_batch(texts)` and `decode_batch(batch)` give, item for item, what `encode` / `decode` give one item at a time
(`transformer/hf_tokenizer_core.mojo` `hf_tok_encode_batch` / `hf_tok_decode_batch`): the items shared among the host's
cores, or one device call per item on a GPU library's device form; the order is kept and a refusal names the item.

| step | options | module |
| --- | --- | --- |
| normalizer `NFC`, `NFD`, `NFKC`, `NFKD` | none | `normalize_steps.mojo`, over `impl/unicode_nfc.mojo` |
| normalizer `Lowercase` | none | `normalize_steps.mojo` |
| normalizer `Strip` | `strip_left`, `strip_right` | `normalize_steps.mojo` |
| normalizer `Prepend` | `prepend` | `normalize_steps.mojo` |
| normalizer `Replace` | `pattern` (`String` or `Regex`), `content` | `normalize_steps.mojo` |
| normalizer `ByteLevel` | none | `normalize_steps.mojo` |
| `added_tokens` | `content`, `special`, `normalized`, `single_word`, `lstrip`, `rstrip` | `added_tokens.mojo` |
| pre-tokenizer `ByteLevel` | `add_prefix_space`, `use_regex` (`trim_offsets` moves offsets only) | `pre_steps.mojo` |
| pre-tokenizer `Split` | `pattern` (`String` or `Regex`), `behavior` (`Removed`, `Isolated`, `MergedWithPrevious`, `MergedWithNext`, `Contiguous`), `invert` | `pre_steps.mojo` |
| pre-tokenizer `Digits` | `individual_digits` | `pre_steps.mojo` |
| pre-tokenizer `CharDelimiterSplit` | `delimiter` | `pre_steps.mojo` |
| pre-tokenizer `UnicodeScripts` | none; scripts from the library's own table (`impl/scripts_table.mojo`, `tools/tokenizer/gen_scripts_table.py` from its scripts.rs) | `pre_steps.mojo` |
| pre-tokenizer `FixedLength` | `length` | `pre_steps.mojo` |
| model `BPE` | `vocab`, `merges`, `unk_token`, `fuse_unk`, `byte_fallback`, `continuing_subword_prefix`, `end_of_word_suffix`, `ignore_merges` | `bpe_model.mojo` |
| model `WordLevel` | `vocab`, `unk_token` | `wordlevel.mojo` |
| decoder `ByteLevel`, `ByteFallback`, `Fuse` | none | `decode_steps.mojo` |
| decoder `Replace` | `pattern`, `content` | `decode_steps.mojo` |
| decoder `Strip` | `content`, `start`, `stop` | `decode_steps.mojo` |
| decoder `BPEDecoder` | `suffix` | `decode_steps.mojo` |
| decoder `CTC` | `pad_token`, `word_delimiter_token`, `cleanup` | `decode_steps.mojo` |
| any `Sequence` | its steps in order | `pipeline_json.mojo` |

Regular expressions are Oniguruma's default syntax (`impl/regex.mojo` lists what is served). The time of a match is at
most proportional to (program length) x (text length), for any pattern and any text.

Refused, by name: `model.dropout` above 0 (it makes encoding random); in a `Regex`, back references and subexpression
calls, conditionals, the absent operator, `\K`, `\G`, `\X`, `\y`, raw bytes above `\x7F`, lookbehind of no fixed length,
options other than `i`, `m`, `x`, block and age properties, and counted repeats that expand past 400,000 instructions;
an unknown character when the vocabulary lacks the file's `unk_token` (the library's encode fails there too). A file's
`truncation` and `padding` are not applied: they belong to a call.

**The byte-level body.** A file whose steps are, one by one, what the byte-level tables compute (`vocab.mojo`,
`gpu/vocab_gpu.mojo`) runs on them, on a GPU library on the device; `transformer/hf_tokenizer_core.mojo` states the
property of each step that decides it. Every other file runs on the pipeline, on the host's cores, a text's pieces
shared among them; on a GPU library the WordPiece form below runs its steps after the text cleaning on the device.
`checks/native_tests/tokenizer_pipeline_check.mojo` holds the two bodies to the same ids and the pipeline to the
library's answers for composed files of every step and option.

## Steps of a tokenizer.json: WordPiece and the steps beside it

| step | options | module |
| --- | --- | --- |
| model `WordPiece` | `vocab`, `unk_token`, `continuing_subword_prefix`, `max_input_chars_per_word`, all required; a model without `type` that has the four | `wordpiece.mojo` |
| normalizer `BertNormalizer` | `clean_text`, `handle_chinese_chars`, `lowercase` (required), `strip_accents` (absent or null follows `lowercase`) | `text_normalize.mojo` |
| pre-tokenizer `BertPreTokenizer` | none | `split_pretokenize.mojo` |
| pre-tokenizer `Whitespace` | none | `split_pretokenize.mojo` |
| pre-tokenizer `WhitespaceSplit` | none | `split_pretokenize.mojo` |
| pre-tokenizer `Punctuation` | `behavior` (`Removed`, `Isolated`, `MergedWithPrevious`, `MergedWithNext`, `Contiguous`) | `split_pretokenize.mojo` |
| decoder `WordPiece` | `prefix`, `cleanup`, both required | `wordpiece_decoder.mojo` |
| post-processor `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`, `ByteLevel`, `Sequence` | the templates `single` and `pair` with type ids and `special_tokens`; `cls`, `sep` | `post_process.mojo` |

Refused: a `WordPiece` piece that needs an `unk_token` the vocabulary does not hold, a template that names a special
token `special_tokens` lacks, and a `Sequence` whose second template is given more than two sequences (Hugging Face
refuses each of these too).

The "other", nonspacing mark and punctuation classes of these steps are the lists of the Rust crate Hugging Face
calls (`unicode_categories` 0.1.1), in `impl/category_lists_table.mojo` (tracked; `tools/tokenizer/gen_category_lists.py`
writes it from the crate's source), not the pinned Unicode database. `checks/native_tests/wordpiece_check.mojo`
checks the steps.

On a GPU library a file whose model is `WordPiece` and whose pre-tokenizer steps are these four (any number, any
order) runs as the byte-level BPE files do there: the text cleaning (normalizer steps, added tokens) on the host's
cores, the pre-tokenizer and the model on the device (`gpu/wordpiece_gpu.mojo`, chosen by the steps' properties in
`wordpiece_route.mojo`), and decode on the device when the decoder is `WordPiece` or none.
`checks/native_tests/wordpiece_gpu_identity.mojo` compares the device with the host on every GPU column. Every other
pipeline runs on the host's cores in every library.

The normalization forms (`NFC`, `NFD`, `NFKC`, `NFKD`, and the decomposition of `BertNormalizer`'s strip_accents)
stop at Unicode 9.0, the tables of the crate Hugging Face normalizes with (unicode-normalization-alignments 0.1.12):
a character assigned later has no class, decomposition or composition there (`impl/unicode_nfc.mojo`
`NORMALIZATION_UNICODE_LIMIT`, the Age rows of `impl/unicode_properties_table.mojo`).

## Steps of a tokenizer.json: Unigram and the steps beside it

| step | options | module |
| --- | --- | --- |
| model `Unigram` | `vocab` ([token, score] list), `unk_id` (or null), `byte_fallback` | `unigram.mojo` |
| pre-tokenizer and decoder `Metaspace` | `replacement` (any one character), `prepend_scheme` (`always`, `first`, `never`), `split`; the older `add_prefix_space` and `str_rep`; `first` by the reference's rule, the original span of a piece's first byte, after any normalizer (each piece's lead: `step_types.mojo` THE LEAD, `pipeline.mojo` `normalizer_lead`) | `metaspace.mojo` |
| normalizer `Precompiled` | `precompiled_charsmap` | `precompiled.mojo`, over `impl/grapheme.mojo` |
| normalizer `Nmt` | none | `nmt_accents.mojo` |
| normalizer `StripAccents` | none | `nmt_accents.mojo` |

Refused: `Metaspace` with `add_prefix_space` false beside any `prepend_scheme` but `never`, the default `always`
included, and with a null `prepend_scheme` (Hugging Face refuses the file too), and a text with an unknown character
for a `Unigram` model whose `unk_id` is null (Hugging Face's encode fails there).

The Unigram search adds Float64 scores and runs on the host's cores in every library, CPU and GPU: some GPUs have no
Float64, and the rounding of the sums decides ties. `impl/unicode_ranges.mojo` holds the properties Python's
`unicodedata` does not give: the grapheme cluster tables at Unicode 16.0.0 (the library's unicode-segmentation
1.12.0), and General_Category Mark at Unicode 9.0.0 for `StripAccents` (the library's
unicode-normalization-alignments 0.1.12). That mark table is the one Unicode 9.0 rule not read from the Age rows the
normalization forms use: three characters assigned by 9.0 changed General_Category since, so today's Mark ranges cut
at Age 9.0 are not 9.0's Mark set. `checks/native_tests/unigram_steps_check.mojo` checks all of it.

## The trainer (2026-09-16)

`tokenizer/train/` BUILDS a vocabulary; everything above APPLIES one.

```bash
mojo run -I . tokenizer/train/train_main.mojo OUT 32000 2 corpus1.txt corpus2.txt
```

writes `OUT.ranks.tsv` (ours) and `OUT.tokenizer.json` (what Hugging Face
`tokenizers` loads). From Python,
`mojolearn.tokenizer.BpeVocabularyTrainer(vocab_size=32000).train(documents)`.

| file | what it holds |
| --- | --- |
| `train/bpe_rule.mojo` | the rule, written once for the host and the GPU: which pair wins, where it merges, when training stops, where a document may be cut |
| `train/bpe_train.mojo` | the host trainer, on every core: count adjacent pairs, merge the winner, repeat |
| `gpu/bpe_train_gpu.mojo` | the same training on the GPU, every vendor, the corpus read in parts |
| `train/emit.mojo` | the two output formats, both hand-rolled so two implementations can agree byte for byte |
| `train/train_main.mojo` | the command line |
| `checks/trainer_check.mojo` | THE GATE |

**What the property is.** Training runs on the library's device: on every core
of the host, or on the GPU. **The same corpus and config produce the same
vocabulary bytes on every CPU, at every worker count, and on every GPU
vendor.** It rests on three things: a total order on the selection (highest
count, then smallest `(left_id, right_id)`), parallel results that are only
integer sums or the maximum of that order, so no split and no order of arrival
can reach them, and no float anywhere.

**One very long word** (a genome on one line, one repeated letter) is cut into
parts of 1024 bytes that different workers, or GPU threads, train on at once;
the rule and its proof are in `train/bpe_rule.mojo`. Encoding does not slow down
on such a word either: the host merges a pre-token above 64 bytes with a heap
(`impl/bpe.mojo`), the GPU one above 512 bytes in parts (`gpu/bpe_gpu.mojo`).
No GPU thread's work grows with the text, so no input runs into a driver's time
limit (`checks/native_tests/bpe_long_word.mojo`, `bpe_gpu_identity.mojo`). The GPU
merges a long word in rounds. A table enters them only when every merge ranks
above the merges its two parts need (`impl/ranks.mojo` `ranks_rise`, read once at
load, linear in the merges): a round of rank r then makes only pairs of rank above r,
so each round's rank is above the last and the rounds are at most the distinct ranks
the long words merge (and at most their bytes, since each round merges a pair). Every
other table (no trained one) is encoded on the host's cores, the heap's n log n, on
every library: `models.Tokenizer` runs such a file on the pipeline, `BpeTokenizer`
and `lm_corpus` on the host body (`bpe_long_word.mojo`, `bpe_gpu_identity.mojo`).

**How it is held.** `pixi run check-bpe-trainer` trains the same corpora in
Mojo and in an independent Python implementation of the same stated algorithm
(`tools/oracle/tokenizer_bpe_trainer.py`) and requires **identical bytes** in both
formats. `sabotage/coverage_bpe_merge_ties_cpu.patch` reverses the tie-break and the
trainer's verify tests must FAIL with it; the gate also asserts `n_ties_broken > 0`, because a tie-break the
fixture never reaches cannot be broken and the sabotage would be inert.
Evidence, per axis, is `bench/results/bpe_trainer/README.md`.

## The pre-tokenizer, which is where the difficulty is

```
'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s
```

Seven alternatives, tried IN ORDER at each position (leftmost-first, not
leftmost-longest). Three things in it change the output and are easy to get
wrong:

1. **The quantifiers are possessive.** That only bites inside alternative 5,
   `\s++$`: the maximal whitespace run is taken and never given back, so the
   alternative either reaches end of text or fails as a whole.
2. **`\s+(?!\S)` is not possessive and does backtrack**, so it matches a
   whitespace run MINUS ITS LAST CODEPOINT whenever a run of two or more is
   followed by a non-space. That last space then joins the following word
   through alternative 2's optional leading space, which is what makes
   `a  b   c` split as `a`, ` `, ` b`, ` `, ` `, ` c`.
3. **`\p{L}` excludes marks.** A combining acute is not a letter, so
   `e` + U+0301 is two pre-tokens while precomposed U+00E9 is one. The
   fixture's `combining_mark` case covers it, and it is also why this module
   does not normalize.

`$` is implemented as end of haystack, not "also before a final newline".

## The Unicode classes are generated, not tracked

The C library's build (`tools/ops/capi_build.sh`) and `pixi run check-tokenizer` run
`tools/tokenizer/gen_unicode_table.sh`, which computes the letter and number ranges from
Python's standard `unicodedata` and writes them, with the White_Space ranges,
into `impl/unicode_table_generated.mojo` as a string constant. The Unicode
version (16.0.0) and the table's sha256 are pinned in
`impl/unicode_class.mojo`: the generator refuses any other version or hash
(the script uses a Python whose `unicodedata` is the pin, fetching one with
`pixi exec` when `python3` on PATH is another version), and the loader refuses
a generated module that disagrees with the pin. `\s` is the White_Space
PROPERTY, not Python's `str.isspace()`, which also answers True for
U+001C..U+001F.

## The reach arm

`check_pattern_reach` asserts SPLITS, not just ids. A pre-tokenizer that
dropped alternative 5 or admitted uppercase contractions moves a pre-token
boundary without necessarily moving an id, because BPE never merges across a
boundary and the wrong split can re-merge to the right ids on a given input.
A gate that only compared ids could call such a sabotage correct.

## The Python door (2026-09-14)

`mojolearn.BpeTokenizer` (`bindings/mojolearn/tokenizer.py`) reaches
`encoding.mojo` through the host binding
`bindings/_mojolearn_tokenizer_host.mojo`, built from source with
`bindings/build_tokenizer_host.sh` (a shim over
`bindings/build_host_family.sh`). `bindings/mojolearn/tests/test_tokenizer_surface.py`
holds that door to the synthetic cases, the rank-file and spelled-file
loaders, and every
refusal by name. A build with `-D MOJOLEARN_TOKENIZER_HOST_SABOTAGE=1` (ids
written in reverse) must fail it.

`BpeTokenizer.encode_batch(documents, allow_endoftext=False)` (2026-09-15)
passes every document to `bpe_encode_batch` in ONE call; the binding
encodes each document alone with the same `encode_bytes` call, so each
document's ids equal `encode` on it. `decode_batch` and `decode_bytes_batch`
are a loop over `decode_bytes`. `-D MOJOLEARN_TOKENIZER_BATCH_SABOTAGE=1`
swaps ids across document boundaries inside a batch and must fail the surface
test's batch checks and the `tokenizer` identity lane's batch part.

## Hand-off

* Another pre-tokenizer pattern runs on `impl/regex.mojo` as it is; a faster hand-written cut goes beside
  `pretoken_end`, with its own cases. `impl/ranks.mojo` and `impl/bpe.mojo`
  are already vocabulary-agnostic.
