# Language models

Mojolearn trains decoder language models in FP32. The trainer and inference run on a GPU or the CPU, and the transformer models infer with 15-bit integer matrix products by default (see below). Tokenization is part of the model and is chosen before the
first step. The names are listed in the [language model API reference](../api/language_models.rst).

| Class | Runs on | Purpose |
|---|---|---|
| `LanguageModelConfig` | - | Model shape: batch, length, width, heads, layers, vocabulary |
| `LanguageModelTrainer` | GPU or CPU | Forward, backward and AdamW update; logits, `evaluate`, `loss_bits`, greedy next tokens, checkpoints; `for_inference` for a model that only runs |
| `BpeTokenizer` | CPU | Byte-level BPE `encode` and `decode` in the GPT-2 format |
| `lm_corpus` | CPU | Tokenize a corpus once and serve training batches |
| `models.CausalLM` | GPU or CPU | Loader for Hugging Face-format checkpoints |

## The model

The decoder uses Llama-style blocks: RMSNorm before attention and before the MLP, rotary positions,
grouped-query attention and a SwiGLU MLP. It has no biases, no dropout, no final norm, and untied input
and output embeddings. There is no hidden initialization, padding or random number generator: you
supply the parameters, or a `random_state` to draw them from.

## Train a model

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
shape = mojolearn.LanguageModelConfig(batch=2, length=32, d_model=32, n_heads=4, n_kv=2,
                                      head_dim=8, intermediate=64, n_layers=2, vocab_size=256)

registry = mojolearn.LanguageModelTrainer.parameter_registry(shape)  # name, shape, offset, size
n_params = registry[-1]["offset"] + registry[-1]["size"]
params = (0.02 * rng.standard_normal(n_params)).astype(np.float32)   # your initialization

trainer = mojolearn.LanguageModelTrainer(
    params, shape=shape, lr=3e-4, weight_decay=0.1,
    data_schedule={"corpus_sha256": "...", "batch": 2, "length": 32},
)
ids = rng.integers(0, 256, size=(2, 33)).astype(np.int32)   # (batch, length + 1)
result = trainer.train_step(ids)
logits = trainer.logits(ids[:, :32])                         # (batch, length, vocab_size)
```

`train_step` takes int32 ids of shape `(batch, length + 1)`: the first `length` positions predict the
next `length`, and the loss is the mean over all targets. `parameters` may be a flat FP32 array laid out
by `parameter_registry(shape)`, or the named tensors it lists.

To start from a seed instead, leave `parameters` out and give `random_state`:

```python
trainer = mojolearn.LanguageModelTrainer(shape=shape, data_schedule={"corpus_sha256": "..."}, random_state=0)
```

The same seed and shape give the same starting parameters on every GPU and on the CPU. Weights are drawn evenly from the
256 multiples of 1/1024 from -0.125 to 0.1240234375; normalization weights start at 1. A trainer given neither
`parameters` nor `random_state` is refused, and so is one given both.

`data_schedule` is a JSON object you write, such as the corpus hash, sample order and batch offsets. It is
stored with the step counter in every checkpoint. The trainer does not fetch or reorder data and does not
check the descriptor against the batches you pass; after a restore, you feed the next batch.

`resident=True` keeps the model and optimizer on the GPU between calls; the state is copied out by
`state_dict()`, `export_gradients()` and the checkpoint methods.

## Checkpoints

| Method | Format | Use |
|---|---|---|
| `save(path)` / `LanguageModelTrainer.load(path)` | JSON, at most 2 MiB | Small models |
| `export_checkpoint_binary(path)` / `from_checkpoint_binary(path)` | Binary `mojolearn.byte-lm-stream.v1` | Any size; returns the file's SHA-256 |
| `state_dict()` / `load_state_dict(state)` | Python dict | In-process handoff |

A checkpoint holds the parameters, both AdamW moments, the step count and the data schedule, so
training resumes where it stopped. In `identical` mode a checkpoint written on one supported GPU resumes
on another vendor's GPU with the same bits; see [Moving training between vendors](cross_vendor_training.md).

## Running a trained model

`LanguageModelTrainer.for_inference_from_checkpoint` loads a trained model that only runs: it holds
no optimizer state, and training methods raise. `device=` chooses the CPU or a GPU; the answers are the same:

```python
model = mojolearn.LanguageModelTrainer.for_inference_from_checkpoint("final.checkpoint.json", device="cpu")
logits = model.logits(ids[:, :32])              # float32 (batch, length, vocab_size)
next_ids = model.next_bytes(ids[:, :32])        # greedy; ties go to the lowest id
logits = model.logits(ids[:, :32], lengths=[32, 17])   # ragged, right-padded rows
```

`LanguageModelTrainer.for_inference(parameters, shape=shape, device=...)` builds the same model from a
parameter array. `evaluate(ids)` and `loss_bits(ids)` give the mean loss and its float32 bits. On the CPU, calls
split batch rows across threads (`threaded=True`, the default); `threaded=False` runs the single-threaded
reference path. Both give the same bits as the GPU. On a GPU leave `threaded` and `threads` at their defaults.

`parameters` may also be a dict of named tensors, and a matrix in it may be stored in block-scaled FP8 or FP4. It is
unpacked where the model runs, so a GPU model keeps no float32 copy on the host:

```python
from mojolearn import linalg

packed = {name: linalg.to_mxfp8(w) if w.ndim == 2 else w for name, w in weights.items()}
model = mojolearn.LanguageModelTrainer.for_inference(packed, shape=shape, element="e4m3")
```

`element` names the format of the packed matrices: `"e4m3"` or `"e5m2"` from `linalg.to_mxfp8`, `"e2m1"` from
`linalg.to_mxfp4`. Give the format you packed with: the codes do not say it, and `"e4m3"` codes loaded as `"e5m2"` have
the same shapes, so they load as other numbers without an error.

## Tokenizers and corpora

`BpeTokenizer` encodes and decodes byte-level BPE in the GPT-2 format. Load your own vocabulary:

```python
tok = mojolearn.BpeTokenizer("ranks.tsv")
# or: mojolearn.BpeTokenizer.from_files("encoder.json", "vocab.bpe")
ids = tok.encode("The water cycle describes how water")
text = tok.decode(ids)
```

`<|endoftext|>` is the last id. A text that holds it raises `ValueError`, unless `encode(..., allowed_special="all")`
encodes it as its one id or `encode(..., disallowed_special=())` as ordinary text.
Mojolearn ships no vocabulary and no corpus.

`lm_corpus.prepare` tokenizes a text file once and caches the ids (under `$MOJOLEARN_LM_CACHE`, else
`~/.cache/mojolearn/lm`). With no `vocab`, it trains a vocabulary on the corpus's training range with
`mojolearn.tokenizer.BpeVocabularyTrainer`. Training runs on the GPU with a GPU library and on the CPU's cores
otherwise; the same corpus and settings give the same vocabulary bytes on every device. Pass `vocab=` to use
your own token map instead:

```python
from mojolearn import lm_corpus

corpus = lm_corpus.prepare("corpus/input.txt", vocab="ranks.tsv")
batches = corpus.batches(batch=4, length=2048)
shape = mojolearn.LanguageModelConfig(batch=4, length=2048, vocab_size=corpus.n_vocab)
registry = mojolearn.LanguageModelTrainer.parameter_registry(shape)   # sized for this vocabulary
n_params = registry[-1]["offset"] + registry[-1]["size"]
params = (0.02 * rng.standard_normal(n_params)).astype(np.float32)
trainer = mojolearn.LanguageModelTrainer(params, shape=shape, data_schedule=batches.data_schedule())
trainer.train_step(batches.ids(0))
```

Batches read only the corpus's training range, so no step reads a validation or test token.

## Hugging Face checkpoints

`mojolearn.models.CausalLM.load` builds a model from a directory holding `config.json` and
`model.safetensors` (or a sharded index). `models.Tokenizer.from_pretrained` reads `tokenizer.json` for
byte-level BPE families and gives the ids Hugging Face's `tokenizers` gives, special tokens in the text
included (`split_special_tokens=True` reads them as ordinary text); `decode(ids, skip_special_tokens=True)` leaves them
out of the text. The files checked against Hugging Face's ids:
GPT-2, RoBERTa, Pythia, Mamba, OLMo, Phi-2, Falcon-RW, SmolLM, SmolLM2, StarCoder2, Qwen2.5, Qwen3 and
Llama 3.2. `encode` returns a list of ints.

```python
from mojolearn import Array
from mojolearn.models import CausalLM, Tokenizer

lm = CausalLM.load("path/to/model", weight_format="bfloat16")
tok = Tokenizer.from_pretrained("path/to/model")
out = lm.generate(Array.from_list([list(tok.encode("The capital of France is"))], "<i4"), 8)
```

`generate` is greedy and produces exactly `max_new_tokens` per row, unless `eos_token_id` ends a row sooner.
`do_sample=True` samples, after `temperature`, `top_k` (50) and `top_p`, by `seed`: a call without one gives the same ids
every time, so pass another seed for another continuation. As in Hugging Face, `output_logits=True` also
returns `logits`, the logits each generated token was chosen from, one (batch, vocabulary) block per step, and
`output_scores=True` returns the processed `scores`: the logits, or with a temperature, top-k or top-p the logits
divided by the temperature and minus infinity at each token removed. `output_attentions=True` returns every attention
layer's weights. `forward`, `allocate_state` and `step` are also available. `weight_format` is `"float32"`, `"bfloat16"` or `"int8"` weight storage.

Hugging Face's other generation settings have their names and meanings, in the call or in the model's
`generation_config.json`: `repetition_penalty`, `no_repeat_ngram_size`, `min_length`, `min_new_tokens`, `bad_words_ids`,
`forced_bos_token_id` and `forced_eos_token_id`; for sampling, `top_h`, `min_p`, `typical_p`, `epsilon_cutoff` and
`eta_cutoff`. `num_return_sequences` answers several rows a prompt. `num_beams` above 1 is beam search, with
`length_penalty` and `early_stopping`; with `do_sample=True` each step draws its candidates with the seed instead of taking
the best. With `output_scores=True` a search also returns `sequences_scores` and `beam_indices`, and its `scores` hold the
log-probabilities of every running beam at every step:

```python
out = lm.generate(ids, 32, num_beams=4, num_return_sequences=2, no_repeat_ngram_size=3)
```

No operation runs code of the caller's, so `logits_processor`, `stopping_criteria`, `prefix_allowed_tokens_fn` and
`constraints` are refused with the settings to use in their place. To stop on a condition of your own, read
`CausalLM.stream` and leave it.

The loader reads a config's rotary scaling (`linear`, `llama3`, `dynamic`, `yarn` or `longrope`) and its partial
rotary width.

The `model_type` values the loader accepts, with their tokenizers, the safetensors storage types and the
tokenizer patterns are listed in [What Mojolearn imports](import_formats.md).

Transformer models (`CausalLM`) compute their matrix products under `fixed15_v1` by
default: 15-bit integer codes with exact integer sums for the projections, the output head and the attention
scores, while the attention context, norms, softmax and residuals stay float32. On SmolLM2-360M it changed
held-out perplexity by +0.0006% (enwik8) and +0.0033% (pile_github) against FP32, and a 512-token prefill
took 0.34 to 0.68 of FP32's time on NVIDIA and 0.85 to 0.89 on AMD. On Apple it takes longer, and the first
model that uses it there raises a `NumericProfileSpeedWarning`. Mamba models and training compute in FP32.

`numeric_profile="fp32_v1"` computes every product in FP32, for one model; `mojolearn.set_numeric_profile("fp32_v1")`
or `MOJOLEARN_NUMERIC_PROFILE=fp32_v1` does it for the process. Each product can also be set on its own with a
dict over a preset:

```python
from mojolearn.models import CausalLM

lm = CausalLM.load(path, numeric_profile={"preset": "fixed15_v1", "lm_head": "fp32_v1"})
lm.numeric_profile        # {'preset': 'fixed15_v1', 'lm_head': 'fp32_v1'}
```

The parts are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, `lm_head`,
`attn_scores` and `attn_context` (`fp32_v1` only). An unknown part, a part the model does not have, or a
format a part cannot use is refused with its name. `numeric_profile` reports the canonical form: the preset
name, or a dict holding only the overrides that differ from the preset.

## From other languages

The language-model classes are part of the core library, so every language package has them with the same
names and methods (see [Language packages](language_packages.md)):

| Purpose | Classes |
|---|---|
| Train and infer a decoder model | `LanguageModelConfig`, `LanguageModelTrainer` (and `for_inference`) |
| Load a Hugging Face-format checkpoint | `CausalLM`, `CausalLMState`, `GenerationStream`, `Checkpoint`, `SafetensorsFile`, `HFConfig`, `ModelPlan` |
| Tokenize | `Tokenizer` (a `tokenizer.json`), `BpeTokenizer` (your own vocabulary), `BpeVocabularyTrainer` and `TrainedBpeVocabulary` (train one) |
| Prepare a corpus | `TokenizedCorpus`, `TokenBatches` |
| Decode step by step | `TransformerDecodeSession` and `Mamba1DecodeSession`, `Mamba2DecodeSession`, `Mamba3DecodeSession`, with their state classes |

A text goes to a tokenizer as its UTF-8 bytes. A generation checkpoint taken in one language resumes in another.

## Related pages

- [Neural networks](neural_networks.md): the blocks the language model is built from.
- [Moving training between vendors](cross_vendor_training.md): resume a run on another vendor's GPU.
