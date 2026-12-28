# Provenance of the language models' generation and tokenizer options

What the options of `CausalLM.generate` and its siblings and of `Tokenizer` follow. No source code was copied or ported
and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `do_sample`, `temperature`, `top_k` (50, at most the vocabulary), `top_p`, their order, `eos_token_id`, `pad_token_id`, the output options | `causal_options_core.mojo`, `causal_member.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/configuration_utils.py`, `generation/logits_process.py`, `generation/utils.py` |
| `add_special_tokens`, `split_special_tokens`, `skip_special_tokens` | `hf_tokenizer_core.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `tokenization_utils_base.py`, `tokenization_utils_tokenizers.py` |
| A tie at the `top_k` cut kept whole | `generation_sampling_f32.mojo` `_kept_ranks` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/logits_process.py`, `TopKLogitsWarper` |
| What `output_attentions` returns | `causal_member.mojo` `lm_causal_attentions`, `attention_maps.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/utils.py` (`GenerateDecoderOnlyOutput.attentions`); the weights are the block's own stage |
| The random words of a sampled step | `generation_sampling_f32.mojo` | G. L. Steele, D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators", *OOPSLA* 2014 (SplitMix64) |
| The defaults a loaded model brings: which file is read, the order call / file / global default, the length rules, the settings and their neutral values | `causal_generation_core.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/configuration_utils.py`, `generation/utils.py` |
