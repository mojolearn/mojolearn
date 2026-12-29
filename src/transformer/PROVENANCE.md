# Provenance of the language models' generation and tokenizer options

What the options of `CausalLM.generate` and its siblings and of `Tokenizer` follow. No source code was copied or ported
and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | File | Source |
| --- | --- | --- |
| `do_sample`, `temperature`, `top_k` (50, at most the vocabulary), `top_p`, their order, `eos_token_id`, `pad_token_id`, the output options | `causal_options_core.mojo`, `causal_member.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/configuration_utils.py`, `generation/logits_process.py`, `generation/utils.py` |
| `add_special_tokens`, `split_special_tokens`, `skip_special_tokens` | `hf_tokenizer_core.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `tokenization_utils_base.py`, `tokenization_utils_tokenizers.py` |
| A tie at the `top_k` cut kept whole | `generation_sampling_f32.mojo` `_kept_ranks` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/logits_process.py`, `TopKLogitsWarper` |
| What `output_attentions` returns | `causal_member.mojo` `lm_causal_attentions`, `attention_maps.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/utils.py` (`GenerateDecoderOnlyOutput.attentions`); the weights are the block's own stage |
| `rope_scaling` `yarn`: the ramp between interpolated and kept frequencies, its two ends, the scale of the cosines and sines | `rope_scaling.mojo` | B. Peng, J. Quesnelle, H. Fan and E. Shippole, "YaRN: Efficient Context Window Extension of Large Language Models", arXiv 2309.00071 |
| `rope_scaling` `dynamic`: the base that grows with the length | `rope_scaling.mojo` | "Dynamic NTK" scaling, as the YaRN paper states it (section on dynamic scaling) |
| `rope_scaling` `longrope`: a factor a column, short and long; the scale of the cosines and sines | `rope_scaling.mojo` | Y. Ding et al., "LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens", arXiv 2402.13753 |
| The keys of the three, their defaults (`beta_fast` 32, `beta_slow` 1, `truncate`), `mscale` over `mscale_all_dim`, and the length at which each changes | `rope_scaling_words.mojo`, `rope_scaling.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `modeling_rope_utils.py` |
| What a loaded model's `config.json` says of its rotary embedding: `rope_scaling` or `rope_parameters`, `partial_rotary_factor`, the trained length each scaling takes from beside the dict, `su` for `longrope` | `hf_config_plan.mojo` `_config_rope` | transformers 5.17.0 (Apache-2.0), read for behaviour: `modeling_rope_utils.py`, `models/phi3/configuration_phi3.py` |
| `repetition_penalty`, `no_repeat_ngram_size`, `min_length`, `min_new_tokens`, `bad_words_ids`, `forced_bos_token_id`, `forced_eos_token_id`: what each does to a score, and their order | `generation_rules.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/logits_process.py`, the processors of those names, and `generation/utils.py` `_get_logits_processor`; N. S. Keskar et al., "CTRL", arXiv:1909.05858, for the penalty |
| `typical_p` | `generation_rules.mojo` `_typical_cut` | C. Meister et al., "Locally Typical Sampling", arXiv:2202.00666; the tie at the cut as `TypicalLogitsWarper`. The bisection over the two sides of the entropy is this library's own |
| `epsilon_cutoff`, `eta_cutoff` | `generation_rules.mojo` `ruled_count_unit` | J. Hewitt, C. D. Manning and P. Liang, "Truncation Sampling as Language Model Desmoothing", arXiv:2210.15191 |
| `num_beams`, `length_penalty`, `early_stopping`: how many candidates a step keeps, when a beam ends, how the finished are ranked, when the search stops | `generation_beams.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/utils.py` `_beam_search` and its helpers |
| The random words of a sampled step | `generation_sampling_f32.mojo` | G. L. Steele, D. Lea and C. H. Flood, "Fast splittable pseudorandom number generators", *OOPSLA* 2014 (SplitMix64) |
| The defaults a loaded model brings: which file is read, the order call / file / global default, the length rules, the settings and their neutral values | `causal_generation_core.mojo` | transformers 5.17.0 (Apache-2.0), read for behaviour: `generation/configuration_utils.py`, `generation/utils.py` |
