# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The fixed words of a tokenizer or a text vectorizer before its tail (tokenizer/text_features_schema.mojo,
tokenizer/tokenizer_bytes_schema.mojo). No state."""
from core.member_schema_text import schema_word_put


def schema_words_exact(mut words: List[Float64], count: Int):
    """`words` exactly `count` long: the fixed words a tail follows, whatever an earlier pack of the hook left after them
    dropped."""
    if len(words) < count:
        schema_word_put(words, count - 1, 0.0)
    words.resize(count, 0.0)
