# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The WordLevel model: a piece is one vocabulary entry or the unk token."""
from tokenizer.token_model import TokenModel


def wordlevel_append(m: TokenModel, piece: Span[UInt8, _], mut ids: List[Int]) raises:
    var id = m.vocab.find(piece)
    if id < 0:
        id = m.unk_id
    if id < 0:
        raise Error("tokenizer: a word is not in the vocabulary and the file's WordLevel model has no unk_token in it")
    ids.append(id)
