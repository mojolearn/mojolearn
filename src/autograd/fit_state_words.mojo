# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A SEQUENTIAL'S TRAINING STATE (lane w1421: out of autograd/model.mojo and autograd/batch_source.mojo, so that a
checkpoint's reader names them without the training loop). Numbers alone. No state."""
from autograd.amp_words import AMP_STATE_WORDS

comptime IP64 = Pointer[Int64, MutUntrackedOrigin]

#: the int64 words of a source part in a model's training state (Sequential FIT_STATE, the estimators'
#: `_stream_state_`): present, epoch, consumed, fingerprint (2 x 32 bits), seed (2 x 32 bits), batch, bucket,
#: shuffle, target, the input field codes packed 4 bits each (at most 8 fields) and their count
#: (autograd/batch_source.mojo `source_part_store`)
comptime SOURCE_PART_WORDS = 13

# ---------------------------------------------------------------- resumable state
# The state a fit carries from one epoch to the next beyond the parameters
# and the two optimizer buffers: one int64 word each, floats by their bits.
# `model_fit_state` writes it at the end of every fit; with `resume` it
# starts from it, so 2 + 2 epochs give the words of 4 epochs (the epoch
# index keys the shuffle (mlp_epoch_key) and the schedule, the step counter
# keys the optimizer's bias correction and the dropout masks).
comptime FIT_STATE_WORDS = 16 + SOURCE_PART_WORDS + AMP_STATE_WORDS
comptime FS_VALID = 0     # 1 once a fit has written the state
comptime FS_EPOCH = 1      # epochs completed: the next epoch's index
comptime FS_STEP = 2       # optimizer steps completed
comptime FS_STALL = 3      # early stopping: epochs without improvement
comptime FS_BEST = 4       # early stopping: the best epoch loss (float64 bits)
comptime FS_PW1 = 5        # OptState.pw1, beta1^t (float32 bits)
comptime FS_PW2 = 6        # OptState.pw2, beta2^t (float32 bits)
comptime FS_MU = 7         # OptState.mu_prod (float32 bits)
comptime FS_OPT = 8        # the optimizer kind the buffers belong to
comptime FS_NPARAMS = 9    # the parameter count they cover
comptime FS_SEED_LO = 10   # the fit's seed, low 32 bits
comptime FS_SEED_HI = 11   # the fit's seed, high 32 bits
# lane nn-optim: reduce_on_plateau's state (autograd/nn_optim.mojo NnPlateau), kept across resume
comptime FS_PL_LR = 12     # the current rate (float64 bits; 0: not started, the compiled lr)
comptime FS_PL_BEST = 13   # the best monitored loss (float64 bits)
comptime FS_PL_BAD = 14    # epochs without improvement
comptime FS_PL_COOL = 15   # cooldown epochs left
# lane stream-fits (2026-11-25): a streamed fit's batch source part (autograd/batch_source.mojo source_part_store:
# the consumed position and the source's binding words, SOURCE_PART_WORDS words), so Sequential.save and a resume
# in a fresh process continue on the same next batch; all 0 after a fit on arrays
comptime FS_SOURCE = 16
# lane mixed-precision (2026-12-07): the GradScaler's state of a fit compiled with grad_scaler=True (autograd/amp.mojo
# AMP_STATE_WORDS: [1 once written, the scale (float32 bits), the growth tracker, the skipped optimizer steps]), so a
# resume, a train_step after a fit and a saved checkpoint continue the scale; all 0 for every other fit. With the
# scaler, FS_PW1 / FS_PW2 hold the products of the TAKEN optimizer steps (a skipped step advances neither).
comptime FS_AMP = FS_SOURCE + SOURCE_PART_WORDS
# THE ARRAY POSITION (lane dist-train, 2026-12-07). An ARRAY fit has no batch source, so its source part's present
# word (FS_SOURCE) stays 0 and `source_part_load` reads "no source" without looking further; three of the part's
# other words, all 0 after every fit before this lane (old checkpoints carry 0), hold the array fit's data position
# when a periodic checkpoint (Sequential.fit(checkpoint_every=)) is taken inside an epoch:
#   FS_ARRAY_BATCH   the next batch of epoch FS_EPOCH (0: an epoch boundary, as every state before)
#   FS_ARRAY_PART    the float32 bits of the epoch's curve words of the batches already trained (their sum)
#   FS_ARRAY_SHARDS  the logical shards the state was trained with (0: the one-batch body; information only)
# The epoch's row order is keyed by (seed, FS_EPOCH) and the dropout masks by the step counter, so a resume continues
# at batch FS_ARRAY_BATCH with no step lost or repeated; the parameters, optimizer state and every later word equal
# an uninterrupted run's bit for bit. The split epoch's loss_curve_ word adds the saved partial sum to the rest's
# blocked sum (the same rows' mean folded in two parts).
comptime FS_ARRAY_BATCH = FS_SOURCE + 2
comptime FS_ARRAY_PART = FS_SOURCE + 3
comptime FS_ARRAY_SHARDS = FS_SOURCE + 4
