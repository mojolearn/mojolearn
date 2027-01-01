# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.moo, and WHERE IT RUNS: the drivers (moo/run.mojo, moo/evolve.mojo) are written against
optimize/word_column.mojo `WordColumn`, whose two columns run this one unit: `MooHost` across the host's cores, `MooDevice` one GPU thread a unit.
The launch is chosen at compile time, so a kernel holds one of these bodies. No allocation, no state."""
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from moo.box_body import moo_ascend_one, moo_box
from moo.direction_cells import (
    moo_associate, moo_class, moo_count, moo_direction, moo_extreme, moo_least, moo_least_so_far, moo_mark, moo_most, moo_neighbours, moo_order,
    moo_plane, moo_replace, moo_turn, moo_turn_size, moo_turns,
)
from moo.evolve_cells import moo_draw, moo_eval, moo_seed, moo_side, moo_vary
from moo.indicator_cells import moo_astray, moo_ends, moo_gap, moo_near_pull, moo_nearest, moo_spread, moo_spread_pull
from moo.prefer_cells import moo_aim, moo_clear_one, moo_end_point, moo_prefer, moo_preferred, moo_width
from moo.scalar_body import moo_scalar, moo_scalar_pull
from moo.sort_cells import (
    moo_broken, moo_crowd, moo_crowd_ends, moo_crowd_pull, moo_fold, moo_folded, moo_gather, moo_mask, moo_place, moo_rank, moo_take, moo_tallied,
    moo_tally,
)
from moo.strength_cells import moo_apart, moo_density, moo_free, moo_nearer, moo_raw, moo_strength, moo_thin, moo_thinned
from moo.volume_cells import moo_arrange, moo_bound, moo_edge_pull, moo_face, moo_face_pull, moo_slab
from moo.words import (
    MC_ARRANGE, MC_ASCEND, MC_ASSOCIATE, MC_ASTRAY, MC_BOUNDS, MC_BOX, MC_BROKEN, MC_CLASS, MC_COUNT, MC_CROWD, MC_CROWD_ENDS, MC_CROWD_PULL,
    MC_DIRECTION, MC_EDGE_PULL, MC_ENDS, MC_EVAL, MC_EXTREME, MC_FACE, MC_FACE_PULL, MC_FILL, MC_FOLD, MC_FOLDED, MC_GAP, MC_GATHER, MC_KEPT, MC_LEAST,
    MC_MASK, MC_MOST, MC_NEAREST, MC_NEAR_PULL, MC_NEIGHBOURS, MC_PLACE, MC_PLANE, MC_RANK, MC_REPLACE, MC_SCALAR, MC_SCALAR_PULL, MC_SEED,
    MC_SLAB, MC_SPREAD, MC_SPREAD_PULL, MC_TAKE, MC_TALLIED, MC_TALLY, MC_TURN, MC_VARY, MS_LEN, MS_RANK,
    MC_AIM, MC_APART, MC_CLEAR, MC_DENSITY, MC_DRAW, MC_FREE, MC_LEAST_SO_FAR, MC_MARK, MC_NEARER, MC_ORDER, MC_PREFER, MC_PREFERRED, MC_RAW,
    MC_END_POINT, MC_SIDE, MC_STRENGTH, MC_THIN, MC_THINNED, MC_TURNS, MC_TURN_SIZE, MC_WIDTH,
)


struct MooBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """Unit u of the launch CELL over the column's words; `own`: the unit's. KIND: what moo/words.mojo says beside the launch (0 elsewhere)."""
        comptime if CELL == MC_FILL:
            words[unsafe_offset=a.i0 + u] = UInt64(a.i1)
        elif CELL == MC_KEPT:
            words[unsafe_offset=a.i1 + u * MS_LEN + MS_RANK] = words[unsafe_offset=a.i0 + u]
        elif CELL == MC_RANK:
            moo_rank(u, a, words)
        elif CELL == MC_TALLY:
            moo_tally(u, a, words)
        elif CELL == MC_TALLIED:
            moo_tallied(a, words)
        elif CELL == MC_CROWD:
            moo_crowd[KIND == 1](u, a, words)
        elif CELL == MC_PLACE:
            moo_place(u, a, words)
        elif CELL == MC_GATHER:
            moo_gather(u, a, words)
        elif CELL == MC_BROKEN:
            moo_broken(u, a, words)
        elif CELL == MC_TAKE:
            moo_take(u, a, words)
        elif CELL == MC_MASK:
            moo_mask(u, a, words)
        elif CELL == MC_CROWD_ENDS:
            moo_crowd_ends(u, a, words)
        elif CELL == MC_CROWD_PULL:
            moo_crowd_pull(u, a, words)
        elif CELL == MC_FOLD:
            moo_fold(u, a, words)
        elif CELL == MC_FOLDED:
            moo_folded(u, a, words)
        elif CELL == MC_ARRANGE:
            moo_arrange(u, a, words)
        elif CELL == MC_BOUNDS:
            moo_bound(u, a, words)
        elif CELL == MC_FACE:
            moo_face(u, a, words, own)
        elif CELL == MC_SLAB:
            moo_slab(u, a, words)
        elif CELL == MC_FACE_PULL:
            moo_face_pull(u, a, words)
        elif CELL == MC_EDGE_PULL:
            moo_edge_pull(u, a, words)
        elif CELL == MC_NEAREST:
            moo_nearest[KIND == 1](u, a, words)
        elif CELL == MC_NEAR_PULL:
            moo_near_pull[KIND == 1](u, a, words)
        elif CELL == MC_GAP:
            moo_gap(u, a, words)
        elif CELL == MC_ENDS:
            moo_ends(a, words)
        elif CELL == MC_ASTRAY:
            moo_astray(u, a, words)
        elif CELL == MC_SPREAD:
            moo_spread(a, words)
        elif CELL == MC_SPREAD_PULL:
            moo_spread_pull(u, a, words)
        elif CELL == MC_SCALAR:
            words[unsafe_offset=a.i5 + u] = moo_scalar[KIND](words.unsafe_offset(a.i0 + u * a.i1), words.unsafe_offset(a.i2),
                                                             words.unsafe_offset(max(a.i3, 0)), a.i3 >= 0, words.unsafe_offset(a.i4), a.i1)
        elif CELL == MC_SCALAR_PULL:
            moo_scalar_pull[KIND](words.unsafe_offset(a.i0 + u * a.i1), words.unsafe_offset(a.i2), words.unsafe_offset(max(a.i3, 0)), a.i3 >= 0,
                                  words.unsafe_offset(a.i4), a.i1, words[unsafe_offset=a.i6 + u], words.unsafe_offset(a.i5 + 3 * a.i1 * u))
        elif CELL == MC_SEED:
            moo_seed(u, a, words)
        elif CELL == MC_EVAL:
            moo_eval(u, a, plans, words, own)
        elif CELL == MC_VARY:
            moo_vary[KIND](u, a, words)
        elif CELL == MC_DIRECTION:
            moo_direction(u, a, words)
        elif CELL == MC_CLASS:
            moo_class(u, a, words)
        elif CELL == MC_LEAST:
            moo_least(u, a, words)
        elif CELL == MC_MOST:
            moo_most(u, a, words)
        elif CELL == MC_EXTREME:
            moo_extreme(u, a, words)
        elif CELL == MC_PLANE:
            moo_plane(a, words, own)
        elif CELL == MC_ASSOCIATE:
            moo_associate(u, a, words)
        elif CELL == MC_COUNT:
            moo_count(u, a, words)
        elif CELL == MC_TURN:
            moo_turn(u, a, words)
        elif CELL == MC_NEIGHBOURS:
            moo_neighbours(u, a, words, own)
        elif CELL == MC_REPLACE:
            moo_replace[KIND](u, a, words)
        elif CELL == MC_ASCEND:
            moo_ascend_one(words.unsafe_offset(a.i0), a.i2, 1, a.i1, u // a.i1, u % a.i1, words.unsafe_offset(a.i3), words.unsafe_offset(a.i4))
        elif CELL == MC_BOX:
            moo_box(u, words.unsafe_offset(a.i0), a.i2, 1, a.i1, a.i2, words.unsafe_offset(a.i3), words.unsafe_offset(a.i4),
                    words.unsafe_offset(a.i5 + u * a.i2), words.unsafe_offset(a.i5 + (a.i6 + u) * a.i2))
        elif CELL == MC_DRAW:
            moo_draw(u, a, words)
        elif CELL == MC_SIDE:
            moo_side(u, a, words)
        elif CELL == MC_MARK:
            moo_mark(u, a, words)
        elif CELL == MC_TURNS:
            moo_turns(u, a, words, own)
        elif CELL == MC_ORDER:
            moo_order(u, a, words)
        elif CELL == MC_TURN_SIZE:
            moo_turn_size(u, a, words)
        elif CELL == MC_LEAST_SO_FAR:
            moo_least_so_far(u, a, words)
        elif CELL == MC_STRENGTH:
            moo_strength(u, a, words)
        elif CELL == MC_RAW:
            moo_raw(u, a, words)
        elif CELL == MC_APART:
            moo_apart[KIND == 1](u, a, words)
        elif CELL == MC_NEARER:
            moo_nearer(u, a, words)
        elif CELL == MC_DENSITY:
            moo_density(u, a, words)
        elif CELL == MC_FREE:
            moo_free(a, words)
        elif CELL == MC_THIN:
            moo_thin(u, a, words)
        elif CELL == MC_THINNED:
            moo_thinned(u, a, words)
        elif CELL == MC_WIDTH:
            moo_width(u, a, words)
        elif CELL == MC_AIM:
            moo_aim[KIND == 1](u, a, words)
        elif CELL == MC_END_POINT:
            moo_end_point(u, a, words)
        elif CELL == MC_PREFER:
            moo_prefer(u, a, words)
        elif CELL == MC_CLEAR:
            moo_clear_one(u, a, words)
        elif CELL == MC_PREFERRED:
            moo_preferred(u, a, words)


comptime MooHost = WordHost[MooBody]
comptime MooDevice = WordDevice[MooBody]
