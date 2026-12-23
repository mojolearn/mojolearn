# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WATERSHED BY AN IMAGE FORESTING TRANSFORM (lane w753a, 2026-12-23): scipy.ndimage's watershed_ift (Falcao, Stolfi
and de Alencar Lotufo 2004).

The cost of a path is its largest step between two neighbours' values; each element takes the marker it is reached from
at the least cost. The costs are the least solution and any order finds them; the MARKER an element takes among several
at that cost is the queue's: elements leave the queue by cost, the ones of a positive label in the reverse of the order
they entered it, the ones of a negative label after them in the order they entered. scipy's documentation gives the
second part (negative markers "are processed after the other markers"); within each part TIE ORDER: OURS, one answer on
every machine (docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md "Tie orders"). That order depends on every element
taken before, so the transform is serial by nature and runs on the host for either column, which the entry
(image/ndi_objects_entry.mojo) reports for a GPU request. Lists alone: no pointer, no launch.

One doubly linked list a cost, 0 to the image's largest value: an element enters and leaves in a few words' work."""


struct _Queues(Movable):
    """The waiting elements of each cost."""
    var first: List[Int32]
    var last: List[Int32]
    var next: List[Int32]
    var prev: List[Int32]

    def __init__(out self, costs: Int, n: Int):
        self.first = List[Int32](length=costs, fill=Int32(-1))
        self.last = List[Int32](length=costs, fill=Int32(-1))
        self.next = List[Int32](length=n, fill=Int32(-1))
        self.prev = List[Int32](length=n, fill=Int32(-1))

    @always_inline
    def enter(mut self, cost: Int, t: Int, ahead: Bool):
        """At the front of its cost's list (`ahead`), or at the end."""
        var head = self.first[cost]
        var tail = self.last[cost]
        if ahead:
            self.next[t] = head
            self.prev[t] = Int32(-1)
            self.first[cost] = Int32(t)
            if head >= 0:
                self.prev[Int(head)] = Int32(t)
            else:
                self.last[cost] = Int32(t)
        else:
            self.prev[t] = tail
            self.next[t] = Int32(-1)
            self.last[cost] = Int32(t)
            if tail >= 0:
                self.next[Int(tail)] = Int32(t)
            else:
                self.first[cost] = Int32(t)

    @always_inline
    def leave(mut self, cost: Int, t: Int):
        var after = self.next[t]
        var before = self.prev[t]
        if before >= 0:
            self.next[Int(before)] = after
        else:
            self.first[cost] = after
        if after >= 0:
            self.prev[Int(after)] = before
        else:
            self.last[cost] = before


def ndi_watershed(values: List[Int32], most: Int, dims: List[Int], strides: List[Int], steps: List[Int],
                  mut labels: List[Int64]):
    """`labels` holds the markers (0: none) and is answered with every element's. `values`: the image, 0 .. `most`;
    `steps`: the neighbours' offsets, one for each axis in turn."""
    var n = len(values)
    var rank = len(dims)
    var near = len(steps) // max(rank, 1)
    var none = most + 1
    var cost = List[Int32](length=n, fill=Int32(none))
    var done = List[Bool](length=n, fill=False)
    var queues = _Queues(most + 1, n)
    var flat = List[Int](length=near, fill=0)  # each neighbour's offset in the array
    for k in range(near):  # small-loop(the structure's neighbours)
        for a in range(rank):  # small-loop(the array's axes)
            flat[k] += steps[k * rank + a] * strides[a]
    var here = List[Int](length=rank, fill=0)  # the position of the element taken
    for t in range(n):  # native data loop (the markers enter in order: serial by nature, module note)
        if labels[t] != 0:
            cost[t] = Int32(0)
            queues.enter(0, t, labels[t] > 0)
    for level in range(most + 1):  # native data loop (the costs, the lowest first)
        while queues.first[level] >= 0:  # native data loop (the elements of one cost, each taken once)
            var t = Int(queues.first[level])
            queues.leave(level, t)
            done[t] = True
            for a in range(rank):  # small-loop(the array's axes)
                here[a] = (t // strides[a]) % dims[a]
            for k in range(near):  # small-loop(the structure's neighbours)
                var inside = True
                for a in range(rank):  # small-loop(the array's axes)
                    var c = here[a] + steps[k * rank + a]
                    if c < 0 or c >= dims[a]:
                        inside = False
                var at = t + flat[k]
                if not inside or done[at]:
                    continue
                var reach = max(level, abs(Int(values[at]) - Int(values[t])))
                var held = Int(cost[at])
                if reach < held:
                    if held < none:
                        queues.leave(held, at)
                    cost[at] = Int32(reach)
                    labels[at] = labels[t]
                    queues.enter(reach, at, labels[t] > 0)
