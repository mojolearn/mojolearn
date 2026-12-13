#!/usr/bin/env python3
# F04: qualification pending. Build every independent variant; device quality,
# complete-call speed, peak scratch and opponent admission remain separate gates.
# New experiment mechanisms remain opt-in; existing promoted defaults are retained.
"""Real paired resample outputs: asymmetric sizes, ownership, refusal/recovery.

Through the shipped adapter (2026-12-08, lane old-python-core r3 E). Dropped: the `successful_gpu_calls` column
and the "host fallback" gate, which wrapped the old resample door's Python-visible `resample_gather_gpu` entry
(and asserted `resample_gpu_gather_enabled()`). That entry was door plumbing, removed with the door
(resample/estimator.mojo TOMBSTONE); the core keeps no count of it and the adapter has no per-call door to wrap.
The negative-count refusal is still required; its text is now the core's own (the old one,
'mojolearn: null int32 buffer address', came from the old wrapper's zero-length buffer), so it is recorded, not
matched.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apple_fast'))
from support import capture_main,binding_check,consumed

def exercise(args):
    import numpy as np
    from mojolearn_capi.resample import resample as draw, resample_indices
    identity=binding_check()
    cases={}
    for rows,widths,count in ((509,(1,37),337),(521,(3,129),509),(997,(1,7,67),701)):
        rng=np.random.default_rng(621)
        arrays=[rng.normal(size=(rows,width)).astype('float32') for width in widths]
        indices=np.asarray(resample_indices(rows,n_samples=count,random_state=109,numeric_mode='fast'))
        results,elapsed=consumed(lambda: tuple(draw(*arrays,n_samples=count,random_state=109,numeric_mode='fast')))
        for source,result in zip(arrays,results):
            assert np.array_equal(np.asarray(result),source[indices]), 'sampling contract changed'
        # Old output must survive another operation and mutable source buffers.
        retained=[np.asarray(value).copy() for value in results]
        draw(*arrays,n_samples=count,random_state=113,numeric_mode='fast')
        assert all(np.array_equal(x,y) for x,y in zip(results,retained))
        try: draw(*arrays,n_samples=-1,random_state=109,numeric_mode='fast')
        except Exception as error: refusal=str(error)
        else: raise AssertionError('negative count accepted')
        cases[str(widths)]=dict(contract=dict(rows=rows,widths=widths,count=count,seed=109),
            metrics=dict(sampling_errors=dict(value=0,rtol=0,atol=0)),public_ms=elapsed,
            output_bytes=count*sum(widths)*4,negative_count_refusal=refusal)
    return dict(binding=identity,cases=cases)
if __name__=='__main__': capture_main(exercise)
