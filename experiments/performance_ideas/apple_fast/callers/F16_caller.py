#!/usr/bin/env python3
# F16: qualification pending. Build every independent variant; device quality,
# complete-call speed, peak scratch and opponent admission remain separate gates.
# New experiment mechanisms remain opt-in; existing promoted defaults are retained.
"""Full estimator prerequisite fixture; never treats private K3 probe as dispatch.

Through the shipped adapter (2026-12-08, lane old-python-core r3 E). Dropped, with its reach gate: the
`compensated_product_hits` column, read from the old arima door's arima_product_df_count. It left with the arm it
counted (MOJOLEARN_ARIMA_FAST_PRODUCT_DF_TAIL: removed, docs/TOMBSTONES.md); the
core keeps no such count.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'apple_fast'))
from support import capture_main
from arima_task import search_cases
def exercise(args):
    return search_cases(args)
if __name__=='__main__':capture_main(exercise)
