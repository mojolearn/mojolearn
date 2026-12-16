The tests of the Python package's framework adapters (AnnData, MuData, PyTorch program admission), run against the installed wheel with each extra in its own venv.
They are run by the wheel verify smoke's adapters step (`tools/ops/wheel_verify_smoke.py` `ADAPTER_EXTRAS`), not by the tests step or the forms test.
