The tests of the Python package's framework helpers (`mojolearn.adapters`: AnnData, MuData, PyTorch, MAX), run against the installed wheel, each extra in its own venv (MAX, which has no extra, in the smoke's venv where it is installed).
They are run by the wheel verify smoke's adapters step (`tools/ops/wheel_verify_smoke.py` `ADAPTER_EXTRAS`, `MAX_TESTS`), not by the tests step or the forms test.
