# DLPack device inputs

```sh
python tools/ops/evidence.py run dlpack --device sm_89 --out /tmp/dlpack -- --build-commit "$WHEEL_SOURCE_SHA"
```

Use the installed package and PyTorch on the same CUDA or ROCm GPU. The test runs the committed tiny MobileNet ONNX fixture with an ordinary host input, then writes that input on a non-default GPU stream and passes the tensor directly to the imported program. It checks the returned tensor's device, dtype, shape and bytes. CPU and Metal are outside this check's scope.

The latest CUDA or ROCm attempt replaces its own column's JSON file, including failures. Commit the updated file to retain its history. The stamp records the harness revision, host and core identity. Supply the wheel's build SHA separately. The output directory retains a copy of the report and the run log.
