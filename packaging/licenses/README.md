# Licence texts of the compression libraries the packages ship

Each file is the licence text of the release it names, byte for byte, as conda-forge's package of that release carries it
in `info/licenses/`. `tools/ops/capi_wheel.py` (`CODEC_LICENSES`) puts a text into every wheel that holds the library, the
native archives take it from the wheel, and `matlab/package_toolbox.m` copies this directory. `NOTICE` names every file.

| file | library | package read | upstream file | sha256 |
|---|---|---|---|---|
| `ZLIB-1.3.2-LICENSE.txt` | `libz.so.1` | `libzlib-1.3.2-h8088a28_3` | `LICENSE` | `e32ff4e00d9d94930537635291da39e7e612703334bf6fde8c7f1686fe8a45a2` |
| `BZIP2-1.0.8-LICENSE.txt` | `libbz2.so.1.0` | `bzip2-1.0.8-h4e30115_10` | `LICENSE` | `c6dbbf828498be844a89eaa3b84adbab3199e342eb5cb2ed2f0d4ba7ec0f38a3` |
| `XZ-5.8.3-COPYING.0BSD.txt` | `liblzma.so.5` | `liblzma-5.8.3-h8088a28_1` | `COPYING.0BSD` | `0b01625d853911cd0e2e088dcfb743261034a091bb379246cb25a14cc4c74bf1` |
| `ZSTD-1.5.7-LICENSE.txt` | `libzstd.so.1` | `zstd-1.5.7-hf451053_7` | `LICENSE` | `7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8` |

When `pixi.lock` moves one of them to another version, replace its text from the new package and rename it here, in
`CODEC_LICENSES` and in `NOTICE`; `tools/tests/test_capi_wheel.py` fails until the versions agree.
