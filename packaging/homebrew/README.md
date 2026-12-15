# Mojolearn for Homebrew

```sh
brew install mojolearn/tap/mojolearn
```

This installs Mojolearn's C library and its headers: on macOS (Apple silicon) the CPU and Metal libraries, on Linux
(x86-64) the CPU library. Programs in C, C++, Rust, Go, Julia, R, Lean 4 and Mojo use it without Python. In `identical`
mode Mojolearn returns the same bits on Apple M-series, NVIDIA and AMD GPUs and on Arm and x86-64 CPUs.

Compile and link a C program:

```sh
p=$(brew --prefix mojolearn)
cc program.c -I"$p/include" -L"$p/lib" -lmojolearn_core -Wl,-rpath,"$p/lib"
```

The language packages find the library through these variables:

```sh
export MOJOLEARN_CAPI_DIR="$(brew --prefix mojolearn)/include"
export MOJOLEARN_LIB_DIR="$(brew --prefix mojolearn)/lib"
export MOJOLEARN_RUNTIME_LIB_DIR="$MOJOLEARN_LIB_DIR"
```

Python users install the same library with `pip install mojolearn`.

The formula in this repository is written by each Mojolearn release from `packaging/homebrew/mojolearn.rb.in` in
[github.com/mojolearn/mojolearn](https://github.com/mojolearn/mojolearn); change it there.
