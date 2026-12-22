# Ask for Modular: lend a foreign framework's Apple GPU buffer to a DeviceContext (local draft, never sent)

Written by lane w683 (2026-12-23), task L3 of `docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md`. Nothing is
sent upstream (Andrew, 2026-11-30); this file is the record. The stream ask beside it is lane w603a's
`~/mojolearn-evidence/w603/MODULAR_ASK_stream_wait.md` (a DeviceContext cannot wait on a stream it did not create).

## What each vendor needs for zero-copy sharing inside one process, and what the toolchain gives today

- NVIDIA (CUDA). A framework's tensor is a device address in the process's unified address space. Mojo's
  `DeviceBuffer[dtype](ctx, pointer, count, owning=False)` wraps it without a copy, and the core uses exactly that
  form today (`src/autograd/program_device_execution.mojo` `_foreign_words`: the device run reads each input and writes
  each caller output through such a view). Served. What sharing needs: the same device (the library runs on device 0
  of the process's visible devices, so the caller's tensor must be on `cuda:0`: refused in words otherwise), and the
  caller's work on the buffer finished before the call (no stream wait exists: the adapter synchronizes once, the
  stream ask). Open question for the first NVIDIA run (lane L6 of the plan): whether `DeviceContext` binds the device's
  PRIMARY context (the one the CUDA runtime, hence PyTorch, uses); if it makes its own context, a kernel reading
  another context's allocation relies on the unified address space and is to be confirmed on the box, never assumed.
- AMD (ROCm / HIP). The same `owning=False` view over a HIP device address; HIP has one address space per device and
  no context separation to cross. Served, under the same device-0 and synchronization rules.
- Apple (Metal). A Metal buffer is an `MTLBuffer` object, not a raw device address: PyTorch's MPS tensors expose no
  supported raw pointer through DLPack (kDLMetal export is not offered for MPS) and MAX exposes no Metal buffer a C
  caller can lend. Mojo's `DeviceBuffer` has no constructor over an existing `MTLBuffer` (no external, non-owning
  Metal buffer). NOT SERVED: the core refuses a kDLMetal tensor in words naming `.cpu()` (`src/core/dlpack_in.mojo`,
  `src/autograd/session_op_admit.mojo` `device_input`), and the documented fallback is the caller's own host copy
  (PyTorch `.cpu()`, MAX `Buffer.to(CPU())`), one copy made by the caller's library, never silently by the core.

## The smallest asks (either is enough for Apple)

1. `DeviceBuffer[dtype](ctx, mtl_buffer_handle: Int, offset: Int, count: Int, owning=False)` on the Metal
   `DeviceContext`: a non-owning view of an existing `MTLBuffer` of the same `MTLDevice` (the handle as an integer,
   the way DLPack's kDLMetal `data` carries an `id<MTLBuffer>`), usable as a kernel argument and in `enqueue_copy`.
2. Or the reverse, for outputs: a way to export a `DeviceBuffer` the context owns as its `MTLBuffer` handle, so a
   framework on the same device can wrap it (PyTorch's MPS, MLX) without a copy.

## Reproducer (to write when asked)

A Mojo program on an Apple GPU that allocates an `MTLBuffer` through Metal itself, fills it, and tries to read it from
a kernel launched on `DeviceContext()`: today there is no constructor to hand the buffer to the kernel. It needs the
laptop's GPU only; it is not written here because a lane runs nothing.

## Until then

Apple GPU tensors cross by the caller's host copy, in every language (the L4 wrappers refuse a Metal array in the
core's words). NVIDIA and AMD tensors are read and written device to device with one device copy in and one out per
call; whether those two copies can go (borrowed buffers for the call) is the measurement of lane L6. (Audit w683a: on
CUDA / HIP the toolchain is not what keeps them: the non-owning view exists; the library's own executor resolves every
buffer its replay reads through its registry and pool, sequence/exec_device.mojo `DeviceExec._find`, so a foreign slot
needs a change there, not an ask: autograd/program_device_execution.mojo, the note above `_OwnedBytes`.)
