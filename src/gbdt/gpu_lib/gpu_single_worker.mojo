# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device worker: one queue, one dispatch switch, one place that drains.

Reference: `catboost/cuda/cuda_lib/gpu_single_worker.h` and `.cpp` (CatBoost
`54a8143a`). Differences from the reference are listed in the DEVIATION BLOCK.

Their `TGpuOneDeviceWorker` is a thread that pulls commands off a queue and
runs `switch (task->GetCommandType())` (`gpu_single_worker.cpp:69-141`), one
case per `ECommandType`. Read that switch before changing anything here; four
of its cases are guards, not work:

    StreamKernel  submitted to a stream, host does NOT wait -- EXCEPT on
                  stream 0, which first waits for every other stream
                  (`gpu_single_worker.cpp:80-87`)
    WaitSubmit    waits for tasks to be SUBMITTED. It does NOT drain the
                  device (`gpu_single_worker.cpp:107-109`)
    HostTask      drains only when the task is `DeviceBlocking`
                  (`gpu_single_worker.cpp:114-116`)
    FreeStream    waits for submission and drains each freed stream before
                  the id goes back on the free list
                  (`gpu_single_worker.cpp:127-131`)

The one command that always drains is a `DeviceBlocking` host task, which is
what `TCudaSingleDevice::WaitComplete()` sends (`single_device.h:349-351`).
It is NOT the only drain in their tree: `TCudaSingleDevice::StreamSynchronize`
(`single_device.h:342-347`) drains one stream by putting a `TSyncStreamKernel`
on it, and their searcher calls it once per split
(`split_properties_helper.cpp:961`) and twice more per histogram round behind
a multi-stream guard (`:1143`, `:1257`).

A stream that has been drained goes INACTIVE (`gpu_single_worker.h:122-126`),
and `SyncActiveStreams` only visits active ones (`gpu_single_worker.h:194-200`).
So a second `WaitComplete` with nothing launched in between costs zero drains,
not one. That is a load-bearing property of their state machine and it is what
`checks/gpu_lib_worker_check.mojo` asserts.

Their inner `TComputationStream` (`gpu_single_worker.h:35-127`) keeps a queue
of waiting tasks and one running task per stream, and `TryProceedTask` only
submits the next one when the current says `ReadyToSubmitNext`. That is the
mechanism by which `TSplitPointsKernel::Run` gets to issue the six calls of a
whole split (`split_points.cpp:41`, `:56`, `:115`, `:135`, `:143`, `:151`)
without the host ever appearing between them.

================================ DEVIATION BLOCK ======================
Five departures, four of them forced, plus one addition.

**1. No thread.** Theirs runs on its own OS thread so `cudaLaunchKernel`
stays off the host critical path. `DeviceContext.enqueue_function` is already
an async submit, so the drain runs on the calling thread. See
`tasks_queue/single_host_task_queue.mojo` for the open question this leaves.

**2. The kernel body is not stored in the command.** A Mojo kernel is
resolved at comptime by `enqueue_function[f]` and cannot be put in a struct
field, so there is no Mojo spelling of `THolder<IGpuKernelTask>` holding an
arbitrary kernel. Callers launch through `stream_kernel`, which runs their
StreamKernel case and hands back the context to launch on.

**3. `RunningTask` is always empty.** Theirs asks a running task
`ReadyToSubmitNext(stream, context)` (`gpu_single_worker.h:57`) and holds the
next task back until it says yes. We hold no task object and Mojo's submit
returns once the work is on the queue, so a task is submitted the moment it
is added and `try_proceed_task` drains the waiting count in one pass.
`has_tasks()` keeps their `running || waiting` spelling so that the day a
task object exists here, only `try_proceed_task` changes.

**4. `ObjectsToFree` is always empty.** Their lazy-delete list
(`gpu_single_worker.h:161`) is fed by the MemoryDeallocation case, which this
implementation raises on because buffers belong to `DeviceContext`. The list and the
branches that read it (`gpu_single_worker.cpp:83-86`) are kept anyway,
because deleting a branch is how a state machine silently inverts.

Its feeder `TempMemoryAllocatedObjects` (`gpu_single_worker.h:162`), which
`RunIteration` drains into `ObjectsToFree` at the top of every turn
(`gpu_single_worker.cpp:55-58`), has no counterpart at all: it is filled only
by `AllocateTempMemory` (`gpu_single_worker.cpp:10-47`), which is the
`IMemoryManager` half of `PrepareExec` and belongs to the unimplemented
`tasks_impl/kernel_task.h`. With no producer the drain loop would be a loop
over nothing, so it is named here instead of written.

**5. One queue means one COUNTED drain per active stream.** `_device_sync` is
device-wide on Metal, so the second and later iterations of
`sync_active_streams` wait on nothing. They still charge `sync_count`, because
the alternative is a counter that lies about how many stream drains the code
asked for. With `n` active streams a `wait_submit_and_sync` therefore reads as
`n` drains and costs one. Their `SyncStream` is per stream and costs `n`.

**Ours that theirs does not have: `sync_budget`.** CatBoost counts nothing
and refuses nothing. `sync_count`, `launch_count` and `sync_budget` are OURS.
They exist because our old driver called `synchronize` nine times per level
by hand and nobody could see the total; the budget turns a slow afternoon
into an error at the call that caused it. Every device drain in this file
goes through `_device_sync`, so the count cannot be evaded.

Measured, 54 launches on a trivial kernel, three interleaved trials:

    sync after each launch    7.7 / 8.9 / 9.8 ms
    one sync at the end       2.1 / 1.2 / 1.2 ms   and bit-exact
======================================================================
"""

from max.gpu.host import DeviceContext

from .gpu_base import DEFAULT_STREAM, TCudaStream, TCudaStreamsProvider
from .task import ECommandType, TCommand, is_blocking_host_task
from .tasks_queue.single_host_task_queue import TSingleHostTaskQueue


struct TComputationStream(Movable):
    """Their inner `TComputationStream` (`gpu_single_worker.h:35-127`).

    Theirs holds the `TCudaStream`, a queue of waiting tasks and the one
    running task. Ours holds the stream and the counts; see DEVIATION 3.
    """

    var stream: TCudaStream
    var waiting_tasks: Int
    var running_tasks: Int
    var submitted_tasks: Int
    var is_active_flag: Bool

    def __init__(out self, stream: TCudaStream):
        """Their constructor (`gpu_single_worker.h:78-82`), which takes its
        stream straight from the provider."""
        self.stream = stream
        self.waiting_tasks = 0
        self.running_tasks = 0
        self.submitted_tasks = 0
        self.is_active_flag = False

    def get_stream(self) -> TCudaStream:
        """Their `GetStream()` (`gpu_single_worker.h:100-102`)."""
        return self.stream

    def add_task(mut self):
        """Their `AddTask` (`gpu_single_worker.h:89-94`)."""
        self.is_active_flag = True
        self.waiting_tasks += 1
        self.try_proceed_task()

    def try_proceed_task(mut self):
        """Their `TryProceedTask` (`gpu_single_worker.h:108-120`).

        Theirs asks the running task whether it is `ReadyToSubmitNext` before
        swapping the next one in. See DEVIATION 3: submission into a Mojo
        stream completes in place, so every waiting task is immediately
        submittable and the loop drains in one pass.
        """
        while self.waiting_tasks > 0:
            self.waiting_tasks -= 1
            self.submitted_tasks += 1

    def has_tasks(self) -> Bool:
        """Their `HasTasks()` (`gpu_single_worker.h:96-98`), which is
        `!RunningTask.IsEmpty() || WaitingTasks.size()`."""
        return self.running_tasks > 0 or self.waiting_tasks > 0

    def is_active(self) -> Bool:
        """Their `IsActive()` (`gpu_single_worker.h:104-106`)."""
        return self.is_active_flag

    def on_synchronized(mut self) raises:
        """The bookkeeping half of their `Synchronize()`
        (`gpu_single_worker.h:122-126`).

        Theirs is `Stream.Synchronize(); IsActiveFlag = false;
        CB_ENSURE(RunningTask.IsEmpty())`. The drain itself is not here
        because only the worker holds the `DeviceContext`, and every drain has
        to be counted in one place; `TGpuOneDeviceWorker.sync_stream` drains
        and then calls this.
        """
        self.is_active_flag = False
        if self.running_tasks > 0:
            raise Error("Some tasks are not completed")

    def check_completed(self) raises:
        """Their destructor's two checks (`gpu_single_worker.h:84-87`)."""
        if self.running_tasks > 0:
            raise Error("Some tasks are not completed")
        if self.waiting_tasks > 0:
            raise Error("Some tasks are waiting for processing")


struct TGpuOneDeviceWorker(Movable):
    """Their `TGpuOneDeviceWorker` (`gpu_single_worker.h:33`)."""

    var ctx: DeviceContext
    var local_device_id: Int32
    var streams_provider: TCudaStreamsProvider
    var queue: TSingleHostTaskQueue
    var streams: List[TComputationStream]
    var free_streams: List[Int32]
    var objects_to_free: List[UInt64]
    var launch_count: Int
    var sync_count: Int
    var sync_budget: Int
    var stopped: Bool

    def __init__(
        out self,
        var ctx: DeviceContext,
        sync_budget: Int = -1,
        local_device_id: Int32 = 0,
    ):
        """`sync_budget` of -1 means unbounded, which is the default so that
        a probe or a bench is never refused. The tree driver passes a real
        one. See the DEVIATION BLOCK: the budget is ours, not theirs.

        `Stopped` starts `true` in their tree (`gpu_single_worker.h:181`) and
        is cleared when the worker thread enters `Run()` (`cpp:155`). We have
        no thread, so the worker is running from construction.
        """
        self.ctx = ctx^
        self.local_device_id = local_device_id
        self.streams_provider = TCudaStreamsProvider()
        self.queue = TSingleHostTaskQueue()
        self.streams = List[TComputationStream]()
        self.free_streams = List[Int32]()
        self.objects_to_free = List[UInt64]()
        self.launch_count = 0
        self.sync_count = 0
        self.sync_budget = sync_budget
        self.stopped = False
        # Their `Run()` creates the default stream before the loop and makes
        # it the thread's default (`gpu_single_worker.cpp:162-163`).
        self.create_new_computation_stream()

    # ---------------------------------------------------------------- drains

    def _device_sync(mut self) raises:
        """The single point where this implementation waits on the device.

        OURS, not theirs: the budget check. Their `SyncStream` is a bare
        `cudaStreamSynchronize`. Every drain in this file funnels through
        here so `sync_count` cannot be evaded and a caller that exceeds its
        budget hears about it at the call that did it.
        """
        if self.sync_budget >= 0 and self.sync_count >= self.sync_budget:
            raise Error(
                String("sync budget exceeded: ")
                + String(self.sync_count + 1)
                + " drains against a budget of "
                + String(self.sync_budget)
                + ". Every drain past the budget is host round trips the"
                + " control plane was implemented to remove, so this is an error"
                + " and not a warning."
            )
        self.sync_count += 1
        self.ctx.synchronize()

    def sync_stream(mut self, id: Int32) raises:
        """Their `SyncStream` (`gpu_single_worker.h:227-229`).

        On Metal one queue backs every handle, so the drain is device-wide.
        Over-ordering never produces a wrong answer; see the DEVIATION BLOCK
        in `gpu_base.mojo`.
        """
        var idx = Int(id)
        if idx < 0 or idx >= len(self.streams):
            raise Error(
                String("SyncStream: no stream ") + String(id)
            )
        self._device_sync()
        self.streams[idx].on_synchronized()

    def check_running_tasks(mut self) -> Bool:
        """Their `CheckRunningTasks` (`gpu_single_worker.h:202-213`)."""
        var has_running = False
        for i in range(len(self.streams)):  # small-loop(streams: streams): polls the few device streams, no data
            if self.streams[i].is_active():
                if self.streams[i].has_tasks():
                    has_running = True
                    self.streams[i].try_proceed_task()
        return has_running

    def wait_all_task_to_submit(mut self):
        """Their `WaitAllTaskToSubmit` (`gpu_single_worker.h:184-192`).

        Theirs spins, yielding every 1000 turns, until no stream still has a
        task the device has not been handed. It does NOT wait for the device.
        There is no spin here because `try_proceed_task` submits everything
        it is given (DEVIATION 3), so the loop settles on the first pass.
        """
        while self.check_running_tasks():
            pass

    def sync_active_streams(mut self, skip_default: Bool = False) raises:
        """Their `SyncActiveStreams` (`gpu_single_worker.h:194-200`).

        Only ACTIVE streams are drained. A stream goes inactive the moment it
        is synchronised (`gpu_single_worker.h:124`), so draining twice in a
        row costs one drain, not two.
        """
        var first = 1 if skip_default else 0
        for i in range(first, len(self.streams)):  # small-loop(streams: streams): drains the few active device streams, no data
            if self.streams[i].is_active():
                self.sync_stream(Int32(i))

    def delete_objects(mut self) raises:
        """Their `DeleteObjects` (`gpu_single_worker.h:215-220`).

        Their list holds `IFreeMemoryTask`s and this calls `Exec()` on each.
        Ours is always empty; see DEVIATION 4.
        """
        if len(self.objects_to_free) > 0:
            raise Error(
                "objects_to_free is non-empty, which cannot happen while"
                " MemoryDeallocation raises. See `gbdt/NOT_IMPLEMENTED.tsv`."
            )

    def wait_submit_and_sync(mut self, skip_default: Bool = False) raises:
        """Their `WaitSubmitAndSync` (`gpu_single_worker.h:285-289`).

        This is what a `DeviceBlocking` host task runs, and a
        `DeviceBlocking` host task is what `TCudaSingleDevice::WaitComplete()`
        sends (`single_device.h:349-351`).
        """
        self.wait_all_task_to_submit()
        self.sync_active_streams(skip_default)
        self.delete_objects()

    def wait_complete(mut self) raises:
        """Their `TCudaSingleDevice::WaitComplete()` (`single_device.h:349`)
        and their `TCudaManager::WaitComplete()` (`cuda_manager.h:239-241`).

        Theirs launches a `TBlockingSyncDevice` host task, so the drain is the
        HostTask case reaching `WaitSubmitAndSync`
        (`gpu_single_worker.cpp:111-118`), not a call the manager makes
        itself.

        This is one of the two KINDS of drain in their tree, not the only
        drain. The other is `stream_synchronize` below, which their searcher
        calls once per split (`split_properties_helper.cpp:961`). An earlier
        version of this docstring claimed it was the only one; their own
        searcher falsifies that.
        """
        self.wait_submit_and_sync()

    def stream_synchronize(mut self, stream: TCudaStream) raises:
        """Their `TCudaSingleDevice::StreamSynchronize`
        (`single_device.h:342-347`), which is two commands:

            LaunchKernel(TSyncStreamKernel(), streamHandle);
            //ensure all jobs to stream we submitted to GPU
            EmplaceTask<TWaitSubmitCommand>();

        `TSyncStreamKernel::Run` is exactly `stream.Synchronize()`
        (`tasks_impl/kernel_task.h:313-317`), so the drain happens INSIDE the
        StreamKernel case, after that case's own stream-0 guard, and the
        `TWaitSubmitCommand` after it waits for submission only
        (`gpu_single_worker.cpp:107-109`).

        Transcribing all three steps rather than calling `sync_stream`
        directly is what keeps the ACTIVE flags right: the stream-0 guard
        clears every other active stream (`gpu_single_worker.cpp:80-87`), and
        a version that only drained the named stream would leave those
        streams marked active and pay for them again at the next
        `wait_submit_and_sync`.
        """
        self.stream_kernel(stream)
        self.sync_stream(stream.get_stream())
        self.wait_all_task_to_submit()

    # --------------------------------------------------------------- streams

    def create_new_computation_stream(mut self):
        """Their `CreateNewComputationStream`
        (`gpu_single_worker.h:291-293`). The `TComputationStream` constructor
        is what takes a stream from the provider
        (`gpu_single_worker.h:79`)."""
        self.streams.append(
            TComputationStream(self.streams_provider.request_stream())
        )

    def request_stream_impl(mut self) -> Int32:
        """Their `RequestStreamImpl` (`gpu_single_worker.h:295-303`).

        The id is an INDEX into `streams`, which is what a command's stream id
        means everywhere in their worker (`gpu_single_worker.cpp:88`,
        `Streams[streamId]`). It is not the provider's handle.
        """
        if len(self.free_streams) == 0:
            self.free_streams.append(Int32(len(self.streams)))
            self.create_new_computation_stream()
        var id = self.free_streams[len(self.free_streams) - 1]
        _ = self.free_streams.pop()
        return id

    def request_stream(mut self) -> TCudaStream:
        """Their `ECommandType::RequestStream` case
        (`gpu_single_worker.cpp:120-123`)."""
        return TCudaStream(self.request_stream_impl())

    def free_stream(mut self, stream: TCudaStream) raises:
        """Their `ECommandType::FreeStream` case
        (`gpu_single_worker.cpp:125-132`).

        Theirs waits for submission, drains each stream, and only then puts
        the id back on the free list. The `TComputationStream` itself stays
        alive at that index; the provider handle it holds is returned when
        the worker stops (`gpu_single_worker.cpp:175`).
        """
        var ids = List[Int32]()
        ids.append(stream.get_stream())
        self.free_streams_impl(ids^)

    def free_streams_impl(mut self, var ids: List[Int32]) raises:
        """The body of their FreeStream case, which frees a LIST
        (`gpu_single_worker.cpp:126-131`).

        The `id == 0` refusal is not in their case body; it is
        `CB_ENSURE(streamId != 0)` one level up, in
        `TCudaSingleDevice::FreeStream` (`single_device.h:334-337`), so their
        `UserFreeStreams` can never hold it. This implementation has no such level, so
        the check sits where the list is read. The value refused is the same.
        """
        self.wait_all_task_to_submit()
        for i in range(len(ids)):  # small-loop(ids: stream ids): frees the few listed streams, no data
            var id = ids[i]
            if id == 0:
                raise Error("Error: can't free the default stream")
            self.sync_stream(id)
            self.free_streams.append(id)

    # ---------------------------------------------------------------- launch

    def stream_kernel(mut self, stream: TCudaStream = DEFAULT_STREAM) raises:
        """Their `ECommandType::StreamKernel` case
        (`gpu_single_worker.cpp:77-93`). Records the launch. Does NOT wait,
        UNLESS the stream is the default one.

        The reference guard: a kernel on stream 0 first waits for every
        other stream to submit, drains every OTHER active stream, and, if
        anything is pending deletion, deletes it and drains stream 0 too
        (`gpu_single_worker.cpp:80-87`). That is what makes the default stream
        an ordering point across streams.

        The caller launches on `self.ctx` immediately after. Every launch in
        the tree is expected to be bracketed by one of these, which is what
        makes `launch_count` mean something.
        """
        var stream_id = stream.get_stream()
        var idx = Int(stream_id)
        if idx < 0 or idx >= len(self.streams):
            raise Error(
                String("StreamKernel: no stream ")
                + String(stream_id)
                + ". Streams come from request_stream(); their worker indexes"
                + " Streams[streamId] directly (gpu_single_worker.cpp:88)."
            )

        if stream_id == 0:
            self.wait_all_task_to_submit()
            self.sync_active_streams(True)
            if len(self.objects_to_free) > 0:
                self.delete_objects()
                self.sync_stream(0)

        self.launch_count += 1
        self.streams[idx].add_task()

    # -------------------------------------------------------------- the switch

    def reset(mut self, command: TCommand) raises:
        """Their `Reset` (`gpu_single_worker.h:305-323`).

        Theirs drops both memory providers and rebuilds them at the requested
        sizes. Memory belongs to `DeviceContext` here, so the rebuild has no
        counterpart and a request for a non-zero size is refused rather than
        accepted and ignored. The shutdown spelling `TResetCommand(0.0, 0)`
        (`single_device.h:252`) is honoured: there is nothing to rebuild.
        """
        if command.gpu_memory_part != 0.0 or command.pinned_memory_size != 0:
            raise Error(
                "Reset with a non-zero memory size has no counterpart in this"
                " implementation: memory providers are owned by DeviceContext. See"
                " `gbdt/NOT_IMPLEMENTED.tsv`."
            )

    def run(mut self, mut command: TCommand) raises -> Bool:
        """Their dispatch switch (`gpu_single_worker.cpp:69-145`).

        Same cases, same order. The ones with no single-device meaning raise
        rather than silently doing nothing, because a silent no-op is exactly
        how `enqueue_copy(dst_buf=, src_ptr=device)` cost this implementation a day.

        `command` is `mut` and not `var` for the same reason: their
        RequestStream case WRITES to the command (`gpu_single_worker.cpp:122`,
        `IRequestStreamCommand::SetStreamId`), and taking it by value would
        make that write land in a temporary and vanish.

        Returns their local `shouldStop` (`gpu_single_worker.cpp:50`), which
        only the StopWorker case sets. It is NOT their `Stopped` member: that
        one is cleared when `Run()` is entered and set only after the post-loop
        checks pass (`gpu_single_worker.cpp:155`, `:179`), so a worker whose
        checks fail never reports itself stopped.
        """
        var type = command.get_command_type()

        if type == ECommandType.Reset:
            self.wait_submit_and_sync()
            self.reset(command)
        elif type == ECommandType.StreamKernel:
            self.stream_kernel(command.stream)
        elif type == ECommandType.MemoryAllocation:
            raise Error(
                "MemoryAllocation is not routed through the worker in this"
                " implementation. Buffers are owned by the caller through"
                " DeviceContext. See `gbdt/NOT_IMPLEMENTED.tsv`."
            )
        elif type == ECommandType.MemoryDeallocation:
            raise Error(
                "MemoryDeallocation is not routed through the worker in this"
                " implementation. See `gbdt/NOT_IMPLEMENTED.tsv`."
            )
        elif type == ECommandType.WaitSubmit:
            # `gpu_single_worker.cpp:107-109`. Submission only. NOT a drain.
            self.wait_all_task_to_submit()
        elif type == ECommandType.HostTask:
            # `gpu_single_worker.cpp:111-118`. Theirs then runs the task body
            # through `Exec(*this)`; a host task body cannot be stored here
            # for the same reason a kernel body cannot (DEVIATION 2), so the
            # caller runs it around this call.
            if is_blocking_host_task(command.get_host_task_type()):
                self.wait_submit_and_sync()
        elif type == ECommandType.RequestStream:
            command.set_stream_id(self.request_stream_impl())
        elif type == ECommandType.FreeStream:
            self.free_streams_impl(command.streams.copy())
        elif type == ECommandType.StopWorker:
            self.wait_submit_and_sync()
            return True
        else:
            # `gpu_single_worker.cpp:139-141` is `Y_UNREACHABLE()`, because a
            # SerializedCommand is deserialised into a real command before the
            # switch (`gpu_single_worker.cpp:65-67`). Deserialisation exists to
            # receive a command from another host over MPI; this implementation is
            # single host. See `gbdt/NOT_IMPLEMENTED.tsv`.
            raise Error(
                "SerializedCommand is unreachable: it exists to ship a"
                " command to another host over MPI, and this implementation is single"
                " host. See `gbdt/NOT_IMPLEMENTED.tsv`."
            )

        return False

    def run_iteration(mut self) raises -> Bool:
        """Their `RunIteration` (`gpu_single_worker.cpp:49-152`), minus the
        blocking `InputTaskQueue.Wait` on an empty queue: there is no producer
        thread to wait for.

        Returns their `shouldStop` (`gpu_single_worker.cpp:50`, `:151`).
        """
        _ = self.check_running_tasks()
        if self.queue.is_empty():
            return False
        var command = self.queue.dequeue()
        return self.run(command)

    def drain_queue(mut self) raises:
        """Their `Run()` loop and everything after it
        (`gpu_single_worker.cpp:165-179`).

        Theirs breaks on `shouldStop` and THEN runs the post-loop checks. So
        does this: a StopWorker command that arrives through the queue has to
        reach the same leak checks a direct `stop()` does, or the queue path
        becomes the way to skip them.
        """
        while not self.queue.is_empty():
            if self.run_iteration():
                self._finish_run()
                return

    def add_task(mut self, var command: TCommand):
        """Their `TSingleHostTaskQueue::AddTask` reached through the worker."""
        self.queue.add_task(command^)

    def is_running(self) -> Bool:
        """Their `IsRunning()` (`gpu_single_worker.h:353-355`), which is
        `!Stopped`."""
        return not self.stopped

    def stop(mut self) raises:
        """Their StopWorker case followed by the post-loop
        (`gpu_single_worker.cpp:134-138`, then `:171-179`), for a caller that
        never put a command on the queue. `TCudaManager.stop` is that caller.
        """
        self.wait_submit_and_sync()
        self._finish_run()

    def _finish_run(mut self) raises:
        """Their post-loop block (`gpu_single_worker.cpp:171-179`).

        Every one of these is a CB_ENSURE in their tree, and each catches a
        different way of leaking: a command queued after the stop, a stream
        handed out and never freed, an object still pending deletion.

        `Stopped = true` is the LAST line of theirs (`:179`), after every
        check. A worker that fails one of them is still running, which is what
        makes the failure visible instead of tidy.
        """
        if not self.queue.is_empty():
            raise Error("Error: found tasks after stop command")
        if (1 + len(self.free_streams)) != len(self.streams):
            raise Error(
                String("Error: ")
                + String(len(self.streams) - 1 - len(self.free_streams))
                + " user streams were never freed"
            )
        if len(self.objects_to_free) > 0:
            raise Error("Error: objects are still pending deletion")
        for i in range(len(self.streams)):
            self.streams[i].check_completed()
            self.streams_provider.free_stream(self.streams[i].get_stream())
        self.streams.clear()
        self.free_streams.clear()
        self.objects_to_free.clear()
        self.stopped = True

    def reset_counters(mut self):
        """OURS, not theirs. Per-tree accounting: `structure_searcher` calls
        this on entry so `sync_count` reads per tree and not per process."""
        self.launch_count = 0
        self.sync_count = 0
