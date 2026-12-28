# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CROSS-VENDOR SOCKETS OF THE C LIBRARY (lane P1c, 2026-12-07): resolve, listen, accept, connect and the bound
port, as typed Mojo over libc with no interpreter. The door's forms (bindings/native_posix_transport_unpack.mojo
`posix_resolve` / `posix_open` / `posix_accept`, bindings/native_transport_door.mojo `transport_listen` / `_accept` /
`_connect` / `transport_address`) bracket each blocking libc call with a GIL release; the C library holds no GIL, so
these are the same calls without the bracket (the readiness wait and the transfer are already core's:
core/native_posix_transport_run.mojo `posix_ready_run`, `posix_transfer_run`). Two copies of the socket code exist
until the Python pass: the door's is deleted when the generated Python adapter serves cross_vendor (AGENTS.md "The
order"); the Python door is not edited by this lane.

THE HOST NAME (lane caps-behind-c, 2026-12-10). Encoded as the door encoded it (bindings/native_idna_door.mojo, Python's
IDNA codec): core/native_idna_impl.mojo `idna_encode_host`, IDNA 2003 with Unicode 3.2's tables in the core
(core/idna_tables_generated.mojo); an ASCII host reads no table.

Cost: one resolver call per listen / connect, one accept per worker, once per run (never per step). Serial by
nature: one socket operation each.
"""
from std.ffi import c_int, c_uint, external_call
from std.sys.info import CompilationTarget
from core.native_idna_impl import idna_encode_host  # lane caps-behind-c: a non-ASCII host (was refused)
from core.native_posix_transport_run import (
    PosixBytes, PosixWords, posix_errno, posix_failure, posix_close, posix_again, posix_deadline,
    posix_socket_prepare, posix_ready_run,
)


def cross_host_text(host: String) raises -> String:
    """The host as the resolver reads it (module note): "" any address; any other host its IDNA 2003 ASCII form
    (core/native_idna_impl.mojo `idna_encode_host`, the old door's `_transport_host`: an ASCII host whose labels are
    1 to 63 characters comes back as given; lane caps-behind-c: a non-ASCII host was refused here)."""
    var view = host.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one host name)
        if Int(view[i]) == 0:
            raise Error("ValueError: transport: hostname contains NUL")
    return idna_encode_host(host)


def _resolve(var host: String, port: Int, passive: Bool) raises -> Int:
    """getaddrinfo (the door's `posix_resolve`, no GIL bracket): the first addrinfo's address."""
    var hints = Array[Int, 6](fill=0)
    var fields = MutPointer[c_int, MutUntrackedOrigin](unsafe_from_address=Int(hints.unsafe_ptr()))
    fields[unsafe_offset=0] = c_int(1 if passive else 0)  # AI_PASSIVE on Linux and Darwin.
    fields[unsafe_offset=2] = 1  # SOCK_STREAM
    var service = String(port)
    var hostname = Optional[PosixBytes](None)
    if host != "":
        hostname = PosixBytes(unsafe_from_address=Int(host.as_c_string_span().ptr()))
    var result = Array[Int, 1](fill=0)
    var service_pointer = service.as_c_string_span().ptr()
    var status = external_call["getaddrinfo", c_int](hostname, service_pointer, hints.unsafe_ptr(), result.unsafe_ptr())
    var number = posix_errno()
    _ = host
    _ = service^
    _ = hints
    if status != 0:
        var system_error = -11  # EAI_SYSTEM
        comptime if CompilationTarget.is_macos():
            system_error = 11
        if Int(status) == system_error:
            posix_failure("getaddrinfo", number)
        raise Error("transport: address resolution failed (EAI " + String(status) + ")")
    return result[0]


def cross_socket_open(host: String, port: Int, timeout: Float64, listening: Bool) raises -> Int:
    """A listening (bind + listen 128) or connected nonblocking descriptor: the door's `posix_open`, each resolved
    endpoint in turn, the last failure's words when none opens."""
    if listening and (port < 0 or port > 65535):
        raise Error("transport: port outside [0, 65535]")
    if not listening and (port < 1 or port > 65535):
        raise Error("transport: remote port outside [1, 65535]")
    var first = _resolve(cross_host_text(host), port, listening)
    var current = first
    var failure = String("transport: no resolved network endpoint")
    try:
        while current != 0:  # driver-loop: try each resolved IPv4/IPv6 endpoint
            var info = PosixWords(unsafe_from_address=current)
            var fields = MutPointer[c_int, MutUntrackedOrigin](unsafe_from_address=current)
            var address = info[unsafe_offset=3]
            comptime if CompilationTarget.is_macos():
                address = info[unsafe_offset=4]
            var kind = fields[unsafe_offset=2]
            comptime if CompilationTarget.is_linux():
                kind |= 0x80800  # SOCK_CLOEXEC | SOCK_NONBLOCK atomically.
            var fd = Int(external_call["socket", c_int](fields[unsafe_offset=1], kind, fields[unsafe_offset=3]))
            if fd >= 0:
                try:
                    posix_socket_prepare(fd)
                    if listening:
                        var enabled = Array[c_int, 1](fill=c_int(1))
                        var level = 1
                        var option = 2
                        comptime if CompilationTarget.is_macos():
                            level = 65535
                            option = 4
                        if external_call["setsockopt", c_int](c_int(fd), c_int(level), c_int(option), enabled.unsafe_ptr(), c_uint(4)) != 0:
                            posix_failure("SO_REUSEADDR", posix_errno())
                        if external_call["bind", c_int](c_int(fd), PosixBytes(unsafe_from_address=address), c_uint(fields[unsafe_offset=4])) != 0:
                            posix_failure("bind", posix_errno())
                        if external_call["listen", c_int](c_int(fd), c_int(128)) != 0:
                            posix_failure("listen", posix_errno())
                    else:
                        var status = external_call["connect", c_int](c_int(fd), PosixBytes(unsafe_from_address=address), c_uint(fields[unsafe_offset=4]))
                        if status != 0:
                            var number = posix_errno()
                            var pending = number == 115 or number == 114
                            comptime if CompilationTarget.is_macos():
                                pending = number == 36 or number == 37
                            if number == 4 or (not pending and not posix_again(number)):
                                posix_failure("connect", number)
                            posix_ready_run(fd, True, posix_deadline(timeout))
                            var problem = Array[c_int, 1](fill=c_int(0))
                            var size = Array[c_uint, 1](fill=c_uint(4))
                            var level = 1
                            var option = 4
                            comptime if CompilationTarget.is_macos():
                                level = 65535
                                option = 0x1007
                            if external_call["getsockopt", c_int](c_int(fd), c_int(level), c_int(option), problem.unsafe_ptr(), size.unsafe_ptr()) != 0:
                                posix_failure("SO_ERROR", posix_errno())
                            if problem[0] != 0:
                                posix_failure("connect", Int(problem[0]))
                    return fd
                except error:
                    failure = String(error)
                    posix_close(fd)
                    if failure.startswith("InterruptedError:"):
                        raise error^
            else:
                failure = "transport: socket failed (errno " + String(posix_errno()) + ")"
            current = info[unsafe_offset=5]
    finally:
        if first != 0:
            external_call["freeaddrinfo", NoneType](PosixBytes(unsafe_from_address=first))
    raise Error(failure)


def cross_socket_accept(fd: Int, timeout: Float64) raises -> Int:
    """One accepted, prepared descriptor (the door's `posix_accept`)."""
    var deadline = posix_deadline(timeout)
    while True:  # driver-loop: accept readiness can race another OS event
        posix_ready_run(fd, False, deadline)
        var child = -1
        comptime if CompilationTarget.is_linux():
            child = Int(external_call["accept4", c_int](c_int(fd), Optional[PosixBytes](None), Optional[PosixBytes](None), c_int(0x80800)))
        else:
            child = Int(external_call["accept", c_int](c_int(fd), Optional[PosixBytes](None), Optional[PosixBytes](None)))
        if child >= 0:
            try:
                posix_socket_prepare(child)
            except:
                posix_close(child)
                raise
            return child
        var number = posix_errno()
        if not posix_again(number):
            posix_failure("accept", number)


def cross_socket_port(fd: Int) raises -> Int:
    """The bound port of `fd` (the door's `transport_port`: getsockname, IPv4 or IPv6)."""
    var storage = Array[Int64, 16](fill=Int64(0))  # sockaddr_storage: 128 bytes, aligned
    var length = Array[c_uint, 1](fill=c_uint(128))
    var status = external_call["getsockname", c_int](c_int(fd), storage.unsafe_ptr(), length.unsafe_ptr())
    if status != 0:
        posix_failure("socket address", posix_errno())
    var bytes = PosixBytes(unsafe_from_address=Int(storage.unsafe_ptr()))
    var family = Int(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=Int(bytes))[])
    var ipv6 = 10
    comptime if CompilationTarget.is_macos():
        family = Int(bytes[unsafe_offset=1])
        ipv6 = 30
    if family != 2 and family != ipv6:
        raise Error("transport: socket address is not IPv4 or IPv6")
    var port = (Int(bytes[unsafe_offset=2]) << 8) | Int(bytes[unsafe_offset=3])
    _ = storage^
    return port
