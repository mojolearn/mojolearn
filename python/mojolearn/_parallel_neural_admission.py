# SPDX-License-Identifier: Apache-2.0
"""Import-time native record admission for parallel training boundaries."""


def connect(context, owner_cls, pool_cls):
    # ABI setup only. Public operations pass this completed native record;
    # no product operation calls this Python function.
    import _socket
    source = context['admission']
    admission = dict(source)
    fields = (
        '_pool', '_update_pool', 'model', 'logical_shards',
        '_lock', '_opt', '_session', '_config', '_schedule',
        '_handle',
    )
    records, guards = list(source['records']), list(source['guards'])
    # SmallMLPTrainer's record layout left with it (2026-12-01); the owner's stays.
    for cls in (owner_cls,):  # glue: connect the exact public owner record layout
        descriptor = next(vars(base)['__dict__'] for base in cls.__mro__ if '__dict__' in vars(base))  # glue: retain native dictionary descriptor at connection time
        records.append((cls, descriptor.__get__, fields))
        namespace = vars(cls)
        names = fields + ('__dict__', '__getattribute__', '__getattr__', '__setattr__')
        guards.append((namespace, tuple((name, namespace.get(name)) for name in names), cls, cls.__mro__))  # glue: freeze attribute layouts before runtime
        if cls is owner_cls:
            admission['owner_fields'] = descriptor.__get__
    admission['records'] = tuple(records)
    admission['guards'] = tuple(guards)
    admission['metadata_fields'] = source['metadata_fields'] + (
        'logical_shards', '_session', '_config', '_schedule',
        '_handle',
    )
    # Worker sockets are the native POSIX transport's PyCapsule owners
    # (bindings/native_transport_door.mojo _transport_own, since 60209fa2a), not
    # _socket.socket. A capsule has no Python-level hooks, and the transport
    # validates the capsule name before every use. _socket.CAPI is a capsule,
    # so its type is the exact CPython capsule type on every supported Python.
    # A process pool handle is the pool's native owner object: a compiled type
    # with no Python-level hooks, no dictionary and no attributes.
    admission['opaque_types'] = source['opaque_types'] + (type(_socket.CAPI), pool_cls)
    admission['scalar_types'] = source['scalar_types'] + (range,)
    connected = dict(context)
    connected['admission'] = admission
    return connected
