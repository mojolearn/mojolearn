#!/bin/sh
# The optimize family's CPU binding (lane nf-lpqp). REGISTRATION: renamed to bindings/build_x_optimize_host.sh.
exec sh "$(dirname -- "$0")/build_host_family.sh" x_optimize "$@"
