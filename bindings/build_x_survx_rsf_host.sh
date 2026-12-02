#!/bin/sh
# The random survival forest (survx family)'s CPU binding (lane nf-portfolio-rsf). REGISTRATION: renamed to bindings/build_x_survx_rsf_host.sh.
exec sh "$(dirname -- "$0")/build_host_family.sh" x_survx_rsf "$@"
