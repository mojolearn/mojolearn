#!/bin/sh
# The chem family's host binding (lane nf-chem). THE INTEGRATOR RENAMES THIS FILE to bindings/build_chem_host.sh.
exec sh "$(dirname -- "$0")/build_host_family.sh" chem "$@"
