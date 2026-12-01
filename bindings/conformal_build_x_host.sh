#!/bin/sh
# THE INTEGRATOR RENAMES THIS FILE to bindings/build_x_conformal_host.sh (conformal/REGISTRATION.md, item 1): the
# conformal family's host binding, through the one CPU-only builder.
exec sh "$(dirname -- "$0")/build_host_family.sh" x_conformal "$@"
