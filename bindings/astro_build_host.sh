#!/bin/sh
# lane nf-orbit (2026-12-01): renamed by the integrator to bindings/build_x_astro_host.sh (astro/REGISTRATION.md).
exec sh "$(dirname -- "$0")/build_host_family.sh" x_astro "$@"
