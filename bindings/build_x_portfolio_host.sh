#!/bin/sh
# The portfolio family's CPU binding (lane nf-portfolio-rsf). REGISTRATION: renamed to bindings/build_x_portfolio_host.sh.
exec sh "$(dirname -- "$0")/build_host_family.sh" x_portfolio "$@"
