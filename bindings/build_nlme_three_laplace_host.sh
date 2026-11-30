#!/bin/sh
exec sh "$(dirname -- "$0")/build_host_family.sh" nlme_three_laplace "$@"
