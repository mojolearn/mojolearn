# SPDX-License-Identifier: Apache-2.0
"""The linked native checks: Mojo programs that reach the product through the Mojo adapter (src/mojo_api) over the
BUILT C library, as every language does, and compile no core module. tools/ops/native_testsuite.sh `link` builds each
`# native-check:` file here with an include root holding only checks/, mojo_api/ and this directory as `native`
(their shared helpers are `native.parity_a_public`, `native.parity_a_graphs`, `native.parity_a_files`)."""
