# NLME Laplace: the change of method (2026-11-30 deferred, 2026-12-01 back as directional passes)

Record of what happened to `method='laplace'` of `NonlinearMixedEffects` around 0.9.0. The file keeps its name
because code comments and coverage rows point at it.

## What the jet form cost (why it was deferred on 2026-11-30, lane laplace-defer-1)
- The Laplace outer gradient needs third derivatives of the predictions. They were carried by third-order jets over
  the K structural parameters (56 / 120 / 165 third-order words at K = 5 / 7 / 8), expanded at compile time per width.
- On Apple a Metal library holds one function, so every jet operation was pasted at every site: one Laplace kernel was
  8.5 MB (MK), 38.2 MB (MK3), 54.4 MB (MKX) of Metal code; the MK kernel did not finish compiling in the driver in
  900 s, and split in two it took 21 to 32 s; MK3 and MKX did not start (lane nlme-fable-1's RESULT).
- It needed two extra binary units per column (`_mojolearn_nlme_three_laplace`, `_mojolearn_nlme_ext_laplace` and their
  `_host` twins) and, on NVIDIA, a device workspace and called third-order bodies to fit the kernel frame.

## What replaced it (lane laplace-scratch-1 / laplace-scratch-2)
- Directional passes of eight-word numbers (`nlme/hd.mojo`): with H/2 = L L' and w_c the columns of L^-T,
  d log|H/2| / dx = 1/2 sum_c D_{w_c}^2 (dl/dx), so q (k + nsig) passes of a number carrying three directional
  derivatives give the whole gradient; the third-derivative tensor is never formed. Same objective, same inner
  search rule, exact gradient.
- Five small kernels, the same code at every width (`nlme/laplace_hd.mojo`, `nlme/laplace_hd_columns.mojo`), inside
  the ordinary units (base, ext): 0.02 to 0.95 MB of Metal code each, 6.8 s of driver compile in all on the Apple M4.
- `method='laplace'` and `$ESTIMATION ... LAPLACIAN INTERACTION` are admitted on every column in the default build.
- Bits changed for Laplace on every column together; the lane `nlme` records at the release (RECORD OWED).

## What is still in the tree, and what is owed
- `-D MOJOLEARN_NLME_LAPLACE` (`nlme/layout.mojo` `NLME_LAPLACE_BUILT`) builds the jet form as the B ARM: the
  backends then run the third-order jet objective and the two Laplace-only units serve MK3 and MKX (they are in no
  build, pack, smoke or loader list; the lists to restore for a B-arm wheel are the ones lane laplace-defer-1's
  commit 118de1232a removed).
- OWED: the NVIDIA A/B of the passes against the jet arm (docs/apple-fast/EXPERIMENTS.md, row MOJOLEARN_NLME_LAPLACE),
  then the deletion of the jet arm with the four tombstone parts.
- OWED: one catalogue. `nlme/pk_hd.mojo` repeats `nlme/pk.mojo`'s formulas over the directional number; the merge
  makes `nlme/pk.mojo` generic over its number (FO / FOCE / FOCEI then run the same numbers and their K-jet kernels
  go too).
- The first run of the pass kernels on NVIDIA and AMD (device workspace form) is the L40S smoke's to confirm.

## 2026-12-01 (lane nlme-passes-1): the jets are deleted, every method is directional passes

Andrew, 2026-12-01: "if it is smaller or much smaller JUST REPLACE IT. do not time it." FO, FOCE, FOCEI, the
diagnostics, the EBV variances, the simulation and SAEM moved to the same technique (`nlme/passes.mojo`,
`nlme/passes_columns.mojo`, `nlme/saem.mojo`), and the jet forms are deleted with tombstones
(`docs/TOMBSTONES.md`, MOJOLEARN_NLME_JETS): `nlme/jet.mojo`, the jet catalogue, the jet objective, the per-width
kernels, the jet Laplace B arm with `-D MOJOLEARN_NLME_LAPLACE`, its four Laplace-only units and their bindings. The
owed items above are closed by that change: ONE catalogue (`nlme/pk.mojo`, the former `nlme/pk_hd.mojo`), no B arm,
no NVIDIA A/B gate. The Laplace passes' search is the passes' subject stage (one kernel holds the gradient algebra's
dosing run for every method). Measured sizes and what remains owed: `~/mojolearn-evidence/briefs-20261130/nlme-passes-1-RESULT.md`.
