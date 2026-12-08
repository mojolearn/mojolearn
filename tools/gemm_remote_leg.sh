#!/bin/sh
# DEVIATION 536 -- ONE GUARDED RUNPOD LEG: an identity payload taken to a
# second and a third vendor, and the box terminated afterwards.
#
#   tools/gemm_remote_leg.sh nvidia                 DRY RUN. Rents nothing.
#   tools/gemm_remote_leg.sh amd                    DRY RUN. Rents nothing.
#   tools/gemm_remote_leg.sh nvidia --rent          RENTS. BILLS. One hour.
#   tools/gemm_remote_leg.sh nvidia --payload phase8 --rent
#                                                   RENTS. Phase 8 of
#                                                   tools/e1_bootstrap.sh:
#                                                   SEVEN lanes, not one.
#   tools/gemm_remote_leg.sh reap [pod-id]          orphan recovery
#
# **THE DEFAULT IS A DRY RUN AND THAT IS DELIBERATE.** Renting needs BOTH
# `--rent` on the command line AND `RUNPOD_API_KEY` in the environment. A
# typo, a stale shell-history line, a copy-paste out of the runbook -- none
# of them can start a bill.
#
# WHAT THIS IS FOR
# ================
# `gemm/IDENTICAL_FP32_CONTRACT.md` profile `mojolearn.identical.gemm.fp32.v1`
# claims that one source, built under `NUMERIC_IDENTICAL`, produces the SAME
# FP32 BITS on any GPU. Everything needed to test that claim except the other
# GPUs is finished on this desk: the contract, both oracles, the device
# kernel, its sabotage gates, the column sweep, the price harness. The one
# thing a Mac cannot answer is whether the claim holds on silicon that is not
# Apple's, and this file is the repeatable, credential-safe, self-expiring
# procedure that answers it.
#
# It is the sibling of `tools/e2_remote_leg.sh` (the identity lane's
# DigitalOcean leg) and it is deliberately NOT a copy of it. See "TWO LANES,
# TWO PROVIDERS" below.
#
# TWO PAYLOADS, ONE SET OF GUARDS
# ===============================
# The safety path -- pre-flight, the detached dead-man armed BEFORE the
# create, arm-before-work, the ready timeout, the key on stdin, `git archive`
# at a pinned sha, the payload run detached and polled, terminate-and-verify,
# one vendor per leg -- is the same for both. Only what runs on the box
# differs.
#
#   --payload gemm    (default)  gemm_device_check.mojo, then
#       `tools/gemm_card.sh device`, under IDENTICAL. The Apple side is
#       generated HERE by this script and the two cards are diffed HERE. One
#       lane, one profile, one answer, and this file is the whole procedure.
#
#   --payload phase8             `tools/e1_bootstrap.sh`, UNMODIFIED, whose
#       phase 8 writes SEVEN lanes' cards in both modes (gemm, cd, kde,
#       linkage, svm, metrics and mamba) into `<run>/lanes/*.card`. That
#       directory is fetched to `$OUT/e1/<stamp>-runpod-<vendor>/`,
#       recorded in `$OUT/e1_dir.txt`, and the verdict is
#       `tools/e3_round_judge.sh` section 7 -- THIS LEG DOES NOT DIFF THOSE
#       CARDS. It gets them home, intact, attributed and mode-witnessed.
#
# WHY phase8 RUNS THE BOOTSTRAP RATHER THAN A COPY OF PHASE 8. A copy would
# be a second list of lanes to keep in step with `tools/e1_bootstrap.sh` and
# `tools/e3_round_judge.sh`, and the day they gained `mamba` (2026-08-23) the
# copy would have gone on producing a green six-lane leg with the new lane
# silently absent. The cards the judge reads have to come out of the program
# the judge is named after. The cost of that choice is that phase8 pays for
# phases 0-7 as well: measured on DigitalOcean at commit 144aa5b, the whole
# bootstrap was 27 minutes (H100) and 18 minutes (MI325X) on images that
# ALREADY HAD PIXI -- a cold `pixi install` here is the risk to the hour, and
# it is why the phase8 body bounds the bootstrap with `timeout` and keeps a
# reserve for the fetch. A leg that runs out of hour then comes home with the
# lanes that finished instead of being killed by its own watchdog holding
# every card.
#
# THE mamba LANE, TWICE, BECAUSE BOTH SURPRISE PEOPLE:
#   * ITS FAST ARM HAS NEVER BEEN BUILT ANYWHERE. A
#     `PHASE8-FINDING: mamba [fast]` line is EXPECTED, is information, and is
#     not an abort. `tools/e1_bootstrap.sh` says so at the lane itself.
#   * ITS SHAPE MUST NOT BE WIDENED ON A RENTED BOX. `mamba_check.mojo` reads
#     `MOJOLEARN_MAMBA_CHECK_B` / `_L` / `_DM` and every shape is another
#     compile inside the lease. The remote body UNSETS all three rather than
#     assuming the pod's environment is empty.
#
# WHAT THIS CANNOT TELL YOU
# =========================
#  1. **A matching card is not proof the computation was identical.** Each
#     record is a hash over a buffer at a checkpoint. Two different code
#     paths can land on the same bits, a buffer can be right for the wrong
#     reason, and anything not hashed is invisible. Absence of divergence is
#     evidence about the buffer, not about the algorithm. This is
#     `tools/identity_trace_diff.py`'s own limit and it is inherited whole.
#  2. **It does not replace the local column sweep and the local column
#     sweep does not replace it.** `tools/gemm_column_invariance.sh` compiles
#     three vendor COLUMNS onto ONE backend, so it cannot see FMA contraction
#     (IDENTITY_PATHS row 9), denormal policy, or `sqrt` rounding, which are
#     properties of the BACKEND. The standing proof that a backend can be
#     wrong in a way only its own silicon shows: NVIDIA's `sqrt` is not
#     correctly rounded on 180,714 of 2^20 patterns, 176,577 of them on
#     normals. No amount of green on this Mac would have found that. That is
#     the entire reason this file exists.
#  3. It says nothing about SPEED. Timing belongs to the identity lane and no
#     number produced here is a timing number (archive/plans/IDENTICAL_GEMM_PLAN.md, "LANE
#     BOUNDARY", working rules). A rented box under an hour lease, with a
#     cold pixi cache and a shared host, is the worst timing instrument in
#     this project.
#  4. It does not prove the pod stopped billing. It CHECKS, by asking the API
#     after the terminate, and it prints what it got. Read that line.
#
# TWO LANES, TWO PROVIDERS, AND WHY THAT IS NOT AN ACCIDENT
# =========================================================
# `archive/plans/IDENTICAL_GEMM_PLAN.md`'s RENTING section, amended 2026-08-23:
#
#     identity / E2 lane   DigitalOcean droplets, their e2_remote_leg.sh
#     this lane            RunPod, tools/runpod_guard.sh arm FIRST
#
# The two lanes MUST NOT share a provider account. The identity lane's
# DigitalOcean GPU quota is ONE droplet at a time; a second lane taking it
# would not error, it would silently queue their leg behind this one's, and
# the failure would look like slowness rather than like contention.
#
# **THE TWO PROVIDERS FAIL DIFFERENTLY AND NEITHER GUARD TRANSFERS.**
#   DigitalOcean bills until the droplet is DESTROYED. Power-off does not
#   stop it. That is how a 90-second job once billed 10h48m (~$41).
#   RunPod restarts a container that exits. Measured on a real pod on
#   2026-08-23: the credential-free `kill 1` watchdog fired exactly on time,
#   the container exited, **RunPod brought it straight back up**, billing
#   never paused, and the watchdog had been wiped -- leaving the box LESS
#   protected than an unguarded one, because the lease file on this end still
#   claimed it was guarded. Read `tools/runpod_guard.sh`'s header in full
#   before changing one line of the safety path here.
#
# THE SAFETY STORY, IN THE ORDER THE CODE ENFORCES IT
# ===================================================
#  0. Two pre-flight GETs that cost nothing: this lane must not already have
#     a pod up, and no unexpired lease may be sitting in the lease directory.
#     Double-renting is the cheapest orphan to prevent and the easiest to
#     cause by re-running a script that failed late.
#  1. **A DETACHED DEAD-MAN IS ARMED ON THIS MACHINE, BEFORE THE CREATE
#     CALL** (DEVIATION 862). The pod is then created, and from that instant
#     to step 3 the box is BILLING AND ITS OWN WATCHDOG DOES NOT EXIST YET.
#     That window is bounded IN CODE by --ready-timeout (default 600s), and
#     the timeout is a loop IN THIS PROCESS -- so if this process is killed
#     inside the window, the loop dies with it and only the dead-man is left.
#     The dead-man is keyed by pod NAME as well as by id, because the worst
#     case in this file is a create that succeeded and an id nobody parsed.
#  2. SSH comes up.
#  3. **THE LEASE IS ARMED BEFORE ANY WORK.** `tools/runpod_guard.sh arm`
#     installs an on-pod watchdog that DELETEs this pod through the API at
#     the deadline; that survives this Mac going away, which is the whole
#     requirement, and it is why `arm` REFUSES without a key rather than
#     pretending. **If arm refuses, the box is not used -- it is
#     TERMINATED.** A box that cannot be armed is an orphan that has not
#     happened yet.
#  4. Work runs, DETACHED ON THE BOX, polled from here (DEVIATION 863). A
#     dropped ssh no longer kills the payload and no longer makes this leg
#     mistake a cut-off run for a finished one. Terminate happens at the END
#     OF THE WORK, not at the end of the lease. The lease is the backstop for
#     when this session disappears; it is not the plan.
#  5. Teardown is an EXIT trap, so every failure path above reaches it, and
#     it VERIFIES the termination by asking the API instead of assuming the
#     DELETE worked. It prints the lease's remaining minutes at exit, which
#     is the one number that says how close this run came to needing the
#     backstop.
#
#     LAYER ONE is the on-pod watchdog (survives this Mac). LAYER TWO is the
#     `reap` this script performs from here (reclaims the DISK, which keeps
#     accruing on RunPod even after container exit stops GPU billing). LAYER
#     THREE, added by DEVIATION 862, is the detached dead-man of step 1, and
#     it is the only one that covers the window before layer one exists. All
#     three, always, because they cover different failures. The teardown
#     CANCELS the dead-man only when the pod is confirmed gone; if the
#     terminate could not be verified it is deliberately LEFT ARMED and said
#     so, because that is precisely the run it was written for.
#
# ONE HOUR IS A HARD CAP. --minutes above 60 is refused BY NAME. Extending is
# re-arming (`tools/runpod_guard.sh extend`), each extension is a decision a
# human makes, and there is deliberately no `disarm` anywhere in this path.
#
# THE API KEY
# ===========
# The key never appears in an argv, on this machine or on the pod, and never
# in a tracked file.
#   * Locally: curl reads the Authorization header from a 0600 config file
#     via `-K`. Writing that file uses the SHELL BUILTIN `printf`, so no
#     process is spawned and there is no argv to leak into. A previous
#     version of the guard leaked a key into `ps` while carrying a comment in
#     the same edit claiming it did not, so this file does not assert the
#     property -- the dry run CHECKS it (see `leg_rehearse`, checks K1-K5),
#     including a sabotage that proves the checker is not inert.
#   * On the pod: the key arrives on ssh STDIN into a 0600 file, never in a
#     command line. After arming, the pod's own `ps` output is dumped to a
#     file and searched with `grep -F -f <keyfile>` -- the pattern comes from
#     a FILE, so the check itself does not leak what it is looking for.
#   * `tools/runpod_guard.sh arm` used to pass the key to the pod inside the
#     ssh command string, so for the ~1 second that arm ran it was in the
#     argv of the remote `sh -c` that sshd spawns AND in ssh's own argv
#     here. CLOSED 2026-08-24: the guard sends its credential on ssh stdin
#     into a 0600 curl config and the watchdog uses `curl -K`. The dry run's
#     C10 proves it with a stub ssh that records its own argv, and C11 does
#     the same for the guard's `reap`.
#   * BECAUSE THAT IS CLOSED, THE POST-ARM CHECK IS NOW AN ASSERTION. A
#     `KEY_VISIBLE_IN_PS` result used to be an expected residue to record;
#     it is now an unexplained exposure, and this leg exits non-zero for it
#     and asks for the key to be rotated.
#
# HOW THE SOURCE GETS ONTO THE BOX, AND WHY IT IS `git archive`
# =============================================================
# Four candidates, three rejected for reasons this repository has already
# paid for:
#   rsync of the working tree -- REJECTED. Four sessions share this
#     checkout right now. The first E2 legs rsync'd a worktree that carried
#     another session's numerics flip and a `.git` that was a worktree
#     POINTER FILE, and the remote had no repository at all. A leg must ship
#     a COMMIT, not whatever the tree happened to hold at 11:04.
#   git clone from the origin -- REJECTED. The repository is private, so
#     this needs a credential ON THE RENTED BOX, which is the one thing the
#     whole guard design is trying to avoid putting there.
#   git bundle -- REJECTED, narrowly. It is exact, but `git bundle create`
#     needs a REF ("Refusing to create empty bundle" for a bare sha), so
#     `tools/e2_remote_leg.sh` force-creates a branch in the shared
#     checkout. This lane does not mutate refs in a checkout three other
#     sessions are working in.
#   git archive at a pinned SHA -- CHOSEN. Exact by construction, needs no
#     credential on the box, mutates nothing here, and its content is the
#     COMMIT rather than the worktree.
#
# The box therefore has NO `.git`, exactly like the E1U AMD leg, so commit
# attribution cannot come from `git rev-parse` there. It comes from two
# sides instead:
#   * `commit.txt`, written HERE from `git rev-parse`, so the card is filed
#     against the commit that produced it and can never be attributed to a
#     later one;
#   * `source_sha256.txt`, computed over every `.mojo` file with the same
#     recipe on both ends (the recipe `tools/e1_unsupervised.sh` introduced
#     after the AMD leg's `commit.txt` read "unknown"). The Mac's copy is
#     computed from the EXTRACTED ARCHIVE, not from the worktree, so the two
#     hashes agreeing is a measurement of the transport and not a belief
#     about it. They must match or the leg goes red before any card is read.
# And because the LOCAL card is generated from the WORKING TREE while the
# remote runs the COMMIT, `--rent` additionally REFUSES on a dirty tree for
# every path that can reach the bits. One variable is the device. A local
# uncommitted edit is a second variable and it is invisible in the cards.
#
# THE CONTAMINATION GUARD, WHICH IS NOT OPTIONAL
# ==============================================
# The mode is READ BACK from the remote run's own banner and the leg fails if
# it is not IDENTICAL. Passing `-D MOJOLEARN_NUMERIC_IDENTICAL=1` proves
# nothing: a build that lands in another session's window compiles the other
# arm and every label inside it agrees with the binary (DEVIATION 514, three
# mislabelled measurements in one day). `tools/check_linalg_column_invariance.sh`
# has exactly this guard and this is the same shape. It survives the `-D`
# migration for the same reason it was written: a mis-plumbed define is
# exactly as invisible as a lost flip, and this line is the only thing that
# sees either. BOTH remote artifacts are checked -- the card's log and the
# device-check's log -- because they are two separate builds.
#
# WHAT IN THIS FILE HAS NEVER RUN AGAINST A REAL POD
# ==================================================
# Said up front rather than discovered at $2.39/hr. As of DEVIATION 536,
# NOTHING below `leg_create_pod` has been executed against RunPod. The dry
# run exercises argument validation, the guard's refusal paths, the local
# card, the mode read-back including its contaminated case, the differ in
# both outcomes, the key hygiene checks including a sabotage, and a POSIX
# syntax check of the remote body -- all of it, every time. What it CANNOT
# exercise without billing:
#   * the create call's request and response shape. `RP_CREATE_PATH`, the
#     JSON body, and the id/ssh parsing are written from the REST v2 shape
#     the guard's DELETE already uses. Confirm them with the free GETs in
#     the runbook (`GET /v2/gpu-types`, `GET /v2/pods`) BEFORE the first
#     paid run; a wrong `gpuTypeIds` entry must make the create FAIL rather
#     than silently hand back a different GPU, and the leg records what it
#     actually got in `remote/gpu.txt` so a substitution is visible.
#   * `LEG_GPU_*` and `LEG_IMAGE_*` below are DEFAULTS, not measurements.
#   * whether the images have `pixi`, and how long `pixi install` takes on a
#     cold box. That is the main risk to the one-hour cap.
#   * THE DEAD-MAN FIRING (DEVIATION 862) and THE POLL LOOP SEEING A REAL
#     DETACHED RUN (DEVIATION 863). The dry run composes the dead-man,
#     syntax-checks it, proves its key is in no argv, and RUNS IT against
#     stub `curl` and stub `sleep` so the DELETE it would issue is recorded
#     (checks M1-M4). What no dry run can exercise is the API answering it,
#     or an ssh actually dropping mid-poll.
#   * EVERYTHING THE phase8 PAYLOAD DOES ON THE BOX. `tools/e1_bootstrap.sh`
#     has run on DigitalOcean droplets many times and on a RunPod pod never;
#     its five bindings builds, its pixi environments and its phase-8
#     compiles are what fills the hour, and whether `bash`, `timeout` and
#     `git` are on the image is unmeasured here. The fetch of the bootstrap
#     directory, the commit.txt rewrite and the lane mode read-back are
#     rehearsed against planted artifacts on every dry run, but they have
#     never seen a real one.
# The first paid run is therefore a bring-up run. Budget it as one, and read
# the runbook's "first paid run" section before starting it.
#
# ENVIRONMENT
#   RUNPOD_API_KEY                 required by --rent. Never logged.
#   MOJOLEARN_RUNPOD_PODS_PATH     bring-up only: the pods REST path this leg
#                                  lists, creates and deletes through
#                                  (default /v2/pods). It does NOT move the
#                                  on-pod watchdog's endpoints.
#   MOJOLEARN_RUNPOD_KEY_FILE      read the key from this file instead, so it
#                                  need not be in shell history. The file
#                                  must be 0600 and outside this repository;
#                                  both are checked.
#   MOJOLEARN_GEMM_LEG_MINUTES     lease minutes (default 60, hard cap 60)
#   MOJOLEARN_EVIDENCE_ROOT       raw output root (default $HOME/mojolearn-evidence)
#   MOJOLEARN_GEMM_LEG_OUT         explicit result directory; otherwise a stamped
#                                  directory under $MOJOLEARN_EVIDENCE_ROOT/e1g
#   MOJOLEARN_GEMM_LEG_LOCAL_CARD  reuse an existing Apple card instead of
#                                  generating one. The card must have come
#                                  from the same commit; nothing can check
#                                  that for you, which is why the default is
#                                  to generate.
#   MOJOLEARN_GEMM_CARD_FULL       passed through to BOTH sides identically
#                                  (1 removes the host shape cap). One
#                                  variable is the device.
#   MOJOLEARN_IDENTITY_TRACE_DUMP  passed through to the remote card run so a
#                                  SECOND leg can bring `.bin` sidecars home
#                                  for the differ's cell-level step. It is a
#                                  SUBSTRING match; keep it narrow.
#   MOJOLEARN_GEMM_LEG_PAYLOAD     gemm, phase8, speed, or mamba;
#                                  --payload wins.
#   MOJOLEARN_BINCACHE             the R2 binding cache (tools/bincache.py,
#                                  tools/bincache_leg.sh). DEFAULT 1: before
#                                  the payload this leg presigns the cache
#                                  entries for THIS box's arch and image and
#                                  pipes them into /root/.mojolearn_bincache/
#                                  urls.tsv (0600, credentials never leave
#                                  the Mac), and after the fetch it promotes
#                                  whatever the box built to its content
#                                  address. A body opts in per binding with
#                                  `python3 tools/bincache.py build
#                                  bindings/build_X.sh`; the bodies that do
#                                  are tools/gpu_class_gaps_{nvidia,amd}_leg.sh,
#                                  tools/two_device_par_class_amd_leg.sh and
#                                  tools/gap_column_leg.sh. Set it to 0 to
#                                  compile everything from source -- and note
#                                  that a qualification leg (--qualify) never
#                                  uses the cache whatever this says.
#   MOJOLEARN_GEMM_LEG_EXTRA       gemm payload only: a local POSIX sh file
#                                  shipped to /root/gemm_leg_extra.sh and run
#                                  on the box AFTER the device check and the
#                                  card, from /root/mojolearn with pixi on
#                                  PATH; its stdout/stderr land in
#                                  remote/extra.log and anything it writes
#                                  under /root/gemm_leg_out comes home with
#                                  the fetch. This is how a lane runs its
#                                  timing drivers on the same box and lease
#                                  as the identity gates, without a second
#                                  rental and without holding a pod open by
#                                  hand (the GEMM lane, 2026-09-09).
#   MOJOLEARN_GEMM_LEG_APPLE_DIR   phase8 only: the Apple bootstrap directory
#                                  this box's column will be judged against.
#                                  The default is the newest one under
#                                  bench/results/e1/ that has a lanes/
#                                  directory AND records this commit.
#   MOJOLEARN_GEMM_LEG_WORK_TIMEOUT phase8/speed/mamba: seconds the payload
#                                  may run on the box. 0 (default) derives it
#                                  from the lease minus a 600s fetch-and-
#                                  terminate reserve.
#   MOJOLEARN_GEMM_LEG_REHEARSAL   internal interlock. When 1, any paid call
#                                  aborts. Set on the children the dry run
#                                  spawns so a rehearsal can never rent.
set -e

# The snapshot below re-execs this file from /tmp, where `dirname $0` is no
# longer the repository. REPO is therefore resolved ONCE, here, from the
# original path, and carried across the exec in the environment.
if [ -n "${MOJOLEARN_LEG_REPO:-}" ]; then
    cd "$MOJOLEARN_LEG_REPO"
else
    cd "$(dirname "$0")/.."
fi
REPO="$(pwd)"
MOJOLEARN_LEG_REPO="$REPO"
export MOJOLEARN_LEG_REPO
# Build-path time limits: tools/release_limits.sh is their one source
# (read from the repository, not the /tmp snapshot of this file).
. "$REPO/tools/release_limits.sh"

# ---------------------------------------------------------------------------
# DEVIATION 1882 -- RUN FROM AN IMMUTABLE SNAPSHOT OF THIS FILE.
#
# `sh` does not read a script into memory. It reads it LAZILY, BY BYTE
# OFFSET, returning to the file for the next command after each one it runs.
# So editing this file while a leg is executing it shifts every offset past
# the edit out from under the running shell.
#
# That is not hypothetical. On 2026-08-25 this file was edited and committed
# at 18:05 while a leg started at 17:58 was still inside it. The shell
# resumed mid-word inside a comment and tried to execute `SERTED,` -- the
# tail of `ASSERTED,` on line 3961 -- and died at exit 127 BEFORE THE FETCH.
# The payload on the box had finished correctly. Four tree lanes had been
# measured. The pod was terminated on schedule with every log still on it,
# and `et` and `iforest` were lost.
#
# A LEG RUNS FOR AN HOUR AND AN HOUR IS LONG ENOUGH TO WANT TO EDIT
# SOMETHING. So the fix is not a rule about not editing; it is this. The
# first thing this script does is copy itself somewhere the working tree
# cannot reach, make the copy READ-ONLY, and re-exec into it. From that
# point the working tree can be edited, committed, rebased or deleted and
# the running leg does not notice.
#
# MOJOLEARN_LEG_SNAPSHOT is how the copy knows it is the copy. It carries
# the path so the banner can print where the leg is actually running from,
# and unsetting it by hand only buys back the bug.
if [ -z "${MOJOLEARN_LEG_SNAPSHOT:-}" ]; then
    _snapdir="${TMPDIR:-/tmp}/mojolearn-leg-snapshot-$$"
    mkdir -p "$_snapdir"
    _snap="$_snapdir/gemm_remote_leg.sh"
    cat "$0" > "$_snap"
    # 555, not 444: NOT WRITABLE is the whole point, but the dry run's
    # rehearsal checks re-invoke "$0" DIRECTLY, and a snapshot without the
    # execute bit turns all seven of them into exit 126.
    chmod 555 "$_snap"
    MOJOLEARN_LEG_SNAPSHOT="$_snap"
    export MOJOLEARN_LEG_SNAPSHOT
    # The snapshot outlives this exec and nothing else will remove it, so it
    # is removed by the copy's own exit trap, not here.
    exec /bin/sh "$_snap" "$@"
fi

# ---------------------------------------------------------------------------
# defaults and the vendor table
# ---------------------------------------------------------------------------

# UNVERIFIED DEFAULTS -- see "WHAT IN THIS FILE HAS NEVER RUN" above.
LEG_GPU_NVIDIA="${MOJOLEARN_GEMM_LEG_GPU_NVIDIA:-NVIDIA GeForce RTX 4090}"
LEG_GPU_AMD="${MOJOLEARN_GEMM_LEG_GPU_AMD:-AMD Instinct MI300X OAM}"
LEG_IMAGE_NVIDIA="${MOJOLEARN_GEMM_LEG_IMAGE_NVIDIA:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}"
LEG_IMAGE_AMD="${MOJOLEARN_GEMM_LEG_IMAGE_AMD:-rocm/dev-ubuntu-22.04:6.4.1-complete}"

# The API host is overridable ONLY so the termination-verification path can be
# exercised without a pod: point it at a dead port and every query comes back
# 000, which is the "could not confirm" branch -- the single most important
# message in this file and one that would otherwise never have run. It is not
# a production knob. `tools/runpod_guard.sh` has its own hardcoded host and
# this does not move it.
# DEVIATION 1871 -- THE DEFAULT MOVED TO rest.runpod.io/v1 BECAUSE
# api.runpod.io/v2 REFUSES THIS BODY. Measured 2026-08-25, HTTP 422:
#
#   "$: missing property 'image'"
#   "$: additional properties 'allowedCudaVersions', 'cloudType',
#    'containerDiskInGb', 'gpuCount', 'gpuTypeIds', 'imageName',
#    'interruptible', 'supportPublicIp', 'volumeInGb' not allowed"
#
# So v2 is a DIFFERENT SCHEMA, not a different host for the same one. The
# body this file composes is v1's, confirmed field for field against
# rest.runpod.io/v1/openapi.json's PodCreateInput, which lists every one of
# the properties v2 rejected.
#
# DEVIATION 867 predicted exactly this and left the host overridable and the
# path NOT, which is a knob that cannot fix the thing it is for; DEVIATION
# 972 later made the path overridable too. What was still wrong was the
# DEFAULT, so a leg run without either override armed a dead-man, called a
# paid endpoint and got a 422. It cost nothing this time -- the create is the
# first paid call and it failed -- but the next schema drift might not fail
# so cleanly, which is why this is a default change and not a runbook line.
RP_HOST="${MOJOLEARN_RUNPOD_API_HOST:-https://rest.runpod.io}"
# v1 is deprecated and is kept ONLY as a fallback for the DELETE, for the
# reason tools/runpod_guard.sh gives at the same seam: this is the only thing
# standing between an orphan and the bill, and an API deprecation that
# silently 404s would disarm every terminate at once.
RP_HOST_V1="${MOJOLEARN_RUNPOD_API_HOST_V1:-https://rest.runpod.io}"
# DEVIATION 867 -- THE PODS PATH IS OVERRIDABLE, FOR THE BRING-UP RUN ONLY.
# `/v2/pods` under api.runpod.io is written from the shape
# tools/runpod_guard.sh's DELETE already uses and it has NEVER been confirmed
# for a LIST or a CREATE on this account. If the account's pods REST surface
# turns out to be rest.runpod.io/v1 instead, the host was already overridable
# and the path was not, so the leg could be told half of the truth and no
# more -- which is a knob that cannot fix the thing it is for. Confirm both
# with the free GETs in archive/evidence/gemm/E1G_RUNBOOK.md BEFORE the first paid run; a
# wrong path makes the pre-flight GET non-2xx and the leg refuses to create
# anything, which is the safe direction and is where this will show up.
# THE GUARD'S OWN ENDPOINTS DO NOT MOVE WITH THIS. The on-pod watchdog walks
# its own hardcoded v2-then-v1 pair, so the box still self-terminates however
# this is set. That separation is deliberate: the layer that survives this
# Mac must not depend on an environment variable set on this Mac.
RP_PODS_PATH="${MOJOLEARN_RUNPOD_PODS_PATH:-/v1/pods}"
# The shared GraphQL fallback (2026-12-04: rest.runpod.io NXDOMAIN). rp_call below and the Mac dead-man answer a
# list, get, create or delete through https://api.runpod.io/graphql when REST is unreachable, with the same
# REST-shaped body; tools/runpod_graphql.py decides when (a create only when REST provably never got the request).
LEG_GQL="$(cd "$(dirname "$0")" && pwd)/runpod_graphql.py"
# The guard's lease directory, mirrored (not owned) so a terminate can leave
# `check` and `list` telling the truth afterwards.
LEASE_DIR="${MOJOLEARN_LEASE_DIR:-bench/results/runpod_leases}"

# THE PAYLOAD. See "TWO PAYLOADS" above. `gemm` is this lane's original leg;
# `phase8` runs tools/e1_bootstrap.sh so that phase 8's seven lanes come home
# for tools/e3_round_judge.sh section 7.
PAYLOAD="${MOJOLEARN_GEMM_LEG_PAYLOAD:-gemm}"
# Optional numerical-source pin; the orchestration script still snapshots itself.
SOURCE_REF=""
# speed only. ONE FAMILY PER LEASE; see the refusal above for why that is
# arithmetic rather than taste.
#   gemmseq    gemm + transformer + mamba. torch is already in the image, so
#              this family installs almost nothing and is the cheapest leg.
#   classical  the cuML and cuVS opponents. Pays a RAPIDS install.
#   forest     CatBoost, XGBoost and LightGBM, both devices each. Pays a
#              LightGBM-from-source build for its CUDA arm.
SPEED_FAMILY="${MOJOLEARN_SPEED_FAMILY:-gemmseq}"
# `trees` and `forest` are the SAME family and `trees` is the better name.
# The lane list is gbdt-symmetric, gbdt-depthwise, gbdt-lossguide, rf, et and
# iforest -- BOOSTING IS IN IT. Calling the family `forest` reads as though
# the gradient-boosted learners were somewhere else, and they are not.
#
# THE NORMALIZATION IS NOT HERE. It has to run AFTER the argument loop, or it
# only ever reaches the environment form and never `--family trees`. That is
# where it was, and `--family trees` was refused by a message that offered
# `trees` as the accepted spelling in the same breath.
# THE LOAD LADDER (trees family only).
#
# `year` stops at 463,715 rows and `covtype` at 522,911, and every NVIDIA
# tree ratio this project has is from that size. Half a million rows is not
# where a GPU tree learner is decided. SPEED_DATASET=higgs plus a SPEED_ROWS
# list runs the SAME lane at several row counts in ONE lease, so the answer
# to "does the gap close with load" is a column and not an opinion.
#
# Empty SPEED_ROWS means one run at the dataset's shipped size, which is the
# old behavior exactly.
# The LightGBM CUDA learner is a FIFTEEN-TO-THIRTY MINUTE source build in a
# sixty-minute lease. It is worth that in the lossguide lane, where LightGBM
# is the algorithm's own author. It is not worth it in a load-ladder leg
# whose lanes are symmetric boosting and forests, where LightGBM is a
# secondary opponent and the build would cost half the rungs.
SPEED_LGBM_CUDA="${MOJOLEARN_SPEED_LGBM_CUDA:-1}"
# OPPONENTS ARE MEASURED ONCE PER TUPLE AND READ FROM A TABLE, SO THEY ARE OFF
# BY DEFAULT (2026-09-17). bench/OPPONENT_REFERENCE.md holds one row per
# (GPU model, driver, library version, dataset or shape, parameters); a round
# measures OUR arm and quotes the row. Installing CatBoost, XGBoost, LightGBM
# and RAPIDS on a box that is going to read a number out of a file spends
# several minutes of a sixty-minute lease on nothing, and the LightGBM CUDA
# source build alone has been measured at fifteen to thirty of them.
#
# `--opponents` turns them back on, and it is what a leg that OWES A MISSING
# ROW passes. It is not a refresh switch: re-running an opponent that already
# has a row is the violation this default exists to stop.
SPEED_OPPONENTS="${MOJOLEARN_SPEED_OPPONENTS:-0}"
# The opponent wheels come from R2, pinned by size and sha256, not from PyPI.
# 1 lets the box resolve from PyPI instead, which reintroduces the dependency
# on PyPI being up and on a resolver picking the same version twice.
SPEED_PYPI_OPPONENTS="${MOJOLEARN_SPEED_PYPI_OPPONENTS:-0}"
# Concurrent legs on one account. The pre-flight normally REFUSES to rent
# while any mojolearn-gemm-* pod is up, and that refusal is the orphan guard:
# a leg that finds someone else's pod cannot know whether it is a live run or
# a leak. With this flag it warns and names them instead of dying. Safe only
# because every teardown targets its own POD ID and every dead-man is keyed
# by its own pod NAME, so two legs never reap each other.
LEG_ALLOW_CONCURRENT="${MOJOLEARN_LEG_ALLOW_CONCURRENT:-0}"
SPEED_DATASET="${MOJOLEARN_SPEED_DATASET:-}"
SPEED_ROWS="${MOJOLEARN_SPEED_ROWS:-}"
SPEED_ROUNDS="${MOJOLEARN_SPEED_ROUNDS:-5}"
SPEED_SIZE="${MOJOLEARN_SPEED_SIZE:-shipped}"
# PER ARM, in seconds. One lane that hangs must not eat the lease that
# fifteen other lanes are waiting for, and a lane whose driver spins on a
# shape nobody sized for an H100 is the likeliest way this leg loses its
# hour. 600 is deliberately generous for a measurement and deliberately
# far below the lease.
ARM_BUDGET="${MOJOLEARN_SPEED_ARM_BUDGET:-600}"
# PER DRIVER BUILD. Separate from the arm budget because a first-ever CUDA
# compile of a 2,400-line driver is a different order of wait from a
# measurement, and because a compile that hangs must not be given the whole
# lease on the theory that it might be nearly done.
BUILD_BUDGET="${MOJOLEARN_SPEED_BUILD_BUDGET:-900}"
# PER PIP INSTALL. RAPIDS is a multi-gigabyte resolve and is the single step
# that can consume a lease and return nothing.
PIP_BUDGET="${MOJOLEARN_SPEED_PIP_BUDGET:-900}"
# LightGBM's CUDA learner is not in any wheel and is measured at fifteen to
# thirty minutes from source. Bounded so a build that goes wrong cannot take
# the whole forest family with it.
LGBM_BUILD="${MOJOLEARN_SPEED_LGBM_BUILD:-1500}"
# Filled in after the lane list function is defined; see leg_speed_lanes.
SPEED_LANES=""
# phase8 only: the Apple column this box's column will be judged against.
APPLE_DIR="${MOJOLEARN_GEMM_LEG_APPLE_DIR:-}"
APPLE_MISSING=0
# Bounded payloads only, and it is the same idea as --ready-timeout: work is
# bounded IN CODE. The lease's watchdog is the backstop for a dead session,
# not a schedule, and a box killed by its own watchdog mid-bootstrap dies
# with every card still on it because the fetch never runs. 0 means "the
# lease minus the reserve".
WORK_TIMEOUT="${MOJOLEARN_GEMM_LEG_WORK_TIMEOUT:-0}"
# DEVIATION 972: which e1_bootstrap phases the box runs. EMPTY MEANS ALL, so
# every existing caller is unchanged. Set it to 8 to answer one lane question
# for the price of a compile instead of an hour.
#
# Leg 12 is why. The full bootstrap took fifty minutes on an RTX 4090 and died
# on the work bound at phase 5 with identical_cards=0, and --minutes is capped
# at 60 BY NAME, so on that box a full round does not fit in a lease at all.
# A phase-8-only run measured 74 SECONDS on the M4 and produced all seven lane
# cards BYTE-IDENTICAL to the full run's, which is the evidence that skipping
# 0-7 does not move a lane card.
#
# A PHASE-SUBSET COLUMN IS NOT A ROUND. Judge sections 1-6 will fail on it,
# correctly. Only section 7 is answerable. tools/e1_bootstrap.sh says the same
# thing at more length and it is the file that enforces it.
E1_PHASES="${MOJOLEARN_GEMM_LEG_E1_PHASES:-}"

# PHASE 9'S BUILD SET. Thirty builds (ten bindings x three tiers) took FIFTY
# MINUTES on a rented RTX 4090 and the work bound then killed the first
# measurement arm: a whole lease spent building, no answer brought home. The
# default here is the four bindings whose lanes carry the order-dependence
# phase 9 is about -- k-means/k-NN, the gbdt histogram flush, DBSCAN and the
# linear surfaces, and the GEMM whose cuBLAS run-to-run status is the open
# question. Set MOJOLEARN_GEMM_LEG_P9_BINDINGS to widen it on a box with time.
P9_BINDINGS="${MOJOLEARN_GEMM_LEG_P9_BINDINGS:-build.sh build_gbdt.sh build_estimators.sh build_linalg.sh}"
# PHASE 9'S LANE SET, for the same reason the build set is settable and with a
# sharper edge: phase 9 measures the lanes it is GIVEN, and a lane whose
# binding was not in P9_BINDINGS reports REFUSED with its import error. Running
# all sixteen against a three-binding build set therefore spends the lease
# producing thirteen refusals. Empty means all of them.
#
# The pairing is the point and it is not checked by anything: P9_LANES names
# lanes, P9_BINDINGS names the .so those lanes call into, and getting them out
# of step is how a leg comes home REFUSED rather than measured. Recorded in
# leg.txt beside e1_phases so a narrowed lane set can never read as a full one.
P9_LANES="${MOJOLEARN_GEMM_LEG_P9_LANES:-}"
# PHASE 9'S TIER SET and the BREAK-IT probe (2026-08-29). An identity leg
# sets P9_TIERS=identical (ten builds, not thirty) and P9_BREAK=1 to run
# the old tools/identity_break.py (deleted; at 838ad63a2e) on every estimator; see e1_bootstrap.sh phase 9.
P9_TIERS="${MOJOLEARN_GEMM_LEG_P9_TIERS:-}"
P9_BREAK="${MOJOLEARN_GEMM_LEG_P9_BREAK:-0}"
P9_DIAG="${MOJOLEARN_GEMM_LEG_P9_DIAG:-}"
# THE LINUX WHEEL LEGS (2026-08-29, bindings/linux/leg.sh). P9_ONLY_DIAG=1
# makes phase 9 run NOTHING but the diag script, P9_DIAG_TIMEOUT bounds it
# (the bootstrap's default of 2400 s is too short for thirty builds plus the
# gates), and the two WHEEL_* values reach bindings/linux/leg_diag_install.sh
# so the install-smoke leg knows which version to pip install from which
# index. All four are exported on the box, all four are recorded in leg.txt.
P9_ONLY_DIAG="${MOJOLEARN_GEMM_LEG_P9_ONLY_DIAG:-0}"
P9_DIAG_TIMEOUT="${MOJOLEARN_GEMM_LEG_P9_DIAG_TIMEOUT:-2400}"
WHEEL_VERSION="${MOJOLEARN_WHEEL_VERSION:-}"
WHEEL_INDEX="${MOJOLEARN_WHEEL_INDEX:-testpypi}"
# MOJOLEARN_GPU_ARCHS reaches bindings/build.sh on the box and decides which
# GPU architectures a set is compiled for. Unset means "the build box's own
# device and nothing else", which is what shipped in 0.3.0 and what made a
# wheel that only runs on an H100. Recorded in leg.txt so a set's coverage is
# a property of the leg record and not of somebody's shell history.
GPU_ARCHS="${MOJOLEARN_GPU_ARCHS:-}"
BYTE_LM_PYTHON=${MOJOLEARN_BYTE_LM_PYTHON:-python3}
case "$BYTE_LM_PYTHON" in ''|*[!A-Za-z0-9_./-]*) echo 'Byte LM interpreter must be a literal executable path' >&2; exit 2 ;; esac
# DEVIATION 2682. Empty is the certified b2-l32 campaign and is the default.
# Only a shape whose schedule is COMMITTED can be asked for, because the capture
# refuses against a manifest that is not in the tree, and finding that out on a
# leased box costs the lease.
BYTE_LM_SHAPE=${MOJOLEARN_BYTE_LM_SHAPE:-}
case "$BYTE_LM_SHAPE" in ''|4,32) ;; *) echo "Refusing byte-LM shape '$BYTE_LM_SHAPE'; 4,32 is the only committed second shape" >&2; exit 2 ;; esac
# A lease dedicated to the second shape captures only that shape, because one
# work deadline does not hold two 128-step captures. Refused without a shape,
# since skipping the certified captures and capturing nothing else would rent a
# box to build a binding.
BYTE_LM_SHAPE_ONLY=${MOJOLEARN_BYTE_LM_SHAPE_ONLY:-0}
case "$BYTE_LM_SHAPE_ONLY" in
    0) ;;
    1) [ -n "$BYTE_LM_SHAPE" ] || { echo 'MOJOLEARN_BYTE_LM_SHAPE_ONLY=1 needs MOJOLEARN_BYTE_LM_SHAPE' >&2; exit 2; } ;;
    *) echo "Refusing MOJOLEARN_BYTE_LM_SHAPE_ONLY='$BYTE_LM_SHAPE_ONLY'; use 0 or 1" >&2; exit 2 ;;
esac
PUBLIC_GITHUB_SOURCE=${MOJOLEARN_PUBLIC_GITHUB_SOURCE:-}
case "$PUBLIC_GITHUB_SOURCE" in
    ''|mojolearn/mojolearn) ;;
    *) echo 'Public GitHub source permits only mojolearn/mojolearn' >&2; exit 2 ;;
esac
# DEVIATION 973: which phase-8 lanes the box runs. Empty means all of them.
# Leg 12 proved the need: the lane order puts mamba LAST behind gemm's device
# check, the largest compile in the set, so on a cold box mamba was never
# reached whatever the bound was. Recorded in leg.txt beside e1_phases so a
# narrowed column can never read as a full one.
E1_LANES="${MOJOLEARN_GEMM_LEG_E1_LANES:-}"

# The pinned MAX compiler requires NVIDIA driver >= 580 (CUDA >= 13.0).
# The Mamba certificate failed on driver 570 with the broader allow-list;
# retrying with only 13.0 passed all 54 retained backward tensors against
# Apple. The container's CUDA 12.4 toolkit does not establish compatibility
# with the compiler's host-driver requirement.
#
# RunPod's allowedCudaVersions filters hosts before provisioning. Keep the
# default at the verified compiler floor; override MOJOLEARN_GEMM_LEG_CUDA
# only for a compiler/driver combination that has been validated separately.
CUDA_VERSIONS="${MOJOLEARN_GEMM_LEG_CUDA:-\"13.0\"}"
WORK_RESERVE=600
# phase8 only: where the box's bootstrap directory lands on this Mac.
E1_DEST=""
LANES=""

VENDOR=""
MODE="dry"
MINUTES="${MOJOLEARN_GEMM_LEG_MINUTES:-60}"
MINUTES_CAP=60
# THE SEGMENT LEASE (for GPT-3 Small training segments). A training
# segment is 6 to 40 hours, and the one-hour cap above is right for a
# verification leg and wrong for it. `--segment-lease N --dollar-cap USD`
# names a lease above one hour BY NAME and binds it to a dollar figure:
# after the create, the pod's costPerHr is read from the API and the lease
# is refused (and the pod terminated) if N/60 * costPerHr exceeds the cap.
# Both flags together, never one; --minutes and --segment-lease never
# together; 2880 minutes (48 hours) is the ceiling. Nothing else changes:
# the on-pod watchdog, the local dead-man and the work bound all scale
# with MINUTES already.
SEGMENT_LEASE=""
DOLLAR_CAP=""
SEGMENT_CAP_MINUTES=2880
GPU_ID=""
IMAGE=""
SSH_TARGET=""
LOCAL_CARD="${MOJOLEARN_GEMM_LEG_LOCAL_CARD:-}"
LEG_EXTRA="${MOJOLEARN_GEMM_LEG_EXTRA:-}"
# DEVIATION 2501: parallel extension builds for the release campaign only.
# `auto` (the default since 2026-09-25): the box sizes the build
# (tools/build_sizing.py, run by release061_remote_build.sh on the pod), so
# campaign 7 keeps every permitted core (BUILD_CORES=0) until then.
# MOJOLEARN_BUILD_JOBS=N (1..16) is an explicit override, as before.
BUILD_JOBS="${MOJOLEARN_BUILD_JOBS:-auto}"
BUILD_CORES=2
if [ "$BUILD_JOBS" != auto ]; then
    case "$BUILD_JOBS" in ''|*[!0-9]*) echo "MOJOLEARN_BUILD_JOBS must be auto or 1..16" >&2; exit 2;; esac
    [ "$BUILD_JOBS" -ge 1 ] && [ "$BUILD_JOBS" -le 16 ] || { echo "MOJOLEARN_BUILD_JOBS must be auto or 1..16" >&2; exit 2; }
    if [ "${MOJOLEARN_NVIDIA_CAMPAIGN:-}" = 7 ]; then BUILD_CORES=$((2 * BUILD_JOBS)); fi
elif [ "${MOJOLEARN_NVIDIA_CAMPAIGN:-}" = 7 ]; then
    BUILD_CORES=0
fi
SWEEP=0
READY_TIMEOUT="${MOJOLEARN_GEMM_LEG_READY_TIMEOUT:-600}"
CARD_FULL="${MOJOLEARN_GEMM_CARD_FULL:-}"
# Passed through to the remote card run so a SECOND leg can bring `.bin`
# sidecars home for the cell-level ladder. It is a SUBSTRING match over tags
# (core/identity_trace.mojo), so keep it narrow: this profile's largest input
# stage is 4,000,000 f32 and a loose substring will dump tens of megabytes
# per shape and then fetch all of them over ssh.
LEG_DUMP="${MOJOLEARN_IDENTITY_TRACE_DUMP:-}"

POD_ID=""
POD_NAME=""
POD_TERMINATED=0
DEADMAN_PID=""
DEADMAN_DIR=""
FETCH_RED=0
# DEVIATION 2292: set when neutral hosts stop answering, so the leg record
# says the silence was on THIS side rather than leaving a reader to guess.
UPLINK_FAULT=0
KEY_RED=0
ARMED=0
TMPD=""
CURLRC=""
RP_CODE=""
RP_BODY=""

DIFFER="tools/identity_trace_diff.py"
PY=/usr/bin/python3
[ -x "$PY" ] || PY=python3

leg_usage() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "options: --rent --dry-run --minutes N --gpu ID --image REF"
    echo "         --segment-lease N --dollar-cap USD   (a lease above one hour, priced at the pod's costPerHr)"
    echo "         --ssh TARGET --local-card PATH --column-sweep"
    echo "         --ready-timeout SECONDS"
    echo "         --payload gemm|phase8|speed|mamba"
    echo "         --source-ref REF        mamba: archive this commit (default HEAD)"
    echo "         MOJOLEARN_KNN_LAYOUT_ONLY=1: NVIDIA mamba transport, layout gates/prices only"
    echo "         --apple-dir DIR         phase8: the Apple column to be"
    echo "                                 judged against"
    echo "         --work-timeout SECONDS  phase8/speed/mamba: bound the work"
    echo "         --family NAME           speed: gemmseq | classical |"
    echo "                                 forest. One family per leg."
    echo "         --rounds N              speed: timed rounds per arm"
}

leg_say() { printf '[%s %s] %s\n' "$(date +%T)" "${VENDOR:-leg}" "$*"; }
leg_die() { printf '\n%s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# WHICH SIDE OF THE WIRE DIED (DEVIATION 2292)
# ---------------------------------------------------------------------------
# An unanswered ssh poll and an HTTP 000 say the same small thing: a packet
# did not come back. They do NOT say whether the BOX is gone or whether THIS
# MACHINE has no uplink, and the leg spends the rest of the hour acting on
# that difference. On 2026-09-08 all three 0.7.0 release legs lost the Mac's
# network about one minute after their boxes came up. Each one then polled a
# box it could not reach until its deadline, fetched an empty directory, and
# could not confirm its own terminate -- and NOTHING IN THE ARTIFACTS SAID
# THE FAULT WAS HERE. Three hours of HTTP 000 in a log reads like a vendor
# outage; it was this desk's Wi-Fi.
#
# Three neutral hosts, none of them a vendor API, settle it. If none of them
# answers either, the fault is local, and that is written down as a finding
# in the leg's own output where the next reader will see it.
leg_uplink_down() {
    for _uh in https://pypi.org/ https://github.com/ https://www.google.com/; do
        if curl -s -o /dev/null --max-time 8 "$_uh" 2>/dev/null; then
            return 1
        fi
    done
    return 0
}

# BEFORE THE BILL STARTS, not after. One probe proves nothing about the next
# five minutes, so this is three rounds spaced apart: a link that is flapping
# fails at least one of them, and a leg that never creates a box cannot lose
# one. Twenty seconds against a one-hour rental.
leg_uplink_stable() {
    _ur=1
    while [ "$_ur" -le 3 ]; do
        if leg_uplink_down; then
            echo "    uplink probe $_ur/3: NO neutral host answered."
            return 1
        fi
        [ "$_ur" -lt 3 ] && sleep 7
        _ur=$((_ur + 1))
    done
    return 0
}

# ---------------------------------------------------------------------------
# argument validation -- refuse everything unknown BY NAME
# ---------------------------------------------------------------------------

while [ $# -gt 0 ]; do
    case "$1" in
        nvidia|amd)
            [ -z "$VENDOR" ] || leg_die "gemm_remote_leg: two vendors given ('$VENDOR' then '$1'). One leg is one vendor: run it twice."
            VENDOR="$1" ;;
        reap)
            shift
            # LAYER TWO, on its own. The orphan-recovery entry point, here
            # because the moment you need it is the moment you least want to
            # be remembering another script's flag order.
            MODE="reap"
            POD_ID="${1:-}"
            break ;;
        --rent)          MODE="rent" ;;
        --dry-run)       MODE="dry" ;;
        --minutes)       shift; MINUTES="${1:-}" ;;
        --segment-lease) shift; SEGMENT_LEASE="${1:-}" ;;
        --dollar-cap)    shift; DOLLAR_CAP="${1:-}" ;;
        --gpu)           shift; GPU_ID="${1:-}" ;;
        --image)         shift; IMAGE="${1:-}" ;;
        --ssh)           shift; SSH_TARGET="${1:-}" ;;
        --local-card)    shift; LOCAL_CARD="${1:-}" ;;
        --ready-timeout) shift; READY_TIMEOUT="${1:-}" ;;
        --column-sweep)  SWEEP=1 ;;
        --payload)       shift; PAYLOAD="${1:-}" ;;
        --source-ref)
            if [ $# -lt 2 ] || [ -z "$2" ]; then
                echo "gemm_remote_leg: --source-ref requires a commit ref." >&2
                exit 2
            fi
            shift; SOURCE_REF="$1" ;;
        --phase8)        PAYLOAD="phase8" ;;
        --speed)         PAYLOAD="speed" ;;
        --family)        shift; SPEED_FAMILY="${1:-}" ;;
        --rounds)        shift; SPEED_ROUNDS="${1:-}" ;;
        --dataset)       shift; SPEED_DATASET="${1:-}" ;;
        --rows)          shift; SPEED_ROWS="${1:-}" ;;
        --no-lgbm-cuda)  SPEED_LGBM_CUDA=0 ;;
        --opponents)     SPEED_OPPONENTS=1 ;;
        --allow-pypi-opponents) SPEED_PYPI_OPPONENTS=1 ;;
        --allow-concurrent) LEG_ALLOW_CONCURRENT=1 ;;
        --smoke)         SPEED_SIZE="smoke" ;;
        --large)         SPEED_SIZE="large" ;;
        --apple-dir)     shift; APPLE_DIR="${1:-}" ;;
        --work-timeout)  shift; WORK_TIMEOUT="${1:-}" ;;
        -h|--help|help)  leg_usage; exit 0 ;;
        *)
            echo "gemm_remote_leg: unknown argument '$1'." >&2
            echo "  The target vendor must be exactly 'nvidia' or 'amd'." >&2
            echo "  Not 'nv', not 'NVIDIA', not 'apple' (this Mac is the" >&2
            echo "  reference leg and is never rented), not a GPU model" >&2
            echo "  name -- for that use --gpu, which selects hardware" >&2
            echo "  WITHIN a vendor and does not select the vendor." >&2
            echo >&2
            leg_usage >&2
            exit 2 ;;
    esac
    shift
done

if [ "$MODE" != "reap" ]; then
    [ -n "$VENDOR" ] || { echo "gemm_remote_leg: no vendor given." >&2; leg_usage >&2; exit 2; }
fi

# THE SEGMENT LEASE, resolved before the cap check so that a named long lease
# passes it and an unnamed one does not.
if [ -n "$SEGMENT_LEASE" ] || [ -n "$DOLLAR_CAP" ]; then
    [ -n "$SEGMENT_LEASE" ] && [ -n "$DOLLAR_CAP" ] || \
        leg_die "gemm_remote_leg: --segment-lease and --dollar-cap go together; one without the other is refused."
    [ "$MINUTES" = "${MOJOLEARN_GEMM_LEG_MINUTES:-60}" ] || \
        leg_die "gemm_remote_leg: --minutes and --segment-lease are two ways to say one thing; give one."
    case "$SEGMENT_LEASE" in
        ''|*[!0-9]*) leg_die "gemm_remote_leg: --segment-lease must be whole minutes, got '$SEGMENT_LEASE'." ;;
    esac
    case "$DOLLAR_CAP" in
        ''|*[!0-9.]*|.|*.*.*) leg_die "gemm_remote_leg: --dollar-cap must be a dollar figure like 120 or 47.50, got '$DOLLAR_CAP'." ;;
    esac
    if [ "$SEGMENT_LEASE" -le 60 ] || [ "$SEGMENT_LEASE" -gt "$SEGMENT_CAP_MINUTES" ]; then
        leg_die "gemm_remote_leg: --segment-lease is for leases ABOVE one hour and at most $SEGMENT_CAP_MINUTES minutes (48 h); got $SEGMENT_LEASE. Under an hour, use --minutes."
    fi
    MINUTES="$SEGMENT_LEASE"
    MINUTES_CAP="$SEGMENT_CAP_MINUTES"
fi

# THE HARD CAP IS CHECKED BEFORE ANYTHING ELSE, including before the key, so
# that an over-long lease is refused whether or not renting is even possible.
case "$MINUTES" in
    ''|*[!0-9]*) leg_die "gemm_remote_leg: --minutes must be a whole number of minutes, got '$MINUTES'." ;;
esac
if [ "$MINUTES" -lt 1 ] || [ "$MINUTES" -gt "$MINUTES_CAP" ]; then
    echo "gemm_remote_leg: REFUSING a ${MINUTES}-minute lease." >&2
    echo "  ONE HOUR IS A HARD CAP on this lane (archive/plans/IDENTICAL_GEMM_PLAN.md," >&2
    echo "  RENTING rule 2), not a default to extend past casually. It is" >&2
    echo "  refused here rather than clamped, because a clamp turns a" >&2
    echo "  deliberate over-run into a silent under-run and the operator" >&2
    echo "  never learns which they got." >&2
    echo >&2
    echo "  If the work genuinely needs longer, EXTENDING IS RE-ARMING and" >&2
    echo "  it is a decision a human makes with the box in front of them:" >&2
    echo "    tools/runpod_guard.sh extend <pod-id> '<ssh target>' 60" >&2
    exit 2
fi
case "$READY_TIMEOUT" in
    ''|*[!0-9]*) leg_die "gemm_remote_leg: --ready-timeout must be seconds, got '$READY_TIMEOUT'." ;;
esac

# THE PAYLOAD IS REFUSED BY NAME LIKE THE VENDOR IS, and for the same reason:
# a payload this script does not understand must not fall through to the
# default one and rent a box to run the wrong program.
case "$PAYLOAD" in
    gemm|phase8|speed|mamba) : ;;
    *)
        echo "gemm_remote_leg: unknown payload '$PAYLOAD'." >&2
        echo "  gemm   (default) gemm_device_check.mojo + gemm_card.sh" >&2
        echo "                   device, diffed HERE against this Mac's" >&2
        echo "                   Apple card." >&2
        echo "  phase8           tools/e1_bootstrap.sh, whose phase 8 writes" >&2
        echo "                   the seven lanes' cards; judged by" >&2
        echo "                   tools/e3_round_judge.sh section 7, not by" >&2
        echo "                   this leg." >&2
        echo "  speed            THE FAST PATH AGAINST THE VENDOR. Builds" >&2
        echo "                   and runs the bench/speed/ drivers with NO" >&2
        echo "                   -D MOJOLEARN_NUMERIC_IDENTICAL, beside the" >&2
        echo "                   vendor's own library on the same box, and" >&2
        echo "                   brings the FSPEED lines home for" >&2
        echo "                   tools/fast_speed_table.py. One --family" >&2
        echo "                   per leg; it does not fit in one lease." >&2
        echo "  mamba            NVIDIA/AMD strict Mamba 1/2/3 backward" >&2
        echo "                   public-prefill certificate; no training." >&2
        exit 2 ;;
esac

# Resolve once before any rental or rehearsal can run. Quoting and
# --end-of-options keep refs as data, including refs beginning with '-'.
if [ -n "$SOURCE_REF" ] && [ "$PAYLOAD" != "mamba" ]; then
    echo "gemm_remote_leg: --source-ref is supported only with --payload mamba." >&2
    exit 2
fi
if ! COMMIT=$(git rev-parse --verify --end-of-options "${SOURCE_REF:-HEAD}^{commit}" 2>/dev/null); then
    echo "gemm_remote_leg: invalid source ref '${SOURCE_REF:-HEAD}'; expected a commit." >&2
    exit 2
fi

if [ "$PAYLOAD" = "speed" ]; then
    # THE ALIAS IS RESOLVED HERE, after the argument loop, so that BOTH the
    # `--family trees` flag and the MOJOLEARN_SPEED_FAMILY environment form
    # reach it. It used to sit up with the defaults, which the flag overwrites
    # afterwards, so the flag form was refused by a message that named `trees`
    # as accepted in the same breath. Nothing was rented; the refusal is the
    # first thing this payload validates.
    if [ "$SPEED_FAMILY" = "trees" ]; then SPEED_FAMILY="forest"; fi

    # THE SPEED PAYLOAD HAS NO APPLE REFERENCE AND NO CARD DIFF, so the two
    # gemm-payload flags that name one are refused rather than ignored. An
    # ignored flag is an operator who believes something ran.
    if [ "$SWEEP" = "1" ]; then
        echo "gemm_remote_leg: --column-sweep belongs to the gemm payload." >&2
        echo "  The speed payload measures WALL CLOCK on one box; a column" >&2
        echo "  sweep is a bit-identity gate and has no timing to give." >&2
        exit 2
    fi
    if [ -n "$LOCAL_CARD" ]; then
        echo "gemm_remote_leg: --local-card belongs to the gemm payload." >&2
        echo "  The speed payload has no Apple reference at all. It is a" >&2
        echo "  measurement of ONE box against the libraries on THAT box," >&2
        echo "  and a card from a different machine cannot enter it." >&2
        exit 2
    fi
    # THE LANE LIST PER FAMILY, COMPOSED HERE AND NOT ON THE BOX, so that
    # what ran is recorded in this leg's own artifacts rather than being
    # whatever the box happened to find. A lane named here whose driver does
    # not know it fails ONE lane and is a line in the log; a family whose
    # DRIVER is missing at this commit is refused earlier, by the archive
    # check, for nothing.
    case "$SPEED_FAMILY" in
        gemmseq)   SPEED_LANES="${MOJOLEARN_SPEED_LANES:-gemm transformer attention mlp rmsnorm mamba selective_scan}" ;;
        classical) SPEED_LANES="${MOJOLEARN_SPEED_LANES:-kmeans dbscan pca ols knn cd kde linkage svm metrics ivf hdbscan cholesky gmm gp krr nystroem rbfsampler resample spectral holtwinters kpss}" ;;
        forest)    SPEED_LANES="${MOJOLEARN_SPEED_LANES:-gbdt-symmetric gbdt-depthwise gbdt-lossguide rf et iforest}" ;;
        # DEVIATION 2266: named conformance checks on the box. Each lane is a
        # .mojo check file (run in FAST and IDENTICAL), a pixi task, or
        # `bench:<task>` for the bench environment (the CatBoost oracles).
        checks)    SPEED_LANES="${MOJOLEARN_SPEED_LANES:-}" ;;
    esac
    case "$SPEED_FAMILY" in
        gemmseq|classical|forest|checks) : ;;
        *)
            echo "gemm_remote_leg: --family must be one of gemmseq, classical," >&2
            echo "  trees (alias: forest). Got '$SPEED_FAMILY'." >&2
            echo "  trees covers EVERY decision-tree learner, boosting" >&2
            echo "  included: gbdt-symmetric, gbdt-depthwise, gbdt-lossguide," >&2
            echo "  rf, et, iforest." >&2
            echo "  ONE FAMILY PER LEASE, and that is arithmetic rather than" >&2
            echo "  taste: a cold box has to pixi-install, compile drivers" >&2
            echo "  for CUDA for the first time, and pip-install the vendor" >&2
            echo "  libraries. Measured elsewhere in this file: a full" >&2
            echo "  bootstrap took fifty minutes on a 4090 and died on its" >&2
            echo "  work bound, and --minutes is capped at $MINUTES_CAP BY NAME." >&2
            exit 2 ;;
    esac
    case "$SPEED_ROUNDS" in
        ''|*[!0-9]*) leg_die "gemm_remote_leg: --rounds must be a count, got '$SPEED_ROUNDS'." ;;
    esac
fi

if [ "$PAYLOAD" = "phase8" ]; then
    # A phase8 payload must actually select phase 8. An empty bootstrap phase
    # selector means "all phases", which turns this bounded comparison into a
    # full bootstrap and can consume the lease before the requested cards run.
    if [ -z "$E1_PHASES" ]; then E1_PHASES=8; fi

    # Two gemm-payload options that phase8 cannot honor. Refused by name
    # rather than ignored: an ignored flag is an operator who believes
    # something ran.
    if [ "$SWEEP" = "1" ]; then
        echo "gemm_remote_leg: --column-sweep belongs to the gemm payload." >&2
        echo "  It runs tools/gemm_column_invariance.sh on the remote" >&2
        echo "  backend; phase 8 does not run it and this leg will not" >&2
        echo "  pretend it did. Drop the flag or drop --payload phase8." >&2
        exit 2
    fi
    if [ -n "$LOCAL_CARD" ]; then
        echo "gemm_remote_leg: --local-card belongs to the gemm payload." >&2
        echo "  Under phase8 the reference is a whole Apple BOOTSTRAP" >&2
        echo "  DIRECTORY rather than one card, because the judge diffs" >&2
        echo "  seven lanes out of it. Name it with --apple-dir <dir>." >&2
        exit 2
    fi
fi

# The historical variable name is retained for compatibility. Profiles 4/5/6
# are vendor-generic training (profiles 1..3 remain NVIDIA-only):
#   MOJOLEARN_NVIDIA_CAMPAIGN=4 tools/gemm_remote_leg.sh amd --payload mamba ...
#   MOJOLEARN_NVIDIA_CAMPAIGN=4 tools/gemm_remote_leg.sh nvidia --payload mamba ...
#   MOJOLEARN_GPU_ARCHS=gfx942 MOJOLEARN_NVIDIA_CAMPAIGN=5 tools/gemm_remote_leg.sh amd --payload mamba ...
# Replace gfx942 with the actual rented GPU target; it is not autodetected.
# Root runs either command through the existing leased transport/guards.
NVIDIA_CAMPAIGN=${MOJOLEARN_NVIDIA_CAMPAIGN:-0}
LEG_QUALIFY=0
QUAL_BASE=
QUAL_SHA=
MAMBA_CERT_ONLY=${MOJOLEARN_MAMBA_CERT_ONLY:-0}
case "$MAMBA_CERT_ONLY" in 0|1) ;; *) echo 'MOJOLEARN_MAMBA_CERT_ONLY must be 0 or 1' >&2; exit 2 ;; esac
CONTINUED_CERT_CHECKS=${MOJOLEARN_CONTINUED_CERT_CHECKS:-0}
case "$CONTINUED_CERT_CHECKS" in 0|1) ;; *) echo 'MOJOLEARN_CONTINUED_CERT_CHECKS must be 0 or 1' >&2; exit 2 ;; esac
case "$NVIDIA_CAMPAIGN" in 0|1|2|3|4|5|6|7) ;; *) leg_die "MOJOLEARN_NVIDIA_CAMPAIGN must be 0..7 (7 is one-architecture release build)" ;; esac
if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
    [ "$VENDOR" = nvidia ] && [ "$PAYLOAD" = mamba ] || leg_die 'Release profile 7 requires nvidia --payload mamba'
    # DEVIATION 2293: sm_90a is the Hopper slot's other legal spelling, and on
    # an H100 it is the ONLY one the compiler will produce. Asking for sm_90
    # there yields 46 binaries all carrying sm_90a and build_sets.sh refuses
    # the set, correctly, for being named something it was not verified to
    # carry. The packer's Hopper slot accepts either; so does this gate. What
    # is still refused is any architecture that is not one of the three the
    # release profile ships.
    case "$GPU_ARCHS" in sm_89|sm_90|sm_90a) ;; *) leg_die 'Release profile 7 requires explicit actual sm_89, sm_90 or sm_90a' ;; esac
    # A route overlay (tools/route_overlay_lib.sh) is refused here, before any rental.
    if [ -n "${MOJOLEARN_ROUTE_OVERLAY:-}" ]; then
        . "$(dirname "$0")/route_overlay_lib.sh"
        _ro_tmp=$(mktemp -d "${TMPDIR:-/tmp}/route-overlay.XXXXXX")
        ro_prepare "$MOJOLEARN_ROUTE_OVERLAY" "${MOJOLEARN_ROUTE_OVERLAY_SHA256:-}" "$_ro_tmp" \
            || { rm -rf "$_ro_tmp"; leg_die "route overlay refused"; }
        rm -rf "$_ro_tmp"
    fi
    # DEVIATION 2298: the same profile-7 rental, doing the OTHER half. Ada
    # (sm_89) is the one architecture DigitalOcean cannot supply -- its L40S
    # and Ada cards report no available regions -- so the installed
    # qualification for that column has to come from here. Same knobs as
    # tools/do_release061_leg.sh's qualify mode, same meaning.
    if [ -n "${MOJOLEARN_QUALIFY_WHEEL:-}" ]; then
        QUAL_WHEEL="$MOJOLEARN_QUALIFY_WHEEL"
        QUAL_PROOFS="${MOJOLEARN_QUALIFY_PROOFS:?qualify mode needs the proof directory}"
        [ -f "$QUAL_WHEEL" ] || leg_die "no wheel at $QUAL_WHEEL"
        [ -d "$QUAL_PROOFS" ] || leg_die "no proof directory at $QUAL_PROOFS"
        case "$QUAL_WHEEL" in *manylinux*) ;; *) leg_die "REFUSING: qualify the REPAIRED wheel; $QUAL_WHEEL is not manylinux-tagged" ;; esac
        LEG_QUALIFY=1
        QUAL_BASE=$(basename "$QUAL_WHEEL")
        QUAL_SHA=$(shasum -a 256 "$QUAL_WHEEL" | cut -d' ' -f1)
    fi
fi
if [ "$NVIDIA_CAMPAIGN" != 0 ]; then
    if [ "$NVIDIA_CAMPAIGN" = 4 ] || [ "$NVIDIA_CAMPAIGN" = 5 ] || [ "$NVIDIA_CAMPAIGN" = 6 ]; then
        # Historical variable name: profiles 4/5/6 are generic remote training.
        [ "$PAYLOAD" = mamba ] || leg_die "Training profiles 4/5/6 require --payload mamba"
        case "$VENDOR" in nvidia|amd) ;; *) leg_die "Training profiles 4/5/6 require nvidia or amd" ;; esac
    else
        [ "$PAYLOAD" = mamba ] && [ "$VENDOR" = nvidia ] || leg_die "NVIDIA campaigns 1..3/7 require nvidia --payload mamba"
    fi
fi
if [ "$NVIDIA_CAMPAIGN" = 5 ] || [ "$NVIDIA_CAMPAIGN" = 6 ]; then
    # Validate before any rental; never infer an AMD accelerator target.
    case "$GPU_ARCHS" in ''|*[!A-Za-z0-9_]*) leg_die "Byte LM profiles 5/6 require one explicit MOJOLEARN_GPU_ARCHS target" ;; esac
    case "$VENDOR:$GPU_ARCHS" in
        nvidia:sm_[0-9]*|amd:gfx[0-9]*) ;;
        *) leg_die "Byte LM profiles 5/6 require vendor-compatible sm_NN or gfxNNN architecture" ;;
    esac
    printf '%s\n' "$GPU_ARCHS" | grep -Eq '^(sm_[0-9]{2,3}[a-z]?|gfx[0-9][0-9a-f]{2,3})$' \
        || leg_die "Byte LM profiles 5/6 require a single accelerator architecture name"
fi
BYTE_RESUME_ACTION=${MOJOLEARN_BYTE_LM_RESUME_ACTION:-head64}
BYTE_BASE_DIR=${MOJOLEARN_BYTE_LM_BASELINE_HANDOFF_DIR:-}
BYTE_BASE_SHA=${MOJOLEARN_BYTE_LM_BASELINE_HANDOFF_SHA256:-}
BYTE_FOREIGN_DIR=${MOJOLEARN_BYTE_LM_FOREIGN_HANDOFF_DIR:-}
BYTE_FOREIGN_SHA=${MOJOLEARN_BYTE_LM_FOREIGN_HANDOFF_SHA256:-}
BYTE_CHECKPOINT_SHA=${MOJOLEARN_BYTE_LM_FOREIGN_SHA256:-}
if [ "$NVIDIA_CAMPAIGN" = 6 ]; then
    case "$BYTE_RESUME_ACTION" in head64|resume128) ;; *) leg_die "Invalid compact resume action" ;; esac
    printf '%s\n' "$BYTE_BASE_SHA" | grep -Eq '^[0-9a-f]{64}$' || leg_die "Root-pinned baseline handoff SHA required"
    case "$VENDOR" in nvidia) _byte_vendor=cuda; _foreign_vendor=hip ;; amd) _byte_vendor=hip; _foreign_vendor=cuda ;; esac
    python3 -B tools/byte_lm_handoff_transport.py check "$BYTE_BASE_DIR" --sha256 "$BYTE_BASE_SHA" --vendor "$_byte_vendor" --kind baseline128 || leg_die "Baseline handoff refused before rental"
    if [ "$BYTE_RESUME_ACTION" = resume128 ]; then
        printf '%s\n' "$BYTE_FOREIGN_SHA" | grep -Eq '^[0-9a-f]{64}$' || leg_die "Root-pinned foreign handoff SHA required"
        printf '%s\n' "$BYTE_CHECKPOINT_SHA" | grep -Eq '^[0-9a-f]{64}$' || leg_die "Root-pinned foreign checkpoint SHA required"
        python3 -B tools/byte_lm_handoff_transport.py check "$BYTE_FOREIGN_DIR" --sha256 "$BYTE_FOREIGN_SHA" --vendor "$_foreign_vendor" --kind head64 || leg_die "Foreign handoff refused before rental"
    else
        [ -z "$BYTE_FOREIGN_DIR$BYTE_FOREIGN_SHA$BYTE_CHECKPOINT_SHA" ] || leg_die "head64 refuses foreign inputs"
    fi
fi
KNN_LAYOUT_ONLY=${MOJOLEARN_KNN_LAYOUT_ONLY:-0}
case "$KNN_LAYOUT_ONLY" in 0|1) ;; *) leg_die "MOJOLEARN_KNN_LAYOUT_ONLY must be 0 or 1" ;; esac
if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
    [ "$PAYLOAD" = mamba ] && [ "$VENDOR" = nvidia ] || leg_die "KNN layout-only requires nvidia --payload mamba"
    [ "$NVIDIA_CAMPAIGN" = 0 ] || leg_die "KNN layout-only cannot run alongside NVIDIA campaign"
fi

case "$WORK_TIMEOUT" in
    ''|*[!0-9]*) leg_die "gemm_remote_leg: --work-timeout must be seconds, got '$WORK_TIMEOUT'." ;;
esac
if [ "$WORK_TIMEOUT" -eq 0 ]; then
    WORK_TIMEOUT=$(( MINUTES * 60 - WORK_RESERVE ))
    if [ "$WORK_TIMEOUT" -lt 300 ]; then WORK_TIMEOUT=300; fi
fi

if [ "$MODE" != "reap" ]; then
    case "$VENDOR" in
        nvidia) : "${GPU_ID:=$LEG_GPU_NVIDIA}"; : "${IMAGE:=$LEG_IMAGE_NVIDIA}"; SMI_CMD='nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv,noheader' ;;
        amd)    : "${GPU_ID:=$LEG_GPU_AMD}";    : "${IMAGE:=$LEG_IMAGE_AMD}";    SMI_CMD='rocm-smi --showproductname; echo "-- free VRAM at acceptance --"; rocm-smi --showmeminfo vram'
                # AMD hosts advertise no CUDA version, so the CUDA allow-list
                # filters out EVERY host that could hold this pod: the
                # 2026-08-26_162559 create died "no instances currently
                # available" with the list attached. Send it only when the
                # operator asked for one by name.
                CUDA_VERSIONS="${MOJOLEARN_GEMM_LEG_CUDA:-}" ;;
    esac
    VLABEL=$(echo "$VENDOR" | tr '[:lower:]' '[:upper:]')
    if [ "$VENDOR" = amd ] && [ "$NVIDIA_CAMPAIGN" = 5 ]; then
        # This campaign creates a venv with system-site-packages and inherits
        # Torch from its interpreter. A plain ROCm SDK image is insufficient.
        case "$IMAGE" in
            rocm/pytorch:latest|rocm/pytorch:|rocm/pytorch) leg_die 'AMD byte LM requires an explicit pinned ROCm PyTorch image tag/digest, not latest' ;;
            rocm/pytorch:*|rocm/pytorch@sha256:*) ;;
            *) leg_die 'AMD byte LM profile 5 requires --image rocm/pytorch:<pinned-tag> (or digest) with HIP Torch; the plain ROCm development image is not sufficient' ;;
        esac
    fi
fi

STAMP=$(date +%Y-%m-%d_%H%M%S)
LEG_EVIDENCE_ROOT="${MOJOLEARN_EVIDENCE_ROOT:-$HOME/mojolearn-evidence}"
PSUF=""
if [ "$PAYLOAD" = "phase8" ]; then PSUF="-phase8"; fi
if [ "$PAYLOAD" = "speed" ]; then PSUF="-speed-$SPEED_FAMILY"; fi
if [ "$PAYLOAD" = "mamba" ]; then PSUF="-mamba"; fi
if [ "$MODE" = "dry" ]; then
    OUT="${MOJOLEARN_GEMM_LEG_OUT:-$LEG_EVIDENCE_ROOT/e1g/${STAMP}-${VENDOR}${PSUF}-dryrun}"
else
    OUT="${MOJOLEARN_GEMM_LEG_OUT:-$LEG_EVIDENCE_ROOT/e1g/${STAMP}-${VENDOR}${PSUF}}"
fi
if [ "$NVIDIA_CAMPAIGN" = 6 ] && [ "$MODE" != reap ]; then
    [ ! -e "$OUT" ] && [ ! -L "$OUT" ] || leg_die "Compact resume requires a new local output directory"
fi
if [ "$MODE" != "reap" ] && [ "$PAYLOAD" = "phase8" ]; then
    # WHERE THE JUDGE WILL LOOK. tools/e3_round_judge.sh takes one bootstrap
    # directory per machine (passed explicitly) and labels each column
    # from the BASENAME (its label_of: *-nv* -> NVIDIA, *-amd* -> AMD). The
    # name is composed HERE rather than taken from the pod, because a RunPod
    # container's hostname is a hex id and `<stamp>-<hex>` would land this
    # column in the judge's default branch under a name nobody can read.
    # tools/e2_remote_leg.sh gets the same effect for free: its droplets are
    # NAMED mojolearn-e2-nv / -amd, so `hostname -s` already carries it.
    E1_DEST="$OUT/e1/${STAMP}-runpod-${VENDOR}"
fi

# ---------------------------------------------------------------------------
# teardown -- an EXIT trap, so every failure path above it lands here
# ---------------------------------------------------------------------------

leg_lease_report() {
    [ -n "$POD_ID" ] || return 0
    echo "  lease at exit:"
    if tools/runpod_guard.sh check "$POD_ID" 2>&1 | sed 's/^/    /'; then :; else
        echo "    (no lease recorded -- the box was never armed)"
    fi
}

leg_verify_terminated() {
    # ASK, DO NOT ASSUME. A DELETE that returned 200 and a pod that is gone
    # are different claims, and only the second one stops the bill.
    [ -n "$POD_ID" ] || return 0
    [ -n "$CURLRC" ] || return 0
    _i=1
    while [ "$_i" -le 6 ]; do
        rp_call GET "$RP_PODS_PATH/$POD_ID" || true
        case "$RP_CODE" in
            404) echo "  VERIFIED: $POD_ID is gone (HTTP 404)."; POD_TERMINATED=1; return 0 ;;
            2*)
                _st=$(rp_json "d.get('desiredStatus') or d.get('status') or (d.get('pod') or {}).get('desiredStatus') or ''")
                case "$_st" in
                    TERMINATED|EXITED|terminated|exited)
                        echo "  VERIFIED: $POD_ID reports status $_st."
                        POD_TERMINATED=1; return 0 ;;
                    *) echo "  $POD_ID still reports status '${_st:-?}' (attempt $_i/6)" ;;
                esac ;;
            *) echo "  status query returned HTTP $RP_CODE (attempt $_i/6)" ;;
        esac
        sleep 10
        _i=$((_i + 1))
    done
    echo
    echo "  ############################################################"
    echo "  # THIS POD MAY STILL BE BILLING: $POD_ID"
    echo "  # The API did not confirm it is gone. The on-pod watchdog is"
    echo "  # the remaining layer and it fires at the lease deadline, but"
    echo "  # DO NOT LEAVE THIS TO IT. Terminate by hand now:"
    echo "  #   tools/runpod_guard.sh reap --force $POD_ID"
    echo "  #   https://console.runpod.io/pods"
    echo "  ############################################################"
    return 1
}

# TARGETED, AND STILL NOT `runpod_guard.sh reap --force <pod>` -- but for a
# different reason than when this was written.
#
# It used to be a workaround: that helper shifted `--force` off and shifted
# the pod id off WITH it, so `reap --force <pod-id>` read like a targeted
# terminate and was a reap-everything. CLOSED 2026-08-24 -- the pod id scopes
# it now, `--force` with no id is refused, and the reap-everything form is
# `--force --all`. What is left is a real difference: this leg DELETEs the pod
# it created, by id, then removes that pod's lease file so `check` and `list`
# stay honest, and then ASKS THE API whether the pod is actually gone. The
# guard does not verify, and "the DELETE returned 200" and "the pod is gone"
# are different claims.
leg_terminate() {
    [ -n "$POD_ID" ] || return 0
    [ "$POD_TERMINATED" = "1" ] && return 0
    echo "  terminating $POD_ID (layer two, from this machine)"
    if [ -z "${RUNPOD_API_KEY:-}" ]; then
        echo "    NO KEY IN THIS ENVIRONMENT -- this machine cannot terminate"
        echo "    anything. The on-pod watchdog is the only layer left."
        return 0
    fi
    for _u in "$RP_PODS_PATH/$POD_ID" "$RP_HOST_V1/v1/pods/$POD_ID"; do
        rp_call DELETE "$_u"
        echo "    DELETE $_u -> HTTP $RP_CODE"
        case "$RP_CODE" in 2*|404) break ;; esac
    done
    rm -f "$LEASE_DIR/$POD_ID.lease"
    leg_verify_terminated || true
}

# Every line below runs from the EXIT trap, so shellcheck calls it dead.
# shellcheck disable=SC2317
leg_teardown() {
    _rc=$?
    trap - EXIT INT TERM
    if [ -n "$POD_ID" ] && [ "$MODE" = "rent" ]; then
        echo
        echo "== teardown (exit $_rc) =="
        leg_lease_report
        leg_terminate
        {
            echo "pod=$POD_ID"
            echo "armed=$ARMED"
            echo "terminated=$POD_TERMINATED"
            echo "deadman_pid=$DEADMAN_PID"
            echo "exit=$_rc"
            echo "at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        } >> "$OUT/teardown.txt" 2>/dev/null || true
    fi
    # THE DEAD-MAN IS CANCELLED ONLY BY A CONFIRMED TERMINATE (DEVIATION 862).
    # Cancelling it after a DELETE that could not be verified would remove the
    # one layer still able to end that pod from this machine, at exactly the
    # moment it is needed. A leg that never created a pod cancels it too --
    # there is nothing for it to guard and it holds a credential on disk.
    if [ -n "$POD_ID" ] && [ "$POD_TERMINATED" != "1" ]; then
        echo "  THE DEAD-MAN IS LEFT ARMED ON PURPOSE: $POD_ID was not"
        echo "  confirmed gone, so the layer that can still end it from here"
        echo "  keeps running (pid $DEADMAN_PID, $DEADMAN_DIR)."
        echo "  Terminate by hand, and only then cancel it:"
        echo "    tools/gemm_remote_leg.sh reap $POD_ID"
        echo "    kill $DEADMAN_PID; rm -rf $DEADMAN_DIR"
    else
        leg_cancel_deadman
    fi
    [ -n "$TMPD" ] && rm -rf "$TMPD"
    exit "$_rc"
}
trap leg_teardown EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------------------------------------------
# the API, with the key kept out of every argv
# ---------------------------------------------------------------------------

leg_load_key() {
    if [ -n "${MOJOLEARN_RUNPOD_KEY_FILE:-}" ]; then
        _kf="$MOJOLEARN_RUNPOD_KEY_FILE"
        [ -f "$_kf" ] || leg_die "MOJOLEARN_RUNPOD_KEY_FILE=$_kf does not exist."
        leg_assert_keyfile_hygiene "$_kf"
        RUNPOD_API_KEY=$(cat "$_kf")
        export RUNPOD_API_KEY
    fi
    [ -n "${RUNPOD_API_KEY:-}" ] || return 1
    return 0
}

leg_assert_keyfile_hygiene() {
    _f="$1"
    _perm=$(stat -c '%a' "$_f" 2>/dev/null || stat -f '%OLp' "$_f" 2>/dev/null || echo "?")
    [ "$_perm" = "600" ] || leg_die "key file $_f is mode $_perm, must be 600.  chmod 600 '$_f'"
    case "$_f" in
        "$REPO"/*)
            leg_die "key file $_f is INSIDE this repository. A key in the checkout is a key one 'git add' away from a public commit. Move it out." ;;
    esac
    if git ls-files --error-unmatch "$_f" >/dev/null 2>&1; then
        leg_die "key file $_f is TRACKED BY GIT. Remove it from the index before using it."
    fi
    return 0
}

leg_curlrc() {
    # `printf` is a SHELL BUILTIN here, so no process is spawned and the key
    # never becomes an argv anywhere on this machine. `curl -K` then reads
    # the Authorization header out of the 0600 file. Checks K1-K5 in the dry
    # run verify this rather than trusting it.
    ( umask 077
      printf 'header = "Authorization: Bearer %s"\nsilent\nshow-error\n' \
          "$RUNPOD_API_KEY" > "$CURLRC" )
    leg_assert_keyfile_hygiene "$CURLRC"
}

rp_call() {
    _m="$1"; _p="$2"; _d="${3:-}"
    case "$_p" in
        http://*|https://*) _url="$_p" ;;
        *)                  _url="$RP_HOST$_p" ;;
    esac
    RP_BODY="$TMPD/rp.body"
    : > "$RP_BODY"
    if [ -n "$_d" ]; then
        RP_CODE=$(curl -K "$CURLRC" -o "$RP_BODY" -w '%{http_code}' \
            -X "$_m" -H 'Content-Type: application/json' \
            --data-binary "@$_d" "$_url" 2>>"$TMPD/curl.err") || _rpx=$?
    else
        RP_CODE=$(curl -K "$CURLRC" -o "$RP_BODY" -w '%{http_code}' \
            -X "$_m" "$_url" 2>>"$TMPD/curl.err") || _rpx=$?
    fi
    [ "${_rpx:-0}" = 0 ] || RP_CODE=000
    case "$RP_CODE" in 2*|3*|4*) [ "${MOJOLEARN_RUNPOD_VIA:-auto}" = graphql ] || { _rpx=0; return 0; } ;; esac
    if python3 "$LEG_GQL" decide "$_m" "$RP_CODE" "${_rpx:-0}" "$_url" 2>>"$TMPD/curl.err"; then
        echo "rp_call: REST $_m $_url -> HTTP $RP_CODE; answered through GraphQL" >> "$TMPD/curl.err"
        RP_CODE=$(python3 "$LEG_GQL" --curlrc "$CURLRC" rest "$_m" "$_url" "$RP_BODY" ${_d:+"$_d"} 2>>"$TMPD/curl.err") || RP_CODE=000
    fi
    _rpx=0
    return 0
}

rp_json() {
    # $1 is a python expression over `d`, the parsed body. Prints "" on any
    # failure rather than raising, because every caller is already checking
    # for empty and a traceback here would bury the HTTP code that matters.
    "$PY" - "$RP_BODY" "$1" <<'PYEOF' 2>/dev/null || true
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
if isinstance(d, list):
    d = {"items": d}
try:
    v = eval(sys.argv[2], {"__builtins__": {"str": str}}, {"d": d})
except Exception:
    sys.exit(0)
if v is None:
    v = ""
sys.stdout.write(str(v))
PYEOF
}

# ---------------------------------------------------------------------------
# the local (Apple) reference leg
# ---------------------------------------------------------------------------

LEG_SOURCE_PATHS="gemm/original bench/gemm_card_main.mojo bench/gemm_shapes.mojo tools/gemm_card.sh tools/with_identical_mode.sh tools/with_build_lock.sh original pixi.toml pixi.lock"

# DEVIATION 865 -- THE DIRTY-TREE RULE APPLIES TO phase8 TOO, ONE STEP
# REMOVED, AND THE gemm LIST IS THE WRONG LIST FOR IT.
#
# The phase8 payload builds nothing on this Mac, so at first reading the
# rule looks like it does not apply. It does. That payload's reference is an
# APPLE BOOTSTRAP DIRECTORY, and that directory was produced by running
# `bash tools/e1_bootstrap.sh` FROM THIS WORKING TREE and filed under
# whatever `git rev-parse HEAD` said at the time. The box runs `git archive`
# of that same sha. So an uncommitted edit under any lane phase 8 compiles
# makes the two columns two different programs wearing one commit -- and
# leg_apple_column cannot see it, because all it can compare is the sha, and
# the sha is exactly what the dirt is hiding behind. One variable is the
# device; an uncommitted local edit is a second one and it is invisible in
# every card.
#
# This is the list of what phase 8 actually compiles: the bootstrap itself,
# the injector and the build lock, and each lane's source. Four sessions
# share this checkout, so it WILL block sometimes. That is the check working:
# commit or stash, then rent.
LEG_SOURCE_PATHS_PHASE8="tools/e1_bootstrap.sh tools/repeat_run_stability.py tools/with_identical_mode.sh tools/with_build_lock.sh tools/gemm_card.sh bench/gemm_card_main.mojo bench/gemm_shapes.mojo gemm/original solver kde hierarchy svm metrics mamba original bindings bindings/mojolearn pixi.toml pixi.lock"

# THE SPEED PAYLOAD'S SOURCE FOOTPRINT. Wider than either of the others,
# because it compiles a driver per family and every lane those drivers call.
# It is deliberately NOT the whole tree: the tree-clean gate exists so the
# thing being measured is the device, and documentation cannot reach a
# millisecond. But a benchmark driver, a lane it imports, or a vendor arm
# script CAN, so all three are in here.
LEG_SOURCE_PATHS_SPEED="bench/speed tools/speed_gemm_arm.py tools/speed_cuml_arm.py tools/speed_torch_seq.py tools/speed_gbdt_arm.py tools/vendor_gemm_price.py tools/fast_speed_table.py tools/leg_status.py bench/gemm_shapes.mojo core gemm original bindings bindings/mojolearn pixi.toml pixi.lock"
LEG_SOURCE_PATHS_MAMBA=".gitattributes tools/mamba_backward_certify.sh tools/mamba_backward_identity.py tools/mamba_gradient_oracle.py tools/with_identical_mode.sh tools/with_build_lock.sh mamba/__init__.mojo mamba/checks mamba/impl checks/native_tests/fixtures/mamba/gen_corpus.py checks/__init__.mojo checks/numerics.mojo checks/kernel_matrix.mojo checks/kernel_matrix_gemm.mojo core/__init__.mojo core/identity_trace.mojo gemm/__init__.mojo gemm/checks pixi.toml pixi.lock umap neighbors spectral core checks/hardware_matrix.mojo tools/umap_identity_compare.py tools/umap_mamba_followup.sh tools/umap_quality_check.py tools/umap_transform_quality_check.py bench/__init__.mojo bench/knn_smallk_dispatch_check.mojo bench/knn_smallk_dispatch_price.mojo bench/knn_smallk_dispatch_fixture.mojo bench/knn_smallk_price_fixture.mojo tools/knn_smallk_dispatch_price.sh bindings python metrics checks/vendor.mojo cluster checks gbdt tools/continued_cert_checks.sh bench/knn_layout_adversarial_check.mojo tools/mamba3_backward_arithmetic.py tools/mamba3_join_diagnostics.py"
# The certificate needs the Mamba implementation plus three small shared
# numerical modules. The Python oracle imports the forward definitions from
# checks/native_tests/fixtures/mamba/gen_corpus.py, but it constructs fixtures directly and reads
# none of the tracked corpus data. That data made the first paid source upload
# larger than the work payload itself.
# Keep this a git-archive pathspec so every shipped byte still comes from the
# pinned commit; do not replace it with a working-tree tar.
LEG_ARCHIVE_PATHS_MAMBA=".gitattributes mamba/__init__.mojo mamba/checks mamba/impl checks/native_tests/fixtures/mamba/gen_corpus.py tools/mamba_backward_certify.sh tools/mamba_backward_identity.py tools/mamba_gradient_oracle.py tools/with_identical_mode.sh tools/with_build_lock.sh checks/__init__.mojo checks/numerics.mojo checks/kernel_matrix.mojo checks/kernel_matrix_gemm.mojo core/__init__.mojo core/identity_trace.mojo gemm/__init__.mojo gemm/checks pixi.toml pixi.lock umap neighbors spectral core checks/hardware_matrix.mojo tools/umap_identity_compare.py tools/umap_mamba_followup.sh tools/umap_quality_check.py tools/umap_transform_quality_check.py bench/__init__.mojo bench/knn_smallk_dispatch_check.mojo bench/knn_smallk_dispatch_price.mojo bench/knn_smallk_dispatch_fixture.mojo bench/knn_smallk_price_fixture.mojo tools/knn_smallk_dispatch_price.sh bindings python metrics checks/vendor.mojo cluster checks gbdt tools/continued_cert_checks.sh bench/knn_layout_adversarial_check.mojo tools/mamba3_backward_arithmetic.py tools/mamba3_join_diagnostics.py"
LEG_MAMBA_ARCHIVE_MAX_BYTES=10485760
# Campaign 7 carries the complete release sources and verifier assets, not
# only a Mamba certificate. Keep that payload bounded separately.
# 2026-10-08 (0.8.37 rehearsal): the campaign-7 archive measured 19.1 MB compressed against the 16 MB cap. No broad path was
# added: the growth since 0.8.36 is spread over tools (+0.8 MB), gbdt, python, bindings and core (+0.1 to +0.2 MB each). The cap
# exists to catch an accidental broad path (a jump of several MB at once), so it moves to 24 MB with ~5 MB of headroom.
if [ "${MOJOLEARN_NVIDIA_CAMPAIGN:-}" = 7 ]; then
    LEG_MAMBA_ARCHIVE_MAX_BYTES=25165824
fi
if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
    _layout_paths="bench/knn_layout_dispatch_check.mojo bench/knn_layout_dispatch_price.mojo tools/knn_layout_dispatch_price.sh"
    LEG_SOURCE_PATHS_MAMBA="$LEG_SOURCE_PATHS_MAMBA $_layout_paths"
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA $_layout_paths"
fi
if [ "$NVIDIA_CAMPAIGN" != 0 ]; then
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA gemm transformer/__init__.mojo transformer/checks transformer/impl transformer/corpus/gen_corpus.py bench/__init__.mojo bench/gemv_serial_layout_main.mojo bench/knn_index_layout_main.mojo bench/speed bench/gemm_shapes.mojo tools/nvidia_campaign.sh tools/nvidia_feature_finish.sh tools/nvidia_feature_finish_validate.py tools/nvidia_serial_guard.py tools/nvidia_public_compare.py tools/speed_torch_seq.py tools/transformer_corpus_check.py"
fi
if [ "$NVIDIA_CAMPAIGN" = 3 ]; then
    _umap_finish_paths="tools/nvidia_umap_finish.sh tools/nvidia_umap_finish_validate.py tools/umap_real_dataset_quality.py tools/amd_serial_guard.py tools/test_amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/nvidia_serial_guard.py tools/nvidia_public_compare.py tools/nvidia_feature_finish_validate.py tools/test_nvidia_feature_finish_validate.py tools/test_nvidia_umap_finish_validate.py"
    LEG_SOURCE_PATHS_MAMBA="$LEG_SOURCE_PATHS_MAMBA $_umap_finish_paths"
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA $_umap_finish_paths"
fi
if [ "$NVIDIA_CAMPAIGN" = 4 ]; then
    _training_validation_paths="training embedding gemm transformer/__init__.mojo transformer/checks transformer/impl tools/training_validation_serial.sh tools/training_validation_admit.py tools/transformer_training_gradient_oracle.py tools/nvidia_serial_guard.py tools/amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/test_amd_serial_guard.py bindings/mojolearn/neural_network.py"
    LEG_SOURCE_PATHS_MAMBA="$LEG_SOURCE_PATHS_MAMBA $_training_validation_paths"
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA $_training_validation_paths"
fi
if [ "$NVIDIA_CAMPAIGN" = 5 ] || [ "$NVIDIA_CAMPAIGN" = 6 ]; then
    _byte_lm_paths="training embedding gemm transformer/__init__.mojo transformer/checks transformer/impl tools/training_validation_admit.py tools/byte_lm_validation_serial.sh tools/byte_lm_validation_admit.py tools/root_job_receipt.py tools/byte_lm_shape.py tools/byte_lm_real_text_capture.py tools/byte_lm_gradient_oracle.py tools/byte_lm_state_compare.py tools/tests/test_byte_lm_state_compare.py tools/nvidia_serial_guard.py tools/amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/test_amd_serial_guard.py"
    LEG_SOURCE_PATHS_MAMBA="$LEG_SOURCE_PATHS_MAMBA $_byte_lm_paths"
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA $_byte_lm_paths"
fi

if [ "$NVIDIA_CAMPAIGN" = 6 ]; then
    _compact_paths="tools/byte_lm_resume_compact_serial.sh tools/byte_lm_resume_handoff.py tools/byte_lm_handoff_transport.py tools/byte_lm_resume_transport_serial.sh tools/byte_lm_resume_transport_check.py"
    LEG_SOURCE_PATHS_MAMBA="$LEG_SOURCE_PATHS_MAMBA $_compact_paths"
    LEG_ARCHIVE_PATHS_MAMBA="$LEG_ARCHIVE_PATHS_MAMBA $_compact_paths"
fi

leg_git_archive() {
    _archive_ref=$1
    if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
        # Match canonical native_inventory's directory exclusions and include
        # ALL eligible tracked native source, not merely transitive kernels.
        # Add small tooling/metadata, never binary corpus data or result trees.
        _release_paths=$(git ls-tree -r --name-only "$_archive_ref" | python3 -c '
import pathlib, sys
excluded={".git", ".pixi", ".venv", "__pycache__", "results", "dist", "archive", "upstream"}
for line in sys.stdin:
    name=line.rstrip("\n"); p=pathlib.PurePosixPath(name)
    if any(d in excluded or d.startswith(".") for d in p.parts[:-1]): continue
    native=name.endswith(".mojo") or (name.startswith(("bindings/", "bindings/linux/", "bindings/mojolearn/", "tokenizer/tools/")) and name.endswith((".py", ".sh")))
    tooling=name.startswith("tools/") and name.endswith((".py", ".sh"))
    # stage_libs imports this helper and compiles its owned C/header sources.
    portable_math=name.startswith("bindings/portable_math/") and name.endswith((".py", ".c", ".h"))
    # bindings/merged_groups.json: the merged bindings manifest bindings/merged_build.sh compiles from.
    metadata=name in {".gitattributes", "pixi.toml", "pixi.lock", "bindings/merged_groups.json", "bindings/pyproject.toml", "bindings/mojolearn_diagnostics.py", "bindings/mojolearn/ALPHA_API.md", "README.md", "CITATION.cff", "LICENSE", "NOTICE"}
    if native or tooling or metadata or portable_math:
        if any(c.isspace() for c in name): raise SystemExit("Whitespace source paths unsupported")
        print(name)
') || return 1
        [ -n "$_release_paths" ] || return 1
        git archive --format=tar "$_archive_ref" -- $_release_paths
        return $?
    fi
    if [ "$PAYLOAD" = "mamba" ]; then
        # Deliberate word-list pathspec; none of these names contain spaces.
        # shellcheck disable=SC2086
        git archive --format=tar "$_archive_ref" -- $LEG_ARCHIVE_PATHS_MAMBA
    else
        git archive --format=tar "$_archive_ref" -- . \
            ':!bench/results' ':!verification/records'
    fi
}

leg_public_source_fetch() {
    # Source transport only: no package imports or device execution. Keep this
    # manifest separate from the existing numerical-source qualification hashes.
    cat > "$OUT/public_source_inventory.py" <<'PUBLIC_INVENTORY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
result = {}
for path in sorted(root.rglob('*')):
    if path.is_symlink():
        raise ValueError('Public archive transport refuses source symlinks')
    if path.is_file():
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1048576), b''):
                h.update(chunk)
        result[path.relative_to(root).as_posix()] = h.hexdigest()
print(json.dumps(result, sort_keys=True, separators=(',', ':')))
PUBLIC_INVENTORY
    python3 "$OUT/public_source_inventory.py" "$TMPD/archive" > "$OUT/public_source_inventory_local.json" \
        || leg_die 'Public source inventory failed'
    _public_cap=$(wc -c < "$TMPD/src.tgz" | tr -d ' ')
    if [ "$PAYLOAD" = mamba ]; then
        _public_cap=$LEG_MAMBA_ARCHIVE_MAX_BYTES
    else
        _public_cap=$((_public_cap + 1048576))
    fi
    # Remote gzip/tar implementations may change archive encoding; admission
    # compares every extracted byte instead of compressed archive bytes.
    _public_tar_cap=$(gzip -dc "$TMPD/src.tgz" | wc -c | tr -d ' ')
    _public_tar_cap=$((_public_tar_cap + 1048576))
    if [ "$PAYLOAD" = mamba ]; then
        _public_paths=$LEG_ARCHIVE_PATHS_MAMBA
        if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
            # Reuse the exact already-extracted filtered archive inventory.
            # leg_git_archive runs in a pipeline, so its shell variables do
            # not survive here. Never fall back to the broad legacy paths.
            _public_paths=$(python3 -c 'import json,sys; print(" ".join(sorted(json.load(open(sys.argv[1])))))' \
                "$OUT/public_source_inventory_local.json") || leg_die 'Missing release public-source inventory'
        fi
    else
        _public_paths=". :!bench/results :!verification/records"
    fi
    # The fixed path list is data, never executable shell input.
    case "$_public_paths" in *[!A-Za-z0-9_./:!\ -]*) leg_die 'Unsafe public archive pathspec' ;; esac
    {
        printf "source_commit='%s'\narchive_cap='%s'\ntar_cap='%s'\narchive_paths='%s'\n" \
            "$COMMIT" "$_public_cap" "$_public_tar_cap" "$_public_paths"
        cat <<'PUBLIC_FETCH'
set -eu
test ! -e /root/mojolearn || { echo 'Public source destination must be fresh' >&2; exit 2; }
cores=$(python3 -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
taskset -pc "$cores" $$
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
# Bound virtual address space for git/archive children, including lazy blob
# fetches. This transport runs before the numerical workload's serial guard.
ulimit -v 4194304
scratch=$(mktemp -d /root/mojolearn-public-source.XXXXXX)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
git_public() {
    env -i PATH="$PATH" GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
        GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c core.askPass= \
        -c http.extraHeader= -c core.hooksPath=/dev/null \
        -c pack.threads=2 -c index.threads=2 -c fetch.parallel=1 \
        -c pack.windowMemory=64m -c pack.deltaCacheSize=64m \
        -c core.packedGitLimit=256m "$@"
}
git_public init --bare "$scratch/repo.git"
git_public -C "$scratch/repo.git" remote add origin https://github.com/mojolearn/mojolearn.git
git_public -C "$scratch/repo.git" -c pack.threads=2 fetch --depth=1 --no-tags origin "$source_commit"
actual=$(git_public -C "$scratch/repo.git" rev-parse 'FETCH_HEAD^{commit}')
test "$actual" = "$source_commit" || { echo 'Fetched commit differs from pinned commit' >&2; exit 2; }
# Same git archive format/pathspec/export-ignore rules as leg_git_archive.
# Deliberate word-list expansion, restricted locally to literal path characters.
git_public -C "$scratch/repo.git" archive --format=tar "$source_commit" -- $archive_paths > "$scratch/source.tar"
test "$(wc -c < "$scratch/source.tar")" -le "$tar_cap" || { echo 'Public source tar exceeds cap' >&2; exit 2; }
gzip -c "$scratch/source.tar" > "$scratch/source.tgz"
test "$(wc -c < "$scratch/source.tgz")" -le "$archive_cap" || { echo 'Public source compressed archive exceeds cap' >&2; exit 2; }
mkdir /root/mojolearn
tar xf "$scratch/source.tar" -C /root/mojolearn
python3 /root/public_source_inventory.py /root/mojolearn > /root/public_source_inventory_remote.json
cmp /root/public_source_inventory_expected.json /root/public_source_inventory_remote.json
echo "PUBLIC_SOURCE_COMMIT=$actual"
echo 'PUBLIC_SOURCE_INVENTORY=PASS'
PUBLIC_FETCH
    } > "$OUT/public_source_fetch.sh"
    leg_ssh 'cat > /root/public_source_inventory.py' < "$OUT/public_source_inventory.py"
    leg_ssh 'cat > /root/public_source_inventory_expected.json' < "$OUT/public_source_inventory_local.json"
    leg_ssh 'cat > /root/public_source_fetch.sh' < "$OUT/public_source_fetch.sh"
    leg_ssh 'timeout -k 10 300 sh /root/public_source_fetch.sh' > "$OUT/public_source_fetch.log" 2>&1 \
        || leg_die 'Pinned public GitHub source fetch/inventory failed; no SSH fallback'
}

leg_check_tree_clean() {
    # THE LOCAL CARD COMES FROM THE WORKING TREE AND THE REMOTE CARD COMES
    # FROM THE COMMIT. If those differ for any file that can reach the bits,
    # the diff has two variables in it and the device is not the one being
    # measured. Documentation and results directories are deliberately not
    # in the list: they cannot reach a float.
    # The list is per payload: phase8 compiles seven lanes, the gemm payload
    # compiles one (DEVIATION 865).
    _paths="$LEG_SOURCE_PATHS"
    if [ "$PAYLOAD" = "phase8" ]; then _paths="$LEG_SOURCE_PATHS_PHASE8"; fi
    if [ "$PAYLOAD" = "speed" ]; then _paths="$LEG_SOURCE_PATHS_SPEED"; fi
    if [ "$PAYLOAD" = "mamba" ]; then _paths="$LEG_SOURCE_PATHS_MAMBA"; fi
    # DEVIATION 2267: the whole tree, minus results and lease records, which
    # cannot reach a float and which THIS LEG creates before the gate runs
    # (its own bench/results/e1g/<stamp>-nvidia-mamba/ refused two release
    # builds on 2026-09-08).
    # The release build (campaign 7) ships the pinned commit and makes no
    # local card, so only TRACKED files can reach its bits: an ignored or
    # untracked file (portable-math-build.json, a local test run's output)
    # never enters its archive. An uncommitted edit to a tracked file still
    # refuses.
    _untracked=normal
    if [ "$NVIDIA_CAMPAIGN" = 7 ]; then _paths=". :!bench/results :!verification/records"; _untracked=no; fi
    # The list is a deliberate word list, so it is unquoted.
    # shellcheck disable=SC2086
    _dirty=$(git status --porcelain --untracked-files=$_untracked -- $_paths 2>/dev/null || true)
    if [ -n "$_dirty" ]; then
        if [ -n "$SOURCE_REF" ]; then
            echo "  conservative clean-tree gate: modified $PAYLOAD source paths."
            echo "  The remote payload uses pinned commit $COMMIT, not these edits:"
        else
            echo "  the working tree is DIRTY for paths the $PAYLOAD payload's"
            echo "  numbers can reach:"
        fi
        echo "$_dirty" | sed 's/^/    /'
        # AN UNTRACKED FILE COUNTS TOO, and that is the half people argue
        # with. `git archive` does not ship it, so the BOX never sees it --
        # but the Apple side does: under phase8 that side is a bootstrap
        # directory built from THIS TREE, and under gemm it is a card built
        # from this tree. A new file that any lane imports is therefore in
        # one column and not the other, which is the two-variable case wearing
        # a different hat. Four sessions share this checkout, so this WILL
        # block sometimes; commit or stash, then rent.
        return 1
    fi
    return 0
}

leg_source_sha_recipe() {
    # The same recipe on both ends, byte for byte. Introduced by
    # tools/e1_unsupervised.sh after the AMD leg's commit.txt read "unknown",
    # which is a belief about what was shipped rather than a comparison.
    ( cd "$1" && \
      { find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
          | LC_ALL=C sort | xargs shasum -a 256 2>/dev/null || \
        find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
          | LC_ALL=C sort | xargs sha256sum ; } \
      | { shasum -a 256 2>/dev/null || sha256sum ; } | awk '{print $1}' )
}

leg_local_card() {
    mkdir -p "$OUT/local"
    if [ -n "$LOCAL_CARD" ]; then
        [ -f "$LOCAL_CARD" ] || leg_die "--local-card $LOCAL_CARD does not exist."
        cp "$LOCAL_CARD" "$OUT/local/apple.card"
        [ -f "$LOCAL_CARD.log" ] && cp "$LOCAL_CARD.log" "$OUT/local/apple.card.log"
        LOCAL_CARD="$OUT/local/apple.card"
        leg_say "local card SUPPLIED (not generated): $LOCAL_CARD"
        leg_say "  nothing here can check it came from this commit. That is on the operator."
        return 0
    fi
    # THE SHARED METAL LOCK (2026-09-16). What follows is a LOCAL Metal job.
    # Until today this function ran one without taking, or even looking at,
    # the lock every other Metal job on this Mac goes through. On 2026-09-16
    # it fired twice, at 12:27 and 12:29, while another lane had held that
    # lock since 12:03. Concurrent Metal on this M4 has returned NaN,
    # constant and zero outputs in two lanes with solo reruns clean, so the
    # cost of this is not a slow card, it is another lane's evidence being
    # inadmissible without anyone noticing.
    #
    # This deliberately does NOT implement a second lock. One lock with two
    # implementations grows two ideas of who holds it. It READS the lock that
    # mac_slot.sh writes and REFUSES rather than racing. The supported ways
    # through are to pass --local-card (no local Metal at all) or to run the
    # whole leg under `mac_slot.sh metal`, which makes this process the
    # holder's descendant and is detected below.
    _ml="${MOJOLEARN_METAL_LOCK:-/tmp/mojolearn-metal-slot}"
    _holder=$(cat "$_ml/pid" 2>/dev/null || true)
    case "$_holder" in ''|*[!0-9]*) _holder="" ;; esac
    if [ -n "$_holder" ] && kill -0 "$_holder" 2>/dev/null; then
        _p=$$
        _mine=no
        while [ -n "$_p" ] && [ "$_p" != 0 ] && [ "$_p" != 1 ]; do
            if [ "$_p" = "$_holder" ]; then _mine=yes; break; fi
            _p=$(ps -o ppid= -p "$_p" 2>/dev/null | tr -d ' ')
        done
        if [ "$_mine" != yes ]; then
            leg_die "the Metal lock is held by pid $_holder ($(cat "$_ml/what" 2>/dev/null | cut -c1-90)) since $(cat "$_ml/since" 2>/dev/null).
    Generating the Apple card here would run a second Metal job beside it, and a
    Metal cell taken under contention is not evidence for either side. Either
    pass --local-card PATH to skip local Metal, or run this leg under
    'mac_slot.sh metal' so it waits its turn."
        fi
    fi
    leg_say "generating the Apple reference card (device arm, IDENTICAL)"
    LOCAL_CARD="$OUT/local/apple.card"
    # NOT `cmd 2>&1 | sed`. A pipeline's status is its LAST command's, so
    # piping into `sed` for indentation reports SED's success and swallows
    # the driver's failure. That spelling was in the first version of this
    # function AND in leg_arm, where it would have turned "the guard refused
    # to arm" into "armed" -- the exact rule this file exists to enforce,
    # defeated by an indent. Redirect to a file, then indent the file.
    if MOJOLEARN_GEMM_CARD_FULL="$CARD_FULL" \
       tools/gemm_card.sh device "$LOCAL_CARD" > "$OUT/local/generate.log" 2>&1; then
        sed 's/^/    /' "$OUT/local/generate.log"
    else
        sed 's/^/    /' "$OUT/local/generate.log"
        return 1
    fi
    [ -s "$LOCAL_CARD" ] || return 1
    return 0
}

# ---------------------------------------------------------------------------
# the contamination guard and the artifact checks
# ---------------------------------------------------------------------------

leg_witness_mode() {
    # Both banners, one function. bench/gemm_card_main.mojo prints
    #   == bench/gemm_card_main.mojo [IDENTICAL] ==
    # and gemm/checks/gemm_device_check.mojo prints
    #   == gemm/checks/gemm_device_check.mojo [IDENTICAL]  sabotage: ... ==
    [ -f "$1" ] || { printf ''; return 0; }
    sed -n 's/^== [A-Za-z0-9_/.]*\.mojo \[\([A-Z][A-Z]*\)\].*$/\1/p' "$1" | head -1
}

leg_require_file() {
    if [ ! -s "$1" ]; then
        echo "  MISSING: $1"
        echo "    ($2)"
        return 1
    fi
    return 0
}

leg_layout_artifacts() {
    if ! grep -qx 'layout_exit=0' "$1/leg.txt" 2>/dev/null; then
        echo "  layout-only payload failed or did not finish; read layout-console.log"
        return 1
    fi
    # Every child redirects output to its own campaign log. A successful
    # controller console can therefore be empty, but it must be fetched.
    if [ ! -f "$1/layout-console.log" ]; then
        echo "  MISSING: $1/layout-console.log (layout-only console was not fetched)"
        return 1
    fi
    return 0
}

leg_require_identical() {
    _log="$1"; _what="$2"
    if [ ! -f "$_log" ]; then
        echo "  $_what: NO LOG at $_log -- the mode cannot be read back, so"
        echo "      nothing this run produced can be claimed as IDENTICAL."
        return 1
    fi
    _got=$(leg_witness_mode "$_log")
    if [ "$_got" != "IDENTICAL" ]; then
        echo "  $_what: CONTAMINATED -- the remote binary reports mode"
        echo "      [${_got:-<no banner>}], not [IDENTICAL]. The card is a"
        echo "      claim about NUMERIC_IDENTICAL and this run cannot support"
        echo "      it. Do not read the diff below; it is a comparison"
        echo "      between two different arithmetics."
        echo "      Check that -D MOJOLEARN_NUMERIC_IDENTICAL=1 reached the"
        echo "      remote build:  $_log"
        return 1
    fi
    echo "  $_what: mode read back from the run itself = [$_got]"
    return 0
}

# ---------------------------------------------------------------------------
# the phase8 payload: the reference column, the lane list, the mode witness
# ---------------------------------------------------------------------------

leg_lanes() {
    # THE LANE LIST COMES FROM THE JUDGE, NOT FROM A COPY OF IT. `mamba` was
    # added to tools/e1_bootstrap.sh phase 8 and to tools/e3_round_judge.sh
    # section 7 on 2026-08-23; a hardcoded list in this file would have gone
    # on reporting a green six-lane leg with the new lane silently absent,
    # which is the whole failure mode this leg exists to prevent. The
    # fallback is announced on stderr so a silent extraction failure cannot
    # look like a lane list.
    # CONTINUATION-AWARE since 2026-08-29, and the fallback it guards is not
    # theoretical: the judge's loop wrapped onto four lines when the list grew
    # from 7 lanes to 23, this extraction returned empty, and the leg announced
    # a SEVEN-lane list on a tree that has 23. The note on stderr is the only
    # reason that was visible at all -- which is the note earning its keep.
    _l=$(awk '
        /^for lane in/ { buf = $0; while (buf ~ /\\$/) { sub(/\\$/, "", buf); getline nxt; buf = buf nxt } print buf; exit }
    ' tools/e3_round_judge.sh | sed -n 's/^for lane in \(.*\); do$/\1/p' | tr -s ' ')
    if [ -z "$_l" ]; then
        _l="gemm cd kde linkage svm metrics mamba"
        echo "  NOTE: the lane list could not be read out of" >&2
        echo "        tools/e3_round_judge.sh; falling back to the literal" >&2
        echo "        list '$_l', which may be stale." >&2
    fi
    printf '%s' "$_l"
}

leg_apple_column() {
    # THE REFERENCE FOR THE phase8 PAYLOAD IS A WHOLE APPLE BOOTSTRAP
    # DIRECTORY, not a card: tools/e3_round_judge.sh section 7 diffs
    # <apple>/lanes/<lane>.identical.card against the box's, and its section
    # 1 refuses the round outright unless every column records the SAME
    # commit. Renting a box to produce the second column when the first does
    # not exist at this commit buys cards with nothing to compare them to,
    # which is exactly what the gemm payload's L1 refuses to do.
    APPLE_LANES=""
    _cand=""
    if [ -n "$APPLE_DIR" ]; then
        _cand="${APPLE_DIR%/}"
        if [ ! -d "$_cand/lanes" ]; then
            echo "  --apple-dir $_cand has no lanes/ subdirectory, so phase 8"
            echo "  never ran in it and it is not a reference column."
            return 1
        fi
    else
        for _d in $(ls -dt bench/results/e1/*/ 2>/dev/null || true); do
            [ -d "${_d}lanes" ] || continue
            _c=$(head -1 "${_d}commit.txt" 2>/dev/null || echo "")
            if [ "$_c" = "$COMMIT" ]; then _cand="${_d%/}"; break; fi
        done
        if [ -z "$_cand" ]; then
            echo "  NO APPLE COLUMN AT THIS COMMIT. Nothing under"
            echo "  bench/results/e1/ has both a lanes/ directory and"
            echo "  commit.txt = $COMMIT."
            echo "  The Apple column is made on this Mac, for nothing, with"
            echo "      bash tools/e1_bootstrap.sh"
            echo "  at this commit; or name an existing one with --apple-dir."
            return 1
        fi
    fi
    _c=$(head -1 "$_cand/commit.txt" 2>/dev/null || echo "")
    if [ "$_c" != "$COMMIT" ]; then
        echo "  THE APPLE COLUMN IS AT A DIFFERENT COMMIT."
        echo "    $_cand records ${_c:-<no commit.txt>}"
        echo "    this leg would ship $COMMIT"
        echo "  The judge's section 1 requires every column to record the"
        echo "  same commit, so this pair cannot be judged whatever the"
        echo "  cards say. Two commits is two variables."
        return 1
    fi
    APPLE_DIR="$_cand"
    for _l in $LANES; do
        if [ -f "$_cand/lanes/$_l.identical.card" ]; then
            APPLE_LANES="$APPLE_LANES $_l"
        else
            echo "  NOTE: the Apple column has no lanes/$_l.identical.card."
            echo "        The judge will call that lane's pair MISSING and"
            echo "        the box's card will have nothing to answer."
        fi
    done
    echo "  Apple column: $_cand (commit $_c)"
    echo "  its IDENTICAL lane cards:$APPLE_LANES"
    return 0
}

leg_witness_lane_mode() {
    # THE LANE DRIVERS DO NOT ALL SPEAK THE SAME BANNER, so this reads the
    # two spellings tools/e1_bootstrap.sh's own read-back accepts -- `[MODE]`
    # and `mode MODE` -- out of the CARD first and then the LOG. Measured on
    # leg 11 (2026-08-23, bench/results/e1/2026-08-23_165142-mojolearn-e2-nv):
    # gemm, cd, kde and svm print `[IDENTICAL]`, metrics prints `mode
    # IDENTICAL`, and LINKAGE PRINTS NEITHER -- its line in that bootstrap
    # log ends in an empty witness. mamba prints none either. An absent
    # witness is reported as UNWITNESSED by the caller; it is never read as a
    # pass, and it is not treated as a contamination either, because a
    # silence is not a claim.
    grep -m1 -ohE '\[(FAST|IDENTICAL)\]|mode (FAST|IDENTICAL)' "$1" "$2" 2>/dev/null \
        | head -1 | sed -e 's/^\[//' -e 's/\]$//' -e 's/^mode //'
}

# ---------------------------------------------------------------------------
# WHAT CAME HOME FROM A SPEED LEG, AND THE ONE THING THAT MAKES IT RED
#
# This payload has no card and no diff, so "red" cannot mean "the bits
# disagree". It means one of three things, and only three:
#
#   1. NOTHING MEASURABLE CAME HOME. No FSPEED round lines at all is a leg
#      that rented a box and produced no measurement.
#   2. AN `ours` ARM REPORTED THE WRONG MODE. Every driver prints the mode it
#      COMPILED in, read from the comptime constant rather than from the flag
#      it was invoked with. This whole payload is the FAST path; one header
#      saying IDENTICAL is a correctly-labelled measurement of the wrong arm,
#      which this repository was bitten by three times on 2026-08-23, and it
#      voids the table rather than one row of it.
#   3. THE SOURCE SHA DID NOT MATCH, which step 8 checks for every payload.
#
# A REFUSED ARM IS NOT RED. cuML declining to install, LightGBM's CUDA
# learner not building inside the lease, a lane whose first-ever CUDA compile
# fails -- every one of those is a RESULT about this box and this image, it
# is counted and printed, and it does not make the leg fail. Treating it as a
# failure would create pressure to quietly drop the arm that refuses, and a
# table whose arms were selected by whether they cooperated is not a table.
# ---------------------------------------------------------------------------
leg_speed_artifacts() {
    _lt="$OUT/remote/leg.txt"
    _ld="$OUT/remote/logs"
    if [ ! -d "$_ld" ]; then
        echo "  NO logs/ DIRECTORY CAME HOME. The box produced no arm logs at"
        echo "  all, so there is nothing to build a table from. Read"
        echo "  $OUT/remote/console.log and $OUT/remote/leg.txt."
        return 1
    fi
    _rounds=$(cat "$_ld"/*.log 2>/dev/null | grep -c '^FSPEED ' || true)
    _refused=$(cat "$_ld"/*.log 2>/dev/null | grep -c '^FSPEED-REFUSED' || true)
    _fast=$(grep -h '^FSPEED-HEADER' "$_ld"/*.log 2>/dev/null | grep -c 'arm=ours mode=FAST' || true)
    _ident=$(grep -h '^FSPEED-HEADER' "$_ld"/*.log 2>/dev/null | grep -c 'arm=ours mode=IDENTICAL' || true)
    echo "  arm logs:        $(ls "$_ld" | wc -l | tr -d ' ')"
    echo "  timed rounds:    ${_rounds:-0}"
    echo "  refused arms:    ${_refused:-0}   (a result about this box, NOT a failure)"
    echo "  ours headers:    ${_fast:-0} FAST, ${_ident:-0} IDENTICAL"

    # PER LANE, so a lane that produced a vendor arm and no arm of ours is
    # visible here rather than as a missing row in the table forty minutes
    # from now. A row with no `ours` arm is the shape a first-ever CUDA
    # compile failure takes.
    for _l in $SPEED_LANES; do
        _o=$(grep -h "^FSPEED .*lane=$_l .*arm=ours " "$_ld"/*.log 2>/dev/null | wc -l | tr -d ' ')
        _v=$(grep -h "^FSPEED .*lane=$_l " "$_ld"/*.log 2>/dev/null | grep -vc 'arm=ours ' || true)
        if [ "${_o:-0}" = "0" ] && [ "${_v:-0}" = "0" ]; then
            echo "    $_l: NOTHING (neither arm produced a round)"
        elif [ "${_o:-0}" = "0" ]; then
            echo "    $_l: vendor only (${_v} rounds) -- OUR ARM DID NOT RUN"
        elif [ "${_v:-0}" = "0" ]; then
            echo "    $_l: ours only (${_o} rounds) -- no opponent ran on this box"
        else
            echo "    $_l: ours ${_o} rounds, opponents ${_v} rounds"
        fi
    done

    _bad=0
    if [ "${_rounds:-0}" -lt 1 ]; then
        echo "  NO TIMED ROUND CAME HOME AT ALL. This leg rented a box and"
        echo "  measured nothing. Read the arm logs before rerunning; the"
        echo "  likeliest cause is that the first-ever CUDA build of these"
        echo "  drivers failed, which is a finding and is in $_ld."
        _bad=1
    fi
    if [ "${_ident:-0}" -gt 0 ]; then
        echo "  MODE WITNESS FAILED: ${_ident} 'ours' header(s) report"
        echo "  IDENTICAL. This payload is the FAST path and builds with no"
        echo "  -D define, so a binary that compiled IDENTICAL means the"
        echo "  environment on that box carried the mode in. Every ratio in"
        echo "  this run is void: it would be the cost of the pin wearing the"
        echo "  label of the fast arm."
        _bad=1
    fi
    if [ -f "$_lt" ]; then sed 's/^/    /' "$_lt"; fi
    return "$_bad"
}

leg_mamba_artifacts() {
    if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
        grep -q '^release_build_exit=0$' "$OUT/remote/leg.txt" || return 1
        grep -q '^release_tools_setup_exit=0$' "$OUT/remote/leg.txt" || return 1
        if [ "$LEG_QUALIFY" = 1 ]; then
            python3 - "$OUT/remote/release-build" "$GPU_ARCHS" "$QUAL_SHA" <<'RELEASE_QUALIFY_ADMIT'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd() / 'tools'))
from verify_linux_surface_qualification import retained
out=pathlib.Path(sys.argv[1]); arch, digest=sys.argv[2:]
record, _ = retained(out)
audit=json.loads((out / 'wheel-audit.json').read_text())
if (record['vendor'] != 'cuda' or record['wheel_sha256'] != digest
        or audit.get('sha256') != digest or audit.get('runtime_architecture') != arch):
    raise SystemExit('Installed wheel/device witness mismatch')
print('QUALIFIED_NOT_PUBLISHED: cuda/' + arch + ' wheel ' + digest)
RELEASE_QUALIFY_ADMIT
            return $?
        fi
        python3 - "$OUT/remote/release-build" "$GPU_ARCHS" "$COMMIT" "$OUT/source_inventory_local.json" <<'RELEASE_ADMIT'
import hashlib, json, pathlib, sys
out=pathlib.Path(sys.argv[1]); arch, commit, inventory_path=sys.argv[2:]
if (out / 'exit_code').read_text().strip() != '0': raise SystemExit('Build campaign failed')
rows=[r.split('\t') for r in (out / 'results.tsv').read_text().splitlines()]
if rows != [[n, '0'] for n in ('resource-prefix-tests','physical-source-preflight','full46-build','build-proof-check')]: raise SystemExit('Incomplete build campaign')
proof=json.loads((out / 'build/build-provenance.json').read_text())
before=json.loads((out / 'preflight.json').read_text())
if proof.get('complete') is not True or proof.get('build_exit') != 0 or proof.get('source_commit') != commit: raise SystemExit('Invalid build proof')
witness=before.get('device_architecture')
# CUDA reports compute capability sm_90 for H100; its compiled target is
# sm_90a. Match the remote build's existing Hopper rule, not an arbitrary suffix.
architecture_matches = witness == arch or (witness, arch) == ('sm_90', 'sm_90a')
if not architecture_matches or before.get('vendor') != 'cuda' or before.get('source_inventory') != proof.get('source_inventory'): raise SystemExit('Physical/source witness mismatch')
if proof.get('source_inventory') != json.loads(pathlib.Path(inventory_path).read_text()): raise SystemExit('Local/archive/build source inventories differ')
extensions=proof['extensions']
sys.path.insert(0, str(pathlib.Path.cwd() / 'tools'))
from verify_linux_surface_qualification import MODES, expected_bindings
if len(extensions) != sum(len(expected_bindings(mode, True)) for mode in MODES): raise SystemExit('Incomplete native payload')
for name, digest in extensions.items():
    p=pathlib.PurePosixPath(name)
    if not name.startswith('mojolearn/cuda/'+arch+'/') or '..' in p.parts: raise SystemExit('Wrong architecture/path')
    path=out / 'build/sets' / p.relative_to('mojolearn')
    with path.open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(1048576), b''): h.update(block)
    if h.hexdigest()!=digest: raise SystemExit('Fetched native byte mismatch')
print('BUILT_NOT_INSTALLED: one actual CUDA architecture,', len(extensions), 'retained extensions')
RELEASE_ADMIT
        return $?
    fi
    if [ "$NVIDIA_CAMPAIGN" = 6 ]; then
        grep -q '^byte_lm_resume_exit=0$' "$OUT/remote/leg.txt" || return 1
        cmp "$OUT/source_inventory_local.json" "$OUT/remote/source_inventory.json" || return 1
        python3 tools/byte_lm_resume_transport_check.py "$OUT/remote" --action "$BYTE_RESUME_ACTION" --vendor "$VENDOR" --baseline-sha "$BYTE_BASE_SHA" --foreign-sha "$BYTE_FOREIGN_SHA" --checkpoint-sha "$BYTE_CHECKPOINT_SHA"
        return $?
    fi
    if [ "$NVIDIA_CAMPAIGN" = 5 ]; then
        grep -q '^byte_lm_validation_exit=0$' "$OUT/remote/leg.txt" || return 1
        cmp "$OUT/source_inventory_local.json" "$OUT/remote/source_inventory.json" || return 1
        # Admit the shape this campaign was asked to capture. Without the shape
        # a dedicated second-shape lease asks to admit the certified shape, finds
        # no certified captures because it was told not to make any, and refuses
        # itself while the tree it did make sits there correct and unadmitted.
        python3 tools/byte_lm_validation_admit.py "$OUT/remote/byte-lm-validation" \
            ${BYTE_LM_SHAPE:+--shape "$BYTE_LM_SHAPE"}
        return $?
    fi
    if [ "$NVIDIA_CAMPAIGN" = 4 ]; then
        grep -q '^training_validation_exit=0$' "$OUT/remote/leg.txt" || return 1
        cmp "$OUT/source_inventory_local.json" "$OUT/remote/source_inventory.json" || return 1
        python3 tools/training_validation_admit.py "$OUT/remote/training-validation"
        return $?
    fi
    if [ "$NVIDIA_CAMPAIGN" = 3 ]; then
        grep -q '^umap_finish_exit=0$' "$OUT/remote/leg.txt" || return 1
        python3 tools/nvidia_umap_finish_validate.py "$OUT/remote/umap-finish"
        return $?
    fi
    if [ "$NVIDIA_CAMPAIGN" = 2 ]; then
        grep -q '^feature_finish_exit=0$' "$OUT/remote/leg.txt" || return 1
        python3 tools/nvidia_feature_finish_validate.py "$OUT/remote/feature-finish"
        return $?
    fi
    _md="$OUT/remote/mamba-cert"
    _bad=0
    leg_require_file "$_md/results.tsv" \
        "the Mamba certificate produced no results.tsv" || _bad=1
    leg_require_file "$_md/environment.txt" \
        "the Mamba certificate produced no environment.txt" || _bad=1
    leg_require_file "$_md/device.csv" \
        "the Mamba certificate produced no device inventory" || _bad=1
    leg_require_file "$_md/SHA256SUMS" \
        "the Mamba certificate produced no SHA256SUMS" || _bad=1
    if [ "$_bad" = "0" ]; then
        if ! grep -q '^mode=IDENTICAL$' "$_md/environment.txt"; then
            echo "  MAMBA CERT MODE IS NOT IDENTICAL."
            _bad=1
        fi
        if ! grep -q "^vendor=$VENDOR$" "$_md/environment.txt" ||
           ! grep -q "^schema=mojolearn.mamba.backward-certificate.${VENDOR}.v2$" \
                "$_md/environment.txt"; then
            echo "  MAMBA CERT VENDOR/SCHEMA DOES NOT MATCH $VENDOR."
            _bad=1
        fi
        if ! grep -q "^commit=$COMMIT$" "$_md/environment.txt"; then
            echo "  MAMBA CERT COMMIT DOES NOT MATCH THE PINNED ARCHIVE."
            _bad=1
        fi
        _green=$(awk -F '\t' '$2=="GREEN" {n++} END {print n+0}' "$_md/results.tsv")
        _red=$(awk -F '\t' '$2=="RED" {n++} END {print n+0}' "$_md/results.tsv")
        if [ "$_green" != "5" ] || [ "$_red" != "0" ]; then
            echo "  MAMBA CERT IS INCOMPLETE: green=$_green red=$_red (expected 5/0)."
            _bad=1
        fi
        for _family in mamba1 mamba2 mamba3 mamba2-l257 mamba2-state; do
            if ! awk -F '\t' -v family="$_family" '
                $1 == family && $2 == "GREEN" && $3 == "0" && NF == 5 &&
                length($4) == 64 && $4 !~ /[^0-9a-f]/ &&
                length($5) == 64 && $5 !~ /[^0-9a-f]/ { found=1 }
                END { exit !found }
            ' "$_md/results.tsv"; then
                echo "  MAMBA CERT HAS NO COMPLETE GREEN $_family MANIFEST ROW."
                _bad=1
            fi
        done
        if ! (cd "$_md" && sha256sum -c SHA256SUMS >/dev/null 2>&1); then
            echo "  MAMBA CERT SHA256SUMS VERIFICATION FAILED."
            _bad=1
        fi
        if ! python3 tools/mamba_backward_identity.py validate "$_md"; then
            echo "  MAMBA CERT NATIVE GRADIENT VALIDATION FAILED."
            _bad=1
        fi
        cat "$_md/results.tsv"
    fi
    grep -q '^umap_identity_exit=0$' "$OUT/remote/leg.txt" 2>/dev/null || {
        echo "  remote UMAP identity witness failed or did not finish."
        _bad=1
    }
    if ! python3 tools/umap_identity_compare.py \
        "$OUT/remote/umap.identity.log" "$OUT/remote/umap.identity.log"; then
        _bad=1
    fi
    grep -q '^mamba_cert_exit=0$' "$OUT/remote/leg.txt" 2>/dev/null || {
        echo "  remote Mamba payload exited non-zero or did not finish."
        _bad=1
    }
    grep -q '^followup_exit=0$' "$OUT/remote/leg.txt" 2>/dev/null || {
        echo "  UMAP/Mamba follow-up failed or is incomplete."
        _bad=1
    }
    if [ "$CONTINUED_CERT_CHECKS" = 1 ]; then
        leg_continued_artifacts || _bad=1
    fi
    return "$_bad"
}

leg_continued_artifacts() {
    grep -q '^continued_exit=0$' "$OUT/remote/leg.txt" 2>/dev/null || {
        echo "  continued native checks failed or are incomplete."
        return 1
    }
    if [ "$(cat "$OUT/remote/continued/commit.txt" 2>/dev/null)" != "$COMMIT" ]; then
        echo "  continued native checks do not match the pinned source."
        return 1
    fi
    python3 tools/continued_cert_compare.py "$OUT/remote/continued" \
        --out "$OUT/continued-validation.json"
}

leg_phase8_artifacts() {
    # WHAT CAME HOME, lane by lane. This leg does NOT judge these cards --
    # tools/e3_round_judge.sh section 7 does, against the Apple column. What
    # is checked here is everything that would make judging them meaningless:
    # a card that is not there, and a card whose own run says it was compiled
    # in the other arithmetic.
    _rc=0
    _unwit=""
    if [ ! -d "$E1_DEST/lanes" ]; then
        echo "  NO lanes/ DIRECTORY CAME HOME. Phase 8 wrote no card on this"
        echo "  box. Read $E1_DEST/bootstrap.log, or"
        echo "  $OUT/remote/bootstrap_console.log if even that is missing."
        return 1
    fi
    echo "  lane cards in $E1_DEST/lanes:"
    for _l in $LANES; do
        _card="$E1_DEST/lanes/$_l.identical.card"
        _log="$E1_DEST/lanes/$_l.identical.log"
        if [ ! -s "$_card" ]; then
            echo "    $_l [IDENTICAL]: NO CARD -- the judge will call this"
            echo "        pair MISSING. ($_log)"
            _rc=1
            continue
        fi
        _n=$(grep -vc '^#\|^$' "$_card" || true)
        _w=$(leg_witness_lane_mode "$_card" "$_log")
        case "$_w" in
            IDENTICAL)
                echo "    $_l [IDENTICAL]: $_n records, mode read back from the run = [IDENTICAL]" ;;
            FAST)
                echo "    $_l [IDENTICAL]: $_n records, AND THE RUN REPORTS MODE [FAST]."
                echo "        CONTAMINATED: this card is filed as a"
                echo "        NUMERIC_IDENTICAL claim and the binary that"
                echo "        wrote it was the other arithmetic. Do not judge"
                echo "        it. ($_log)"
                _rc=1 ;;
            *)
                echo "    $_l [IDENTICAL]: $_n records, mode UNWITNESSED"
                _unwit="$_unwit $_l" ;;
        esac
    done
    if [ -n "$_unwit" ]; then
        echo "  UNWITNESSED lanes:$_unwit"
        echo "    Those drivers print no mode line at all, so nothing in"
        echo "    their own output says which arithmetic they were compiled"
        echo "    with. Measured 2026-08-23: linkage and mamba are the two."
        echo "    This is REPORTED rather than asserted in either direction;"
        echo "    the evidence that the pass was IDENTICAL is the other"
        echo "    lanes' banners from the same loop, which is weaker than a"
        echo "    banner of their own and must not be quoted as one."
    fi
    echo "  FAST cards (recorded, never a cross-vendor claim):"
    for _l in $LANES; do
        if [ -s "$E1_DEST/lanes/$_l.fast.card" ]; then
            echo "    $_l [FAST]: present"
        else
            echo "    $_l [FAST]: absent"
        fi
    done
    if [ -f "$E1_DEST/bootstrap.log" ]; then
        _nf=$(grep -c 'PHASE8-FINDING' "$E1_DEST/bootstrap.log" 2>/dev/null || true)
        echo "  phase-8 findings: ${_nf:-0}"
        grep 'PHASE8-FINDING' "$E1_DEST/bootstrap.log" 2>/dev/null | sed 's/^/      /' || true
        echo "    A FINDING IS NOT AN ABORT and it is not this leg's verdict"
        echo "    (tools/e1_bootstrap.sh: 'a lane that fails here is a"
        echo "    FINDING, never an abort'). In particular mamba's FAST arm"
        echo "    HAS NEVER BEEN BUILT ANYWHERE, so a 'mamba [fast]' finding"
        echo "    is EXPECTED here and is information."
    fi
    return $_rc
}

leg_phase9_artifacts() {
    # WHAT A PHASE-9 LEG OWES, and it is not a lane card. Phase 8 asks a
    # CROSS-VENDOR question and pays for it with a card this Mac diffs later.
    # Phase 9 asks a ONE-BOX question -- same fit, same input, same GPU,
    # twice, same bits? -- which is answered on the box and needs no second
    # column. Running leg_phase8_artifacts over a phase-9 leg therefore went
    # red for a missing lanes/ directory that was never going to exist, and
    # buried the arms that DID come home under a failure that meant nothing.
    #
    # THE ONE THING THIS CHECKS IS THAT AN ARM WAS MEASURED AT ALL. A tier
    # whose binaries did not build reports REFUSED per lane, which is a
    # RESULT and is printed, not failed: "not measured" and "measured clean"
    # must not look the same, and both are legible here. What goes red is an
    # arm with no file whatsoever, and a MOVED lane under identical.
    _rc=0
    if [ ! -d "$E1_DEST/stability" ]; then
        echo "  NO stability/ DIRECTORY CAME HOME. Phase 9 measured nothing on"
        echo "  this box. Read $E1_DEST/bootstrap.log, or"
        echo "  $OUT/remote/bootstrap_console.log if even that is missing."
        return 1
    fi
    echo "  phase-9 build set: $P9_BINDINGS"
    echo "  phase-9 lane set:  ${P9_LANES:-<all lanes>}"
    grep -h 'set: .* of 10 binaries' "$E1_DEST/bootstrap.log" 2>/dev/null \
        | sed 's/^/    /'
    for _m in fast identical; do
        _t="$E1_DEST/stability/$_m.txt"
        if [ ! -s "$_t" ]; then
            echo "    $_m: NO ARM. This tier was not measured on this box."
            _rc=1
            continue
        fi
        echo "    $_m: $(sed -n 's/^mode=.*  stable=/stable=/p' "$_t" | tail -1)"
        sed -n '/^MOVED: /p;/^REFUSED: /p' "$_t" | sed 's/^/      /'
        # A MOVED LANE IS THE FINDING UNDER FAST AND THE FAILURE ABOVE IT.
        # repeat_run_stability.py already returns non-zero for exactly this
        # case; it is restated here because the bootstrap swallows that
        # status into a PHASE9-FINDING line and this leg's verdict must not
        # be greener than the run it fetched.
        if [ "$_m" != "fast" ] && grep -q '^MOVED: ' "$_t"; then
            echo "      A LANE MOVED UNDER $_m. That tier's whole promise is"
            echo "      that it does not, so this leg is RED for it."
            _rc=1
        fi
    done
    if [ -s "$E1_DEST/stability/concurrent.txt" ]; then
        echo "    concurrent probe (all tiers live at once, called round-robin):"
        tail -6 "$E1_DEST/stability/concurrent.txt" | sed 's/^/      /'
    else
        echo "    concurrent probe: ABSENT. Sequential repeats UNDER-REPORT --"
        echo "    one device context leaves the queue empty and an"
        echo "    arrival-order defect reproduces its own last answer -- so a"
        echo "    clean sequential arm without this probe is a weaker result"
        echo "    than it looks."
    fi
    if [ -f "$E1_DEST/bootstrap.log" ]; then
        _nf=$(grep -c 'PHASE9-FINDING' "$E1_DEST/bootstrap.log" 2>/dev/null || true)
        echo "  phase-9 findings: ${_nf:-0}"
        grep 'PHASE9-FINDING' "$E1_DEST/bootstrap.log" 2>/dev/null | sed 's/^/      /' || true
    fi
    return $_rc
}

leg_archive_required() {
    if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
        echo 'pixi.toml pixi.lock tools/release061_remote_build.sh tools/byte_lm_installed_step.py tools/linux_surface_qualification.sh tools/test_linux_surface_resource_caps.py tools/nvidia_serial_guard.py tools/amd_serial_guard.py tools/check_linux_release_qualification.py tools/verify_linux_surface_qualification.py tools/compare_ordered_python.py bindings/linux/build_sets.sh bindings/linux/stage_libs.py bindings/mojolearn/_backend.py'
        return
    fi
    if [ "$NVIDIA_CAMPAIGN" = 6 ]; then echo "$_compact_paths"; fi
    # What must be inside the archive for THIS payload to be worth shipping.
    # A word list on purpose, so the caller can iterate it.
    if [ "$PAYLOAD" = "speed" ]; then
        # PER FAMILY, for the same reason phase8's list is per lane: a
        # driver that is not committed at this sha is caught HERE, for
        # nothing, instead of surfacing forty minutes into a rental with no
        # numbers to show for it. The table builder is in every list because
        # a leg that brings home lines nothing can parse has brought home
        # nothing.
        case "$SPEED_FAMILY" in
            gemmseq)
                echo "bench/speed/gemm_speed_main.mojo bench/speed/seq_speed_main.mojo tools/speed_gemm_arm.py tools/speed_torch_seq.py tools/fast_speed_table.py tools/leg_status.py" ;;
            classical)
                echo "bench/speed/classical_speed_main.mojo tools/speed_cuml_arm.py tools/fast_speed_table.py tools/leg_status.py" ;;
            forest)
                echo "bench/speed/forest_speed_arm.py tools/speed_gbdt_arm.py tools/fast_speed_table.py tools/leg_status.py" ;;
        esac
    elif [ "$PAYLOAD" = "phase8" ]; then
        # EVERY LANE PHASE 8 DRIVES, not only the two this file is named
        # after (DEVIATION 866). G2 checks each of these is inside the
        # archive, so a lane whose driver is not committed at this sha is
        # caught HERE, for nothing, instead of surfacing as a PHASE8-FINDING
        # forty minutes into a rental with no card to show for it.
        # `repeat_run_stability.py` is in this list for the same reason every
        # lane driver is: a leg that reaches the box without it spends the lease
        # and comes home unable to say whether a tier is run-to-run stable
        # on this vendor.
        echo "tools/e1_bootstrap.sh tools/repeat_run_stability.py bench/gemm_card_main.mojo gemm/checks/gemm_identical.mojo solver/cd_main.mojo kde/kde_main.mojo hierarchy/linkage_main.mojo svm/svc_main.mojo metrics/metrics_main.mojo mamba/checks/mamba_check.mojo"
    elif [ "$PAYLOAD" = "mamba" ]; then
        if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
            echo "bench/knn_layout_dispatch_check.mojo bench/knn_layout_dispatch_price.mojo tools/knn_layout_dispatch_price.sh pixi.toml pixi.lock"
            return
        fi
        echo "tools/mamba_backward_certify.sh tools/mamba_backward_identity.py tools/mamba_gradient_oracle.py tools/with_identical_mode.sh tools/with_build_lock.sh checks/native_tests/fixtures/mamba/gen_corpus.py checks/kernel_matrix.mojo checks/kernel_matrix_gemm.mojo mamba/checks/mamba_backward_device_tail_dump.mojo mamba/checks/mamba2_backward_tail_dump.mojo mamba/checks/mamba3_backward_tail_dump.mojo"
        if [ "$NVIDIA_CAMPAIGN" != 0 ]; then
            echo "tools/nvidia_campaign.sh tools/nvidia_feature_finish.sh tools/nvidia_feature_finish_validate.py tools/nvidia_serial_guard.py tools/nvidia_public_compare.py tools/speed_torch_seq.py transformer/checks/transformer_backward_check.mojo transformer/corpus/gen_corpus.py bench/gemv_serial_layout_main.mojo bench/knn_index_layout_main.mojo"
        fi
        if [ "$NVIDIA_CAMPAIGN" = 3 ]; then
            echo "tools/nvidia_umap_finish.sh tools/nvidia_umap_finish_validate.py tools/umap_real_dataset_quality.py tools/amd_serial_guard.py tools/test_amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/test_nvidia_feature_finish_validate.py tools/test_nvidia_umap_finish_validate.py"
        fi
        if [ "$NVIDIA_CAMPAIGN" = 4 ]; then
            echo "training/__init__.mojo training/estimator.mojo training/checks/train_loop.mojo training/checks/train_gradient_capture.mojo training/checks/optimizer.mojo training/checks/loss.mojo embedding/checks/embedding_identical.mojo gemm/host_entry.mojo tools/training_validation_serial.sh tools/training_validation_admit.py tools/transformer_training_gradient_oracle.py tools/nvidia_serial_guard.py tools/amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/test_amd_serial_guard.py bindings/mojolearn/neural_network.py"
        fi
        if [ "$NVIDIA_CAMPAIGN" = 5 ] || [ "$NVIDIA_CAMPAIGN" = 6 ]; then
            echo "training/byte_lm.mojo training/corpus/tinyshakespeare/input.txt training/corpus/tinyshakespeare/manifest.json training/corpus/tinyshakespeare/manifest-b4-l32.json embedding/checks/embedding_identical.mojo gemm/host_entry.mojo bindings/_mojolearn_byte_lm.mojo bindings/build_byte_lm.sh bindings/_mojolearn_byte_lm_host.mojo bindings/build_byte_lm_host.sh bindings/mojolearn/language_model.py bindings/mojolearn/_byte_lm_impl.py bindings/mojolearn/tests/test_byte_lm_surface.py tools/training_validation_admit.py tools/byte_lm_validation_serial.sh tools/byte_lm_validation_admit.py tools/root_job_receipt.py tools/byte_lm_shape.py tools/byte_lm_real_text_capture.py tools/byte_lm_gradient_oracle.py tools/byte_lm_state_compare.py tools/tests/test_byte_lm_state_compare.py tools/nvidia_serial_guard.py tools/amd_serial_guard.py tools/test_nvidia_serial_guard.py tools/test_amd_serial_guard.py"
        fi
    else
        echo "gemm/checks/gemm_identical.mojo"
    fi
}

# ---------------------------------------------------------------------------
# THE DEVICE CARD IS NOT ONE SEQUENCE. Measured 2026-08-23 on the Apple leg:
# `tools/gemm_card.sh device` produces a card with THREE blocks -- the same 60
# tags, the same 60 hashes, and the sequence number restarting at 0 each time,
# because the emitter runs the device arm at three launch geometries and
# appends all three to one trace file.
#
# `tools/identity_trace_diff.py` REFUSES that file. Its format requires the
# sequence to start at 0 and increase by exactly 1, so it exits 2 with
#
#     parse error: apple.card:63: seq out of order: expected 60, got 0
#
# and an exit 2 is a PARSE ERROR, not a divergence. The first version of this
# function read every non-zero status as "the cards diverge", so a card the
# differ could not read at all would have been reported as a cross-vendor
# divergence -- the worst possible misreading, and it is exactly what a leg
# is for if nobody ever runs it against a real card.
#
# So: split both cards on the sequence restarts, require both sides to have
# the SAME number of blocks (a side that emitted a different number of launch
# geometries is itself a finding, and a loud one), and diff block against
# block. NOTHING IS DROPPED and the split is announced, because a quiet
# substitution here would be a fabricated comparison.
# ---------------------------------------------------------------------------
leg_split_card() {
    # $1 card, $2 path prefix. Writes <prefix>.1, <prefix>.2, ... and echoes
    # the block count. Comments are dropped and one fresh header is written
    # per block, so each block is a whole card by the differ's rules.
    awk -F'\t' -v pre="$2" '
        /^#/ { next }
        NF < 5 { next }
        $1 == "0" {
            b++; out = pre "." b
            printf "# format: mojolearn-identity-trace v1\n" > out
        }
        {
            if (b == 0) {
                b = 1; out = pre "." b
                printf "# format: mojolearn-identity-trace v1\n" > out
            }
            print > out
        }
        END { print b + 0 }' "$1"
}

leg_diff_cards() {
    _a="$1"; _b="$2"; _o="$3"
    rm -f "$TMPD"/blk_a.* "$TMPD"/blk_b.*
    _na=$(leg_split_card "$_a" "$TMPD/blk_a")
    _nb=$(leg_split_card "$_b" "$TMPD/blk_b")

    if [ "${_na:-0}" -lt 1 ] || [ "${_nb:-0}" -lt 1 ]; then
        echo "  ONE OF THE CARDS HAS NO RECORDS AT ALL"
        echo "    APPLE: ${_na:-0} block(s)   $VLABEL: ${_nb:-0} block(s)"
        echo "    This is not a divergence. There is nothing to compare."
        return 1
    fi
    if [ "$_na" != "$_nb" ]; then
        echo "  BLOCK COUNT MISMATCH: APPLE emitted $_na, $VLABEL emitted $_nb."
        echo "    The emitter writes one sequence block per launch geometry,"
        echo "    so the two machines ran DIFFERENT NUMBERS OF GEOMETRIES."
        echo "    That is a bigger finding than any hash and it has to be"
        echo "    resolved before a stage name from either side means"
        echo "    anything. It is not a divergence."
        return 1
    fi
    if [ "$_na" -gt 1 ]; then
        echo "  this card carries $_na sequence blocks (one per launch"
        echo "  geometry, sequence numbers restart in each). The differ"
        echo "  refuses a multi-run file, so every block is diffed against"
        echo "  its opposite number. Nothing is dropped."
    fi

    : > "$_o"
    _i=1
    _rc=0
    _first=""
    _firstblk=""
    while [ "$_i" -le "$_na" ]; do
        _brc=0
        {
            echo "############ block $_i of $_na ############"
        } >> "$_o"
        "$PY" "$DIFFER" "$TMPD/blk_a.$_i" "$TMPD/blk_b.$_i" \
            --labels "APPLE,$VLABEL" > "$TMPD/blkdiff.$_i" 2>&1 || _brc=$?
        cat "$TMPD/blkdiff.$_i" >> "$_o"
        if [ "$_brc" = "2" ]; then
            # EXIT 2 IS "I CANNOT READ THIS", NOT "THEY DIFFER".
            echo "  THE DIFFER COULD NOT READ BLOCK $_i (exit 2)."
            sed 's/^/    /' "$TMPD/blkdiff.$_i" | head -10
            echo "    A parse or dump-integrity failure VOIDS every other"
            echo "    conclusion in the report. This is not a divergence and"
            echo "    must not be recorded as one."
            return 2
        fi
        if [ "$_brc" != "0" ] && [ -z "$_first" ]; then
            _first=$(sed -n 's/^  FIRST DIVERGENCE: //p' "$TMPD/blkdiff.$_i" | head -1)
            _firstblk="$_i"
            _rc=1
        fi
        _i=$((_i + 1))
    done

    if [ "$_rc" = "0" ]; then
        sed 's/^/    /' "$TMPD/blkdiff.1" | head -40
        echo
        echo "  NO DIVERGENCE at any matched stage, in any of $_na block(s)."
        echo "  Read that as what it is: the two buffers held the same bits at"
        echo "  every checkpoint the card hashes. It is not proof the two"
        echo "  computations were identical, and anything not hashed is"
        echo "  invisible."
        return 0
    fi

    sed 's/^/    /' "$TMPD/blkdiff.$_firstblk" | head -40
    echo
    if [ -n "$_first" ]; then
        echo "  FIRST DIVERGING STAGE: $_first   (block $_firstblk of $_na)"
    else
        echo "  BLOCK $_firstblk DIVERGES BEFORE ANY HASH COMPARISON."
        echo "  Read STEP 2 above: if the tag sequences do not match, the two"
        echo "  runs took different code paths and no hash comparison between"
        echo "  them means anything. Fix the path difference first."
    fi
    echo "  This is a LOCATION, not a verdict. Walk the ladder INTEGERS"
    echo "  BEFORE FLOATS: an integer stage that diverges is a code-path or"
    echo "  partition difference and is bigger than any numeric row; resolve"
    echo "  it before reading one float stage. The runbook's 'walking a"
    echo "  divergence' section is the procedure."
    return 1
}

# ---------------------------------------------------------------------------
# DEVIATION 862 -- THE UNARMED WINDOW, CLOSED FROM THIS MACHINE
#
# The safety story above says "the pod is created; from this instant to step
# 3 the box is BILLING AND UNARMED", and until this deviation that window had
# exactly one guard: --ready-timeout, which is a `while` loop IN THIS
# PROCESS. Kill this process inside that window -- a SIGKILL, a terminal that
# goes away, a Ctrl-C at the wrong second -- and NOTHING anywhere ends the
# pod. The EXIT trap does not run for SIGKILL. The on-pod watchdog does not
# exist yet. RunPod bills until a pod is TERMINATED, and a container that
# exits is RESTARTED rather than stopped (tools/runpod_guard.sh header,
# measured on a real pod). So the claim that the window was "bounded IN CODE"
# was true only for the paths where this process survives, which are not the
# paths that produce orphans.
#
# tools/e2_remote_leg.sh met this shape on DigitalOcean as leg 10: the create
# succeeded, the response body was unreadable, the script parsed no id,
# printed "create FAILED" and exited through a teardown that had nothing to
# destroy -- an orphan MI325X found by hand nineteen minutes later. Its
# answer was a DETACHED dead-man armed BEFORE the create and keyed by NAME
# rather than by an id the script might never learn. This is that answer,
# adapted to RunPod and to this file's key discipline.
#
# THREE LAYERS, FAILING DIFFERENTLY:
#   1. the on-pod watchdog. Survives this Mac entirely -- power, sleep,
#      network. It cannot exist before the pod does, which is the hole.
#   2. THIS. A detached `sh` here, surviving this script's death and the
#      shell that launched it. It does NOT survive the laptop powering off,
#      which is why it is not layer one.
#   3. leg_terminate at the end of the work, which ends a normal leg.
#
# THE CLOCK IS DELIBERATELY THE LATEST OF THE THREE: READY_TIMEOUT + the
# lease + 300s, measured from just before the create. Later than the on-pod
# watchdog's deadline in every timing this leg can reach, so it never
# pre-empts layer 1 and never kills a leg that is still fetching. It exists
# for the run where layer 1 WAS NEVER ARMED. With the defaults it caps an
# abandoned unarmed pod at 75 minutes instead of forever.
#
# THE KEY IS NOT IN ITS ARGV EITHER. tools/e2_remote_leg.sh interpolates its
# DigitalOcean token into a `nohup bash -c "..."` string, so that token sits
# in a process command line for the whole hour. This one writes its own 0600
# curl config beside its script, OUTSIDE TMPD (which the teardown deletes),
# and both go when it fires or when it is cancelled. The dry run's M2 proves
# the key is in no argv and M4 runs the thing against stubs.
#
# `trap "" HUP INT` BEFORE `exec`, AND NOT TERM. Ignored signals survive an
# exec, so this is how a POSIX shell gets what bash spells `disown`: a Ctrl-C
# in this terminal sends SIGINT to the whole foreground process group and
# would otherwise take the dead-man with it -- the one signal most likely to
# arrive at the exact moment the guard is needed. TERM is left deliverable so
# that leg_cancel_deadman's `kill` still works.
# ---------------------------------------------------------------------------

leg_write_deadman() {   # <dir> <seconds> <pod name>; composes, never arms
    _dmd="$1"; _dmsecs="$2"; _dmname="$3"
    ( umask 077; mkdir -p "$_dmd" )
    ( umask 077
      printf 'header = "Authorization: Bearer %s"\nsilent\nshow-error\n' \
          "$RUNPOD_API_KEY" > "$_dmd/curlrc" )
    cat > "$_dmd/deadman.sh" <<'DEADMAN_EOF'
#!/bin/sh
# Written by tools/gemm_remote_leg.sh (DEVIATION 862). DETACHED ON PURPOSE.
# It ends the pod that leg created, if that leg is no longer here to do it.
# Keyed by id when the id is known and by NAME when it is not, because the
# worst case in this file is a create that succeeded and an id nobody parsed.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
sleep @SECS@
_log="$D/deadman.log"
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) dead-man firing for @PODNAME@" >> "$_log"
_ids=""
if [ -s "$D/pod_id.txt" ]; then _ids="$(cat "$D/pod_id.txt")"; fi
# REST unreachable -> GraphQL, through the copy of tools/runpod_graphql.py beside this script
gql() {  # METHOD URL OUT REST_CODE REST_CURL_EXIT -> prints the code to use
    if [ -f "$D/runpod_graphql.py" ] && @PY@ "$D/runpod_graphql.py" decide "$1" "$4" "$5" "$2" 2>>"$_log"; then
        _g=$(@PY@ "$D/runpod_graphql.py" --curlrc "$D/curlrc" rest "$1" "$2" "$3" 2>>"$_log") || _g=000
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $1 $2 through GraphQL -> $_g" >> "$_log"
        printf '%s' "$_g"
    else
        printf '%s' "$4"
    fi
}
if [ -z "$_ids" ]; then
    _x=0; _c="$(curl -K "$D/curlrc" -o "$D/pods.json" -w '%{http_code}' -X GET "@HOST@@PODSPATH@" 2>>"$_log")" || _x=$?
    [ "$_x" = 0 ] || _c=000
    gql GET "@HOST@@PODSPATH@" "$D/pods.json" "$_c" "$_x" > /dev/null
    _ids="$(@PY@ "$D/byname.py" "$D/pods.json" "@PODNAME@")"
fi
if [ -z "$_ids" ]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) no id file and no pod named @PODNAME@: nothing to end" >> "$_log"
else
    for _id in $_ids; do
        for _u in "@HOST@@PODSPATH@/$_id" "@HOSTV1@/v1/pods/$_id"; do
            _x=0; _c="$(curl -K "$D/curlrc" -o /dev/null -w '%{http_code}' -X DELETE "$_u" 2>>"$_log")" || _x=$?
            [ "$_x" = 0 ] || _c=000
            echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) DELETE $_u -> $_c" >> "$_log"
            _c="$(gql DELETE "$_u" "$D/delete.json" "$_c" "$_x")"
            case "$_c" in 2*|404) break ;; esac
        done
    done
fi
# THE CREDENTIAL LEAVES WITH THE JOB. Its only reason to be on disk was that
# DELETE; the log beside it is the evidence and carries nothing secret.
rm -f "$D/curlrc"
DEADMAN_EOF
    # The by-name parser is a FILE rather than a heredoc inside the script
    # above, because a heredoc nested in a heredoc is how a generator quietly
    # ships a body that ends early. One file, one job, and `sh -n` can see it.
    cp "$LEG_GQL" "$_dmd/runpod_graphql.py" || { echo "  cannot copy the GraphQL fallback beside the dead-man"; return 1; }
    cat > "$_dmd/byname.py" <<'BYNAME_EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(0)
if isinstance(d, list):
    d = {"items": d}
pods = d.get("items") or d.get("pods") or d.get("data") or []
print(" ".join(str(p.get("id", "")) for p in pods if p.get("name") == sys.argv[2]))
BYNAME_EOF
    sed -e "s|@SECS@|$_dmsecs|g" \
        -e "s|@PODNAME@|$_dmname|g" \
        -e "s|@HOST@|$RP_HOST|g" \
        -e "s|@HOSTV1@|$RP_HOST_V1|g" \
        -e "s|@PODSPATH@|$RP_PODS_PATH|g" \
        -e "s|@PY@|$PY|g" \
        "$_dmd/deadman.sh" > "$_dmd/deadman.sh.subst"
    mv "$_dmd/deadman.sh.subst" "$_dmd/deadman.sh"
    # SUBSTITUTION, AND THEN A CHECK THAT IT HAPPENED -- the same shape and
    # the same reason as leg_check_remote_body: a `sed` that missed would
    # leave this guard sleeping for the literal string @SECS@, which is to
    # say not sleeping and not guarding.
    if grep -q '@[A-Z][A-Z0-9_]*@' "$_dmd/deadman.sh"; then
        echo "  UNSUBSTITUTED PLACEHOLDER in the dead-man:"
        grep -n '@[A-Z][A-Z0-9_]*@' "$_dmd/deadman.sh" | sed 's/^/    /'
        return 1
    fi
    sh -n "$_dmd/deadman.sh" || { echo "  the dead-man script is not valid sh"; return 1; }
    chmod 700 "$_dmd/deadman.sh"
    return 0
}

leg_arm_deadman() {
    DEADMAN_DIR="${TMPDIR:-/tmp}/mojolearn-gemm-deadman-$$"
    _secs=$(( READY_TIMEOUT + MINUTES * 60 + 300 ))
    if leg_write_deadman "$DEADMAN_DIR" "$_secs" "$POD_NAME" > "$OUT/deadman_build.log" 2>&1; then
        :
    else
        sed 's/^/    /' "$OUT/deadman_build.log"
        leg_die "THE DEAD-MAN DID NOT BUILD, so nothing is created.
  It is the only thing that ends this pod if this process is killed between
  the create call and the arm, and a leg that rents without it is renting
  without the guarantee this file exists to make."
    fi
    # `trap "" HUP INT` then `exec`: see the block above. TERM stays
    # deliverable so leg_cancel_deadman can still cancel it.
    nohup sh -c 'trap "" HUP INT; exec sh "$0"' "$DEADMAN_DIR/deadman.sh" \
        > /dev/null 2>&1 < /dev/null &
    DEADMAN_PID=$!
    # READ IT BACK. `nohup ... &` succeeding and a process existing are two
    # claims, and every other gate in this file checks the second one. A
    # dead-man that never started, with this script believing it did, is the
    # `arm` failure mode tools/runpod_guard.sh refuses by name.
    sleep 1
    if kill -0 "$DEADMAN_PID" 2>/dev/null; then
        echo "$DEADMAN_DIR" > "$OUT/deadman_dir.txt"
        leg_say "dead-man ARMED before the create: pid $DEADMAN_PID, fires in ${_secs}s, keyed by name $POD_NAME"
        leg_say "  cancel by hand only after the pod is confirmed gone:  kill $DEADMAN_PID; rm -rf $DEADMAN_DIR"
    else
        rm -rf "$DEADMAN_DIR"
        DEADMAN_PID=""; DEADMAN_DIR=""
        leg_die "THE DEAD-MAN DID NOT START. Nothing was created.
  Renting now would put a box up with no guard covering the window before
  the on-pod watchdog exists, which is the one window nothing else covers."
    fi
}

# Every line below runs from the EXIT trap, so shellcheck calls it dead.
# shellcheck disable=SC2317
leg_cancel_deadman() {
    [ -n "$DEADMAN_PID" ] || return 0
    # KILL THE WRAPPER AND ITS `sleep` CHILD. Killing only the wrapper leaves
    # an orphan `sleep` -- harmless, since the DELETE after it dies with the
    # wrapper -- but tools/e2_remote_leg.sh found seven of them after one day
    # and they are indistinguishable at a glance from a live guard.
    pkill -P "$DEADMAN_PID" 2>/dev/null || true
    if kill "$DEADMAN_PID" 2>/dev/null; then
        echo "  dead-man cancelled (pid $DEADMAN_PID)"
    fi
    [ -n "$DEADMAN_DIR" ] && rm -rf "$DEADMAN_DIR"
    DEADMAN_PID=""; DEADMAN_DIR=""
    return 0
}

# ---------------------------------------------------------------------------
# the paid steps
# ---------------------------------------------------------------------------

leg_preflight() {
    # THIS MACHINE'S UPLINK IS PART OF THE RENTAL (DEVIATION 2292). Every
    # later step -- polling, fetching, and the terminate that stops the bill
    # -- runs over it, so a link that is already flapping is a reason not to
    # create anything.
    echo "  pre-flight: this machine's uplink"
    if leg_uplink_stable; then
        echo "    uplink up on all three probes"
    else
        leg_die "REFUSING to rent: this machine could not reach ANY neutral
  host. Nothing was created, so nothing is billing. The box is not the
  problem here and neither is the vendor API; fix this desk's network and
  run the leg again."
    fi
    # Two GETs, both free, both preventing an orphan rather than cleaning one
    # up. Re-running a leg that failed late is the ordinary way to end up
    # paying for two boxes.
    echo "  pre-flight: existing leases on this machine"
    tools/runpod_guard.sh list 2>&1 | sed 's/^/    /' || true
    _live=$(tools/runpod_guard.sh list 2>/dev/null | grep -c 'min left' || true)
    if [ "${_live:-0}" -gt 0 ] && [ "${LEG_ALLOW_CONCURRENT:-0}" = "1" ]; then
        # DEVIATION 2210 (carried over from the grid branch): --allow-concurrent covers
        # recorded leases as well as pods; each leg terminates by its own pod id
        # and arms its own dead-man, and the caller owns confirming every lease
        # is gone.
        echo "    CONCURRENT: $_live unexpired lease(s) recorded; --allow-concurrent was passed."
    elif [ "${_live:-0}" -gt 0 ]; then
        leg_die "REFUSING to rent: $_live unexpired lease(s) are recorded above.
  Another leg is running, or one ended without terminating its box. Deal
  with that first -- 'tools/gemm_remote_leg.sh reap' terminates and VERIFIES.
  Renting a second box beside an orphan is how a one-hour cap becomes two."
    fi
    echo "  pre-flight: pods already up on this account"
    rp_call GET "$RP_PODS_PATH"
    case "$RP_CODE" in
        2*) : ;;
        *) leg_die "pre-flight pod listing returned HTTP $RP_CODE. If the API
  is not answering, this leg cannot terminate what it creates, so it does
  not create anything." ;;
    esac
    _mine=$(rp_json "','.join([str(p.get('id','')) for p in (d.get('items') or d.get('pods') or d.get('data') or []) if str(p.get('name','')).startswith('mojolearn-gemm-')])")
    if [ -n "$_mine" ]; then
        if [ "$LEG_ALLOW_CONCURRENT" = "1" ]; then
            echo "    CONCURRENT: pod(s) already up and NOT reaped: $_mine"
            echo "    --allow-concurrent was passed. This leg creates its own"
            echo "    pod, terminates BY ITS OWN POD ID, and arms a dead-man"
            echo "    keyed to its own name, so it will not touch those. YOU"
            echo "    are now responsible for confirming ALL of them are gone:"
            echo "      tools/gemm_remote_leg.sh reap <pod-id>"
        else
            leg_die "REFUSING to rent: this lane already has pod(s) up: $_mine
  Terminate them first:  tools/gemm_remote_leg.sh reap <pod-id>
  Or pass --allow-concurrent if those are legs you started on purpose."
        fi
    fi
    echo "    none named mojolearn-gemm-*"
}

# Render structured API fields without interpreting image names or bootstrap
# text as shell code. Plain ROCm images need their own SSH entrypoint;
# RunPod templates retain their existing startup command.
leg_write_create_request() {
    # MOJOLEARN_GEMM_LEG_GPU_COUNT (default 1): GPUs on the pod. 2 is the
    # two-device leg of the multi-GPU drivers (2026-09-14, par-* lanes with
    # MOJOLEARN_PAR_DEVICES=0,1); 4 is the stock fallback of a prebuild
    # (tools/prebuild_changed.py --rent walks tools/runpod_nvidia_sm89.env,
    # the counts tools/nvidia_central.sh walks: 4x sm_89 had stock when 1x
    # had none for 2 h, 2026-11-05). Anything else is refused so a typo
    # cannot rent eight.
    case "${MOJOLEARN_GEMM_LEG_GPU_COUNT:-1}" in 1|2|4) ;; *) leg_die "MOJOLEARN_GEMM_LEG_GPU_COUNT must be 1, 2 or 4 (got '${MOJOLEARN_GEMM_LEG_GPU_COUNT}')" ;; esac
    python3 - "$1" "$POD_NAME" "$IMAGE" "$GPU_ID" "$CUDA_VERSIONS" \
        "$VENDOR" "$REPO/tools/runpod_ssh_bootstrap.sh" "${MOJOLEARN_GEMM_LEG_GPU_COUNT:-1}" <<'PY_CREATE_REQUEST'
import json
from pathlib import Path
import sys

output, name, image, gpu, cuda, vendor, bootstrap, gpu_count = sys.argv[1:]
request = {
    "name": name, "imageName": image, "gpuTypeIds": [gpu], "gpuCount": int(gpu_count),
    "cloudType": "SECURE", "containerDiskInGb": 60, "volumeInGb": 0,
    "ports": ["22/tcp"], "supportPublicIp": True, "interruptible": False,
}
if cuda:
    versions = json.loads("[" + cuda + "]")
    if not versions or not all(isinstance(version, str) for version in versions):
        raise ValueError("allowed CUDA versions must be nonempty strings")
    request["allowedCudaVersions"] = versions
if vendor == "amd" and (image.startswith("rocm/dev-") or image.startswith("rocm/pytorch:") or image.startswith("rocm/pytorch@")):
    request["dockerEntrypoint"] = ["/bin/bash", "-lc"]
    request["dockerStartCmd"] = [Path(bootstrap).read_text()]
Path(output).write_text(json.dumps(request, indent=2) + "\n")
PY_CREATE_REQUEST
}

# A SEGMENT LEASE IS BOUND TO A DOLLAR FIGURE AT THE POD'S OWN PRICE. The
# create response (or a GET of the pod) carries costPerHr; a lease whose
# worst case exceeds --dollar-cap is refused here, and the EXIT trap
# terminates the pod, before the guard is armed and before any work.
leg_segment_price_check() {
    [ -n "$SEGMENT_LEASE" ] || return 0
    COST_PER_HR=$(rp_json "d.get('costPerHr') or (d.get('pod') or {}).get('costPerHr') or ''")
    if [ -z "$COST_PER_HR" ]; then
        rp_call GET "$RP_PODS_PATH/$POD_ID"
        COST_PER_HR=$(rp_json "d.get('costPerHr') or (d.get('pod') or {}).get('costPerHr') or ''")
    fi
    [ -n "$COST_PER_HR" ] || leg_die "segment lease: the API did not report costPerHr for $POD_ID; a lease of $MINUTES minutes cannot be priced, so it is refused and the pod is terminated."
    MAX_COST=$("$PY" -c "import sys; print('%.2f' % (float(sys.argv[1]) * int(sys.argv[2]) / 60.0))" "$COST_PER_HR" "$MINUTES")
    _over=$("$PY" -c "import sys; print(1 if float(sys.argv[1]) > float(sys.argv[2]) else 0)" "$MAX_COST" "$DOLLAR_CAP")
    if [ "$_over" = 1 ]; then
        leg_die "segment lease REFUSED: $MINUTES minutes at \$$COST_PER_HR/h is up to \$$MAX_COST, above the --dollar-cap of \$$DOLLAR_CAP. The pod is terminated."
    fi
    leg_say "segment lease: $MINUTES minutes at \$$COST_PER_HR/h is at most \$$MAX_COST, under the cap of \$$DOLLAR_CAP"
    {
        echo "segment_lease=$MINUTES"
        echo "dollar_cap=$DOLLAR_CAP"
        echo "cost_per_hr=$COST_PER_HR"
        echo "max_cost=$MAX_COST"
    } >> "$OUT/leg.txt"
}

leg_create_pod() {
    # THE INTERLOCK. The dry run spawns children of this script to exercise
    # its refusal paths; not one of them may reach a paid call even if the
    # environment around them is fully credentialed.
    if [ "${MOJOLEARN_GEMM_LEG_REHEARSAL:-}" = "1" ]; then
        leg_die "INTERLOCK: a rehearsal child reached leg_create_pod. Nothing was created. This is the interlock working; if you meant to rent, run the leg directly rather than from inside a dry run."
    fi
    # A failed create adopts by name. Second-resolution names can collide
    # between simultaneous corpus legs and adopt the OTHER leg's pod.
    POD_NAME="mojolearn-gemm-${VENDOR}-${STAMP}-$$"
    # THE DEAD-MAN IS ARMED HERE: after the interlock (so no rehearsal child
    # can reach it) and BEFORE the POST that starts the bill. Arming it after
    # the create would leave uncovered the one instant it exists for -- the
    # create that succeeds and is never parsed.
    leg_arm_deadman
    # An empty CUDA allow-list omits the constraint for AMD hosts.
    leg_write_create_request "$TMPD/create.json" || \
        leg_die "could not serialize the pod create request"
    cp "$TMPD/create.json" "$OUT/create_request.json"
    leg_say "creating $POD_NAME ($GPU_ID, $IMAGE)"
    leg_say "  THE BILL STARTS HERE and the box is NOT YET ARMED."
    rp_call POST "$RP_PODS_PATH" "$TMPD/create.json"
    cp "$RP_BODY" "$OUT/create_response.json" 2>/dev/null || true
    POD_ID=$(rp_json "d.get('id') or (d.get('pod') or {}).get('id') or ''")
    if [ -z "$POD_ID" ]; then
        # AN UNPARSED CREATE IS THE WORST CASE IN THIS FILE: a pod may exist,
        # be billing, and have no id here to terminate it with. So look for
        # it by name and ADOPT it, which puts it back under the EXIT trap.
        echo "  create returned HTTP $RP_CODE and no id this script could parse."
        echo "  A pod may nonetheless exist. Looking for it by name ..."
        rp_call GET "$RP_PODS_PATH"
        POD_ID=$(rp_json "([str(p.get('id','')) for p in (d.get('items') or d.get('pods') or d.get('data') or []) if p.get('name')=='$POD_NAME'] or [''])[0]")
        if [ -n "$POD_ID" ]; then
            [ -n "$DEADMAN_DIR" ] && printf '%s\n' "$POD_ID" > "$DEADMAN_DIR/pod_id.txt"
            echo "  ADOPTED $POD_ID by name. The teardown trap now owns it."
            leg_die "create response was unparseable but a pod exists; terminating it and stopping. Fix the create parsing before the next paid run: see $OUT/create_response.json"
        fi
        leg_die "create FAILED (HTTP $RP_CODE) and no pod named $POD_NAME exists.
  Body: $OUT/create_response.json
  CHECK THE CONSOLE ANYWAY -- https://console.runpod.io/pods -- because
  'no pod in the listing' and 'no pod' are the same sentence only if the
  listing was complete."
    fi
    leg_say "pod $POD_ID created"
    echo "$POD_ID" > "$OUT/pod_id.txt"
    leg_segment_price_check
    # HAND THE ID TO THE DEAD-MAN. Without it the dead-man falls back to a
    # by-name listing, which needs the API to answer at the moment it fires;
    # an id it already holds needs nothing but the DELETE.
    [ -n "$DEADMAN_DIR" ] && printf '%s\n' "$POD_ID" > "$DEADMAN_DIR/pod_id.txt"
}

leg_wait_ready() {
    # THE UNARMED BILLING WINDOW, bounded in code. Every second in here is
    # paid for and unguarded, so it ends on a timer rather than on patience.
    if [ -n "$SSH_TARGET" ]; then
        # The operator supplied a target. That is the escape hatch for the
        # day RunPod's port reporting does not match what is parsed below;
        # it skips discovery and goes straight to probing.
        leg_say "using the supplied ssh target: $SSH_TARGET"
    fi
    _deadline=$(( $(date -u +%s) + READY_TIMEOUT ))
    while [ "$(date -u +%s)" -lt "$_deadline" ]; do
        if [ -z "$SSH_TARGET" ]; then
            rp_call GET "$RP_PODS_PATH/$POD_ID"
        fi
        _ip=$(rp_json "d.get('publicIp') or (d.get('pod') or {}).get('publicIp') or ''")
        # DEVIATION 971: portMappings has TWO SHAPES and this read knew one.
        #
        # api.runpod.io/v2 returns a LIST of {privatePort, publicPort} dicts.
        # rest.runpod.io/v1 returns a DICT, {"22": 28885}. Iterating a dict
        # yields its KEYS, which are strings, so `m.get(...)` raised, rp_json
        # swallowed it by design, and _port came back EMPTY. The leg then had
        # no ssh target, waited out its full 600s READY TIMEOUT and terminated
        # a perfectly healthy box. Measured 2026-08-24 on pod qh9dudcqznnuua:
        # ssh -p 28885 root@213.181.111.2 answered SSH-OK and nvidia-smi named
        # the 4090 from a plain shell, while the leg saw nothing.
        #
        # The v1 POST body schema is the one this script already sends (the
        # /v1/openapi.json spec lists gpuTypeIds, imageName, cloudType,
        # containerDiskInGb, volumeInGb, gpuCount and interruptible, and the
        # v2 POST rejects every one of them), so v1 is where this leg belongs
        # and this read has to speak v1's shape.
        # TWO EXPRESSIONS, TRIED IN ORDER, AND NEITHER MAY USE A BUILTIN.
        # rp_json evals in a sandbox whose globals are exactly
        # {"__builtins__": {"str": str}}, so `isinstance` is a NameError, the
        # bare `except` swallows it BY DESIGN, and the caller sees "". That is
        # how the first attempt at this fix failed: it read correctly in a
        # plain python3 and returned empty inside the leg, which is the worst
        # possible combination for diagnosing it.
        #
        # So the shapes are separated instead of branched. The DICT form's
        # `.get` raises on a list and the LIST form's `m.get` raises on a
        # dict's string keys, so each is self-selecting and the wrong one
        # simply yields "".
        _port=$(rp_json "str((d.get('portMappings') or {}).get('22') or (d.get('portMappings') or {}).get(22) or '')")
        [ -n "$_port" ] || _port=$(rp_json "([str(m.get('publicPort','')) for m in (d.get('portMappings') or (d.get('runtime') or {}).get('ports') or []) if str(m.get('privatePort',''))=='22'] or [''])[0]")
        if [ -n "$SSH_TARGET" ] || { [ -n "$_ip" ] && [ -n "$_port" ]; }; then
            [ -n "$SSH_TARGET" ] || SSH_TARGET="-p $_port root@$_ip"
            leg_say "ssh target: $SSH_TARGET"
            _i=1
            while [ "$_i" -le 20 ]; do
                # shellcheck disable=SC2086
                if ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 \
                       -o BatchMode=yes $SSH_TARGET 'echo SSH-OK' 2>/dev/null \
                       | grep -q SSH-OK; then
                    leg_say "ssh up after $_i attempt(s)"
                    return 0
                fi
                sleep 10
                _i=$((_i + 1))
            done
            leg_die "the pod exposed ssh but never answered it. Terminating."
        fi
        sleep 10
    done
    leg_die "READY TIMEOUT: $READY_TIMEOUT seconds without an ssh endpoint.
  The box has been billing and unarmed for all of it, which is exactly the
  window this timeout exists to close. Terminating."
}

leg_ssh() {
    # shellcheck disable=SC2086
    ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 \
        -o ServerAliveInterval=30 -o BatchMode=yes $SSH_TARGET "$@"
}

leg_arm() {
    leg_say "ARMING THE LEASE BEFORE ANY WORK ($MINUTES minutes)"
    _armlog="$OUT/arm.log"
    # See leg_local_card: the status of `cmd | sed` is SED's. Here that would
    # read a REFUSAL as a successful arm and start work on an unguarded box.
    if tools/runpod_guard.sh arm "$POD_ID" "$SSH_TARGET" "$MINUTES" \
            > "$_armlog" 2>&1; then
        sed 's/^/    /' "$_armlog"
    else
        sed 's/^/    /' "$_armlog"
        leg_die "ARM REFUSED. The box is not used -- it is terminated.
  A box that cannot be armed is an orphan that has not happened yet
  (archive/plans/IDENTICAL_GEMM_PLAN.md, RENTING rule 1)."
    fi
    # READ IT BACK. `arm` succeeding and a lease existing are two claims, and
    # every other gate in this repository checks the second one rather than
    # the first. A lease file the guard did not write is a box `check`,
    # `list` and `reap` cannot see.
    if tools/runpod_guard.sh check "$POD_ID" > "$OUT/lease.txt" 2>&1; then
        sed 's/^/    /' "$OUT/lease.txt"
        ARMED=1
        return 0
    fi
    sed 's/^/    /' "$OUT/lease.txt"
    leg_die "ARM CLAIMED SUCCESS AND LEFT NO READABLE LEASE. Treating that as
  a refusal and terminating: a lease file that cannot be read is a lease
  nobody can check, and the next person reads it and believes it."
}

leg_key_to_pod() {
    # THE KEY REACHES THE POD ON STDIN, INTO A 0600 FILE. Never in an argv on
    # either side. It is there so the operator can self-terminate from the
    # box and so the ps check below has a pattern FILE to search with.
    printf '%s' "$RUNPOD_API_KEY" | leg_ssh 'umask 077; cat > /root/.mojolearn-rp.key; chmod 600 /root/.mojolearn-rp.key; ls -l /root/.mojolearn-rp.key'
}

leg_check_key_not_in_ps() {
    # VERIFY THE CLAIM, DO NOT ASSERT IT. `grep -F -f <keyfile>` takes the
    # pattern from a FILE, so the check does not itself put the key into an
    # argv. A previous version of the guard leaked a key into `ps` while
    # carrying a comment in the same edit claiming it did not.
    leg_ssh 'ps -eo args= > /tmp/mojolearn-ps.txt 2>/dev/null || ps ax > /tmp/mojolearn-ps.txt;
             if grep -q -F -f /root/.mojolearn-rp.key /tmp/mojolearn-ps.txt; then
                 echo KEY_VISIBLE_IN_PS;
                 grep -c -F -f /root/.mojolearn-rp.key /tmp/mojolearn-ps.txt;
             else
                 echo KEY_NOT_IN_PS;
             fi;
             rm -f /tmp/mojolearn-ps.txt' > "$OUT/key_in_ps.txt" 2>&1 || true
    sed 's/^/    /' "$OUT/key_in_ps.txt"
    if grep -q KEY_VISIBLE_IN_PS "$OUT/key_in_ps.txt"; then
        echo "    THE KEY IS VISIBLE IN THE POD'S PROCESS LIST. Anything with"
        echo "    a shell on this box can read it. Rotate the key after this"
        echo "    leg and fix the leak before the next one."
        return 1
    fi
    return 0
}

leg_build_remote_body() {
    _body="$OUT/remote_body.sh"
    if [ "$PAYLOAD" = "speed" ]; then
        leg_body_speed > "$_body"
    elif [ "$PAYLOAD" = "phase8" ]; then
        leg_body_phase8 > "$_body"
    elif [ "$PAYLOAD" = "mamba" ]; then
        leg_body_mamba > "$_body"
    else
        leg_body_gemm > "$_body"
    fi
    leg_check_remote_body
}

leg_body_mamba() {
    cat <<'REMOTE_BODY_MAMBA'
#!/bin/sh
# Generated by tools/gemm_remote_leg.sh (--payload mamba). RUNS ON THE POD.
set -u
campaign_started=$(date +%s)
ROOT=/root/mojolearn
OUT=/root/gemm_leg_out
mkdir -p "$OUT"
cd "$ROOT" || exit 9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
# DEVIATION 2501: campaign 7 (the release build) gets 2 x MOJOLEARN_BUILD_JOBS
# cores for its parallel extension builds; every other campaign stays on two.
# 0 (MOJOLEARN_BUILD_JOBS=auto) keeps every permitted core: the release build
# sizes itself from them and narrows its own affinity.
cores=$(python3 -c 'import os, sys; n = int(sys.argv[1]); a = sorted(os.sched_getaffinity(0)); print(",".join(map(str, a[:n] if n else a)))' '@BUILDCORES@')
taskset -pc "$cores" $$ > "$OUT/cpu-affinity.log" 2>&1 || exit 9
{
  echo "vendor=@VENDOR@"
  echo "payload=mamba"
  echo "knn_layout_only=@KNNLAYOUTONLY@"
  echo "nvidia_campaign=@NVIDIACAMPAIGN@"
  echo "commit=@COMMIT@"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/leg.txt"
if [ "@NVIDIACAMPAIGN@" = 4 ] || [ "@NVIDIACAMPAIGN@" = 5 ] || [ "@NVIDIACAMPAIGN@" = 6 ]; then
    # Keep the qualified vendor settings. CUDA pool-only overrides refused
    # small allocations in two retained attempts; its baseline used defaults.
    # HIP's default pool exceeded the external guard; its 1 GiB override passed.
    if [ "@VENDOR@" = amd ]; then
        export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824
        export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY=true
        export MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_CHUNK_PERCENT=100
        printf '%s\n' 'device_memory_pool_bytes=1073741824' 'device_memory_pool_only=true' \
            'device_memory_pool_chunk_percent=100' >> "$OUT/leg.txt"
    else
        unset MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_ONLY MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_CHUNK_PERCENT
        printf '%s\n' 'device_memory_pool=qualified NVIDIA runtime defaults; external guard retained' >> "$OUT/leg.txt"
    fi
    python3 tools/training_validation_admit.py --inventory-root "$ROOT" \
        > "$OUT/source_inventory.json" || exit 9
fi
uname -a > "$OUT/uname.txt" 2>&1
@SMI@ > "$OUT/gpu.txt" 2>&1 || echo "no vendor smi tool answered" >> "$OUT/gpu.txt"
{ find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs shasum -a 256 2>/dev/null || \
  find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs sha256sum ; } \
  | { shasum -a 256 2>/dev/null || sha256sum ; } \
  | awk '{print $1}' > "$OUT/source_sha256.txt"
if [ ! -x "$HOME/.pixi/bin/pixi" ] && ! command -v pixi >/dev/null 2>&1; then
  if [ "@NVIDIACAMPAIGN@" != 0 ] || [ "@KNNLAYOUTONLY@" = 1 ]; then
    # DEVIATION 2269: 30 s was not enough for the pod to fetch the pixi tarball
    # from GitHub on 2026-09-08 (two release builds died at bootstrap, exit 127);
    # the unbounded installer the speed legs use never failed. 300 s per try.
    #
    # 2026-09-12: a byte LM lease died the same way a third time, and the log
    # says exactly where. The installer printed its banner and its download URL
    # and nothing else, and no binary existed afterward, so the flaky step is
    # the tarball fetch and one retry is not enough. Three tries now, each
    # logged, and the loop stops on THE BINARY BEING THERE rather than on the
    # installer's exit status, which today was not the thing that was wrong.
    # The campaign's own bootstrap check still refuses the run if all three
    # fail, so this only widens the window, it does not soften a refusal.
    for _pixi_try in 1 2 3; do
      [ -x "$HOME/.pixi/bin/pixi" ] && break
      printf '=== pixi install attempt %s of 3 ===\n' "$_pixi_try" >> "$OUT/pixi_install.log"
      timeout -k 10 400 sh -c 'curl -fsSL --max-time 300 https://pixi.sh/install.sh | sh' >> "$OUT/pixi_install.log" 2>&1
      [ -x "$HOME/.pixi/bin/pixi" ] && break
      printf '=== attempt %s left no binary at %s ===\n' "$_pixi_try" "$HOME/.pixi/bin/pixi" >> "$OUT/pixi_install.log"
      sleep 10
    done
  else
    curl -fsSL https://pixi.sh/install.sh | sh > "$OUT/pixi_install.log" 2>&1
  fi
fi
PATH="$HOME/.pixi/bin:$PATH"
export PATH
if [ "@NVIDIACAMPAIGN@" != 0 ] || [ "@KNNLAYOUTONLY@" = 1 ]; then
    if [ "@NVIDIACAMPAIGN@" = 5 ] || [ "@NVIDIACAMPAIGN@" = 7 ]; then
        # Profile 5 must install the frozen lock under the same vendor/RSS
        # supervision as the campaign. Never proceed after bootstrap failure.
        case "@VENDOR@" in
            nvidia) pixi_guard=tools/nvidia_serial_guard.py ;;
            amd) pixi_guard=tools/amd_serial_guard.py ;;
            *) exit 9 ;;
        esac
        pixi_rc=124
        pixi_environment=
        if [ "@NVIDIACAMPAIGN@" = 7 ]; then pixi_environment='--environment default'; fi
        pixi_seconds=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
        if [ "$pixi_seconds" -gt 600 ]; then pixi_seconds=600; fi
        if [ "$pixi_seconds" -ge 15 ]; then
            python3 "$pixi_guard" --seconds "$pixi_seconds" --rss-gib 12 -- \
                pixi install --locked $pixi_environment > "$OUT/pixi_env.log" 2>&1
            pixi_rc=$?
        fi
        if [ "$pixi_rc" -ne 0 ]; then
            echo "pixi_install_exit=$pixi_rc" >> "$OUT/leg.txt"
            if [ "@NVIDIACAMPAIGN@" = 7 ]; then
                echo 'release_build_status=NOT_STARTED_BOOTSTRAP_FAILED' >> "$OUT/leg.txt"
            else
                echo 'byte_lm_validation_status=NOT_STARTED_BOOTSTRAP_FAILED' >> "$OUT/leg.txt"
            fi
            : > /root/gemm_leg.done
            echo REMOTE_BODY_DONE
            exit "$pixi_rc"
        fi
    elif [ "@NVIDIACAMPAIGN@" = 6 ]; then
        timeout -k 10 600 pixi install --locked > "$OUT/pixi_env.log" 2>&1 || exit 9
    else
        timeout -k 10 600 pixi install > "$OUT/pixi_env.log" 2>&1
    fi
else
pixi install > "$OUT/pixi_env.log" 2>&1
fi
echo "pixi_install_exit=$?" >> "$OUT/leg.txt"
if [ "@NVIDIACAMPAIGN@" = 7 ]; then
    release_rc=124
    if ! command -v objdump >/dev/null 2>&1; then
        echo 'release_build_status=NOT_STARTED_MISSING_OBJDUMP' >> "$OUT/leg.txt"
        echo 'release_build_exit=9' >> "$OUT/leg.txt"
        : > /root/gemm_leg.done
        echo REMOTE_BODY_DONE
        exit 9
    fi
    release_system_python=$(command -v python3)
    cat > "$OUT/release-tools-setup.sh" <<'RELEASE_TOOLS_SETUP'
#!/bin/sh
set -eu
system_python=$1
destination=$2
if command -v patchelf >/dev/null 2>&1; then
    tool_source=preexisting
else
    tool_source=pinned-private-venv
    test ! -e "$destination/tools-venv" && test ! -L "$destination/tools-venv"
    "$system_python" -m venv "$destination/tools-venv"
    "$destination/tools-venv/bin/python" -m pip install --disable-pip-version-check \
        --only-binary=:all: --retries 1 --timeout 20 'patchelf==0.17.2.4'
    PATH="$destination/tools-venv/bin:$PATH"
    export PATH
fi
tool_path=$(command -v patchelf)
{
    printf 'source=%s\npath=%s\n' "$tool_source" "$tool_path"
    "$tool_path" --version
} > "$destination/release-tools-provenance.txt"
printf '%s\n' "$tool_path" > "$destination/release-patchelf-path.txt"
RELEASE_TOOLS_SETUP
    tools_seconds=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started - 20))
    if [ "$tools_seconds" -gt 120 ]; then tools_seconds=120; fi
    tools_rc=124
    printf 'guard=tools/nvidia_serial_guard.py\nseconds=%s\nrss_gib=12\npython=%s\nscript=%s\n' \
        "$tools_seconds" "$release_system_python" "$OUT/release-tools-setup.sh" > "$OUT/release-tools-setup-command.txt"
    if [ "$tools_seconds" -ge 15 ]; then
        "$release_system_python" tools/nvidia_serial_guard.py --seconds "$tools_seconds" --rss-gib 12 -- \
            sh "$OUT/release-tools-setup.sh" "$release_system_python" "$OUT" \
            > "$OUT/release-tools-setup.log" 2>&1
        tools_rc=$?
    fi
    echo "release_tools_setup_exit=$tools_rc" >> "$OUT/leg.txt"
    printf '%s\n' "$tools_rc" > "$OUT/release-tools-setup.exit_code"
    if [ "$tools_rc" -ne 0 ]; then
        echo 'release_build_status=NOT_STARTED_TOOLS_SETUP_FAILED' >> "$OUT/leg.txt"
        echo "release_build_exit=$tools_rc" >> "$OUT/leg.txt"
        : > /root/gemm_leg.done
        echo REMOTE_BODY_DONE
        exit "$tools_rc"
    fi
    if [ -x "$OUT/tools-venv/bin/patchelf" ]; then
        PATH="$OUT/tools-venv/bin:$PATH"
        export PATH
    fi
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -ge 150 ]; then
        release_seconds=$((work_remaining - 20))
        # 0.8.19: a release that rebuilds every binding cold ran past 2400 s (exit 124)
        # the cap is RUNPOD_RELEASE_BUILD_CAP in tools/release_limits.sh
        if [ "$release_seconds" -gt @RELEASEBUILDCAP@ ]; then release_seconds=@RELEASEBUILDCAP@; fi
        printf '%s\n' '@COMMIT@' > "$ROOT/commit.txt"
        if [ '@QUALIFY@' = 1 ]; then
            # DEVIATION 2298: 25 installed jobs from the wheel's own bytes on
            # THIS device. The driver refuses an architecture override and
            # records the device it actually found.
            MOJOLEARN_EXPECT_VENDOR=cuda \
              timeout -k 20 "$work_remaining" bash tools/release_installed_checks.sh \
                qualify-release-linux3 "/root/@QUALWHEEL@" '@QUALSHA@' cuda \
                "$OUT/release-build" /root/proofs '@GPUARCHS@' \
                > "$OUT/release-build-console.log" 2>&1
            release_rc=$?
        else
        MOJOLEARN_COMMIT='@COMMIT@' MOJOLEARN_PYTHON="$release_system_python" \
          MOJOLEARN_RELEASE_BUILD_SECONDS="$release_seconds" MOJOLEARN_BUILD_PIXI_ENV=default \
          MOJOLEARN_BUILD_JOBS='@BUILDJOBS@' \
          timeout -k 20 "$work_remaining" bash tools/release061_remote_build.sh \
            cuda '@GPUARCHS@' "$OUT/release-build" > "$OUT/release-build-console.log" 2>&1
        release_rc=$?
        fi
    fi
    echo "release_build_exit=$release_rc" >> "$OUT/leg.txt"
    # The box's build sizing (tools/build_sizing.py): jobs, RSS cap, cores, RAM.
    grep -E '^(build_jobs|build_cores|build_rss_gib|build_sizing|box_cores|box_mem_available_gib|build_per_job_gib)=' \
        "$OUT/release-build/campaign.txt" >> "$OUT/leg.txt" 2>/dev/null || true
    if [ '@QUALIFY@' = 1 ]; then
        echo 'scope=one actual CUDA architecture installed-wheel qualification; final combined admission still required' >> "$OUT/leg.txt"
    else
        echo 'scope=one actual CUDA architecture full46 build; no installed wheel qualification' >> "$OUT/leg.txt"
    fi
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$release_rc"
fi
# Reuse a root-pinned retained binding; no model or compiler build in profile 6.
if [ "@NVIDIACAMPAIGN@" = 6 ]; then
    compact_rc=124
    case "@VENDOR@" in nvidia) compact_vendor=cuda ;; amd) compact_vendor=hip ;; *) exit 9 ;; esac
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -ge 180 ]; then
        if [ "$work_remaining" -gt 2700 ]; then work_remaining=2700; fi
        MOJOLEARN_BYTE_LM_EXPECT_VENDOR="$compact_vendor" MOJOLEARN_GPU_ARCHS="@GPUARCHS@" \
        MOJOLEARN_BYTE_LM_RESUME_ACTION="@COMPACTACTION@" \
        MOJOLEARN_BYTE_LM_BASELINE_HANDOFF_SHA256="@BASEHANDOFFSHA@" \
        MOJOLEARN_BYTE_LM_FOREIGN_HANDOFF_SHA256="@FOREIGNHANDOFFSHA@" \
        MOJOLEARN_BYTE_LM_FOREIGN_SHA256="@FOREIGNCHECKPOINTSHA@" \
        MOJOLEARN_PYTHON="@BYTELMPYTHON@" MOJOLEARN_COMMIT="@COMMIT@" \
        timeout -k 20 "$work_remaining" bash tools/byte_lm_resume_transport_serial.sh \
            "$OUT/byte-lm-resume-setup" "$work_remaining" > "$OUT/byte-lm-resume-console.log" 2>&1
        compact_rc=$?
    fi
    echo "byte_lm_resume_exit=$compact_rc" >> "$OUT/leg.txt"
    echo "scope=compact diagnostic only; final root raw-file comparison mandatory" >> "$OUT/leg.txt"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$compact_rc"
fi
# The byte LM has a separate oracle-gated workload and explicit GPU target.
if [ "@NVIDIACAMPAIGN@" = 5 ]; then
    byte_rc=124
    case "@VENDOR@" in nvidia) byte_vendor=cuda ;; amd) byte_vendor=hip ;; *) exit 9 ;; esac
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -ge 60 ]; then
        if [ "$work_remaining" -gt 3000 ]; then work_remaining=3000; fi
        MOJOLEARN_BYTE_LM_VALIDATION_OUT="$OUT/byte-lm-validation" \
          MOJOLEARN_BYTE_LM_EXPECT_VENDOR="$byte_vendor" MOJOLEARN_COMMIT="@COMMIT@" \
          MOJOLEARN_GPU_ARCHS="@GPUARCHS@" MOJOLEARN_BYTE_LM_VALIDATION_SECONDS="$work_remaining" \
          MOJOLEARN_PYTHON="@BYTELMPYTHON@" MOJOLEARN_BYTE_LM_SHAPE="@BYTELMSHAPE@" \
          MOJOLEARN_BYTE_LM_SHAPE_ONLY="@BYTELMSHAPEONLY@" \
          timeout -k 10 "$work_remaining" bash tools/byte_lm_validation_serial.sh \
          > "$OUT/byte-lm-validation-console.log" 2>&1
        byte_rc=$?
    fi
    echo "byte_lm_validation_exit=$byte_rc" >> "$OUT/leg.txt"
    echo "gpu_archs=@GPUARCHS@" >> "$OUT/leg.txt"
    echo "scope=bounded @VENDOR@ byte LM validation; no cross-vendor or performance certificate" >> "$OUT/leg.txt"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$byte_rc"
fi
# Training integration is a distinct bounded qualification, with no Apple
# execution and no inherited Mamba/UMAP performance workload.
if [ "@NVIDIACAMPAIGN@" = 4 ]; then
    training_rc=124
    case "@VENDOR@" in nvidia) training_vendor=cuda ;; amd) training_vendor=hip ;; *) exit 9 ;; esac
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -ge 60 ]; then
        if [ "$work_remaining" -gt 3000 ]; then work_remaining=3000; fi
        MOJOLEARN_TRAIN_VALIDATION_OUT="$OUT/training-validation" \
          MOJOLEARN_TRAIN_EXPECT_VENDOR="$training_vendor" MOJOLEARN_COMMIT="@COMMIT@" \
          MOJOLEARN_TRAIN_VALIDATION_SECONDS="$work_remaining" \
          timeout -k 10 "$work_remaining" bash tools/training_validation_serial.sh \
          > "$OUT/training-validation-console.log" 2>&1
        training_rc=$?
    fi
    echo "training_validation_exit=$training_rc" >> "$OUT/leg.txt"
    echo "scope=bounded @VENDOR@ training integration and independent gradient checks; no cross-vendor or performance certificate" >> "$OUT/leg.txt"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$training_rc"
fi
# Targeted UMAP finish shares bootstrap and the remaining lease budget only.
# It exits before either the broader feature or sequence campaign starts.
if [ "@NVIDIACAMPAIGN@" = 3 ]; then
    umap_rc=124
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -gt 30 ]; then
        MOJOLEARN_CAMPAIGN_OUT="$OUT/umap-finish" MOJOLEARN_COMMIT="@COMMIT@" \
          MOJOLEARN_CAMPAIGN_SECONDS="$work_remaining" \
          timeout -k 10 "$work_remaining" bash tools/nvidia_umap_finish.sh \
          > "$OUT/umap-finish-console.log" 2>&1
        umap_rc=$?
    fi
    echo "umap_finish_exit=$umap_rc" >> "$OUT/leg.txt"
    echo "scope=UMAP targeted NVIDIA comparison and real-data quality; CPU umap-learn is quality-only; no full feature or cross-vendor certification" >> "$OUT/leg.txt"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$umap_rc"
fi
# Feature finish starts directly; do not spend its bounded lease on the
# older unrelated sequence campaign before the requested feature tests.
if [ "@NVIDIACAMPAIGN@" = 2 ]; then
    feature_rc=124
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if [ "$work_remaining" -gt 30 ]; then
        MOJOLEARN_CAMPAIGN_OUT="$OUT/feature-finish" MOJOLEARN_COMMIT="@COMMIT@" \
          MOJOLEARN_CAMPAIGN_SECONDS="$work_remaining" \
          timeout -k 10 "$work_remaining" bash tools/nvidia_feature_finish.sh \
          > "$OUT/feature-finish-console.log" 2>&1
        feature_rc=$?
    fi
    echo "feature_finish_exit=$feature_rc" >> "$OUT/leg.txt"
    echo "scope=feature-finish; see per-job results, not full backward certification" >> "$OUT/leg.txt"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$feature_rc"
fi
# Layout-only reuses transport/bootstrap, not the Mamba/UMAP workload.
if [ "@KNNLAYOUTONLY@" = 1 ]; then
    layout_rc=124
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + campaign_started))
    if ! command -v timeout >/dev/null 2>&1; then
        layout_rc=127
        echo "timeout is required" > "$OUT/layout-console.log"
    elif [ "$work_remaining" -gt 0 ]; then
        MOJOLEARN_LAYOUT_PRICE_OUT="$OUT/layout-price" \
          timeout -k 30 "$work_remaining" bash tools/knn_layout_dispatch_price.sh \
          > "$OUT/layout-console.log" 2>&1
        layout_rc=$?
    else
        echo "shared work deadline expired" > "$OUT/layout-console.log"
    fi
    echo "layout_exit=$layout_rc" >> "$OUT/leg.txt"
    echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/leg.txt"
    tail -40 "$OUT/layout-console.log"
    : > /root/gemm_leg.done
    echo REMOTE_BODY_DONE
    exit "$layout_rc"
fi
# Both witnesses share one work deadline, preserving the fetch reserve.
# Refuse without timeout instead of silently running an unbounded payload.
work_started=$(date +%s)
if [ "@NVIDIACAMPAIGN@" != 0 ]; then work_started=$campaign_started; fi
if ! command -v timeout >/dev/null 2>&1; then
    echo "umap_identity_exit=127" >> "$OUT/leg.txt"
    echo "timeout is required for the guarded payload" > "$OUT/mamba_cert_console.log"
    cert_rc=127
else
    timeout -k 30 180 pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -D MOJOLEARN_NUMERIC_IDENTICAL=1 \
      -I . umap/checks/identity_check.mojo > "$OUT/umap.identity.log" 2>&1
    echo "umap_identity_exit=$?" >> "$OUT/leg.txt"
    work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + work_started))
    if [ "$work_remaining" -gt 0 ]; then
        MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_MAMBA_CERT_OUT="$OUT/mamba-cert" \
          MOJOLEARN_MAMBA_CERT_VENDOR="@VENDOR@" \
          timeout -k 30 "$work_remaining" pixi run mamba-backward-cert-@VENDOR@ \
          > "$OUT/mamba_cert_console.log" 2>&1
        cert_rc=$?
    else
        echo "shared work deadline expired" > "$OUT/mamba_cert_console.log"
        cert_rc=124
    fi
fi
echo "mamba_cert_exit=$cert_rc" >> "$OUT/leg.txt"
work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + work_started))
followup_rc=124
if [ "$work_remaining" -gt 60 ]; then
  if [ "@NVIDIACAMPAIGN@" != 0 ]; then
    MOJOLEARN_CAMPAIGN_OUT="$OUT/campaign" MOJOLEARN_COMMIT="@COMMIT@" \
      MOJOLEARN_CAMPAIGN_SECONDS="$work_remaining" \
      timeout -k 30 "$work_remaining" bash tools/nvidia_campaign.sh \
      > "$OUT/campaign-console.log" 2>&1
    followup_rc=$?
  elif [ "@MAMBACERTONLY@" = 1 ]; then
    MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_MAMBA_CERT_VENDOR="@VENDOR@" \
      MOJOLEARN_MAMBA_CERT_PROFILE=long-sequence-v1 \
      MOJOLEARN_MAMBA_CERT_OUT="$OUT/followup/mamba-long-cert" \
      timeout -k 30 "$work_remaining" pixi run bash tools/mamba_backward_certify.sh \
      > "$OUT/followup-console.log" 2>&1
    followup_rc=$?
  else
    MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_FOLLOWUP_OUT="$OUT/followup" MOJOLEARN_MAMBA_CERT_VENDOR="@VENDOR@" \
      timeout -k 30 "$work_remaining" bash tools/umap_mamba_followup.sh \
      > "$OUT/followup-console.log" 2>&1
    followup_rc=$?
  fi
fi
echo "followup_exit=$followup_rc" >> "$OUT/leg.txt"
if [ "@CONTINUEDCERT@" = 1 ]; then
  work_remaining=$((@WORKTIMEOUT@ - $(date +%s) + work_started))
  continued_rc=124
  if [ "$work_remaining" -gt 60 ]; then
    MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_CONTINUED_OUT="$OUT/continued" \
      MOJOLEARN_CONTINUED_SECONDS="$work_remaining" \
      timeout -k 30 "$work_remaining" bash tools/continued_cert_checks.sh \
      > "$OUT/continued-console.log" 2>&1
    continued_rc=$?
  fi
  echo "continued_exit=$continued_rc" >> "$OUT/leg.txt"
fi
echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/leg.txt"
tail -40 "$OUT/mamba_cert_console.log"
: > /root/gemm_leg.done
echo REMOTE_BODY_DONE
REMOTE_BODY_MAMBA
}

leg_body_gemm() {
    cat <<'REMOTE_BODY'
#!/bin/sh
# Generated by tools/gemm_remote_leg.sh (DEVIATION 536). RUNS ON THE POD.
#
# DELIBERATELY `set -u` AND NOT `set -e`. A gate that goes red is a RESULT
# and its log has to come home; dying at the first non-zero would fetch an
# empty directory and lose the finding. Every step records its own exit code
# into leg.txt and the driving host reads them.
#
# POSIX sh only. RunPod's Ubuntu images link /bin/sh to dash, and `exec -a`
# being a bashism has already broken this repository's guard once.
set -u
ROOT=/root/mojolearn
OUT=/root/gemm_leg_out
mkdir -p "$OUT"
cd "$ROOT" || exit 9

{
  echo "vendor=@VENDOR@"
  echo "commit=@COMMIT@"
  echo "card_full=@CARDFULL@"
  echo "trace_dump=@DUMP@"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/leg.txt"

uname -a > "$OUT/uname.txt" 2>&1
@SMI@ > "$OUT/gpu.txt" 2>&1 || echo "no vendor smi tool answered" >> "$OUT/gpu.txt"

# THE SOURCE HASH, computed BEFORE pixi installs anything, with the same
# recipe the Mac used on the extracted archive. Two legs whose
# source_sha256 agree ran the same program whatever their .git says -- and
# this box has no .git at all, by design.
{ find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs shasum -a 256 2>/dev/null || \
  find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs sha256sum ; } \
  | { shasum -a 256 2>/dev/null || sha256sum ; } \
  | awk '{print $1}' > "$OUT/source_sha256.txt"

# A WHEEL LEG BUILDS NOTHING. MOJOLEARN_WHEEL_VERSION says the leg tests the
# published wheel, which the extra body pip-installs; the Mojo toolchain and
# the three source gates below cost about 12 minutes of a 60-minute lease and
# say nothing about a wheel. Measured 2026-09-20: a 7-minute `verify --par`
# body took a half-hour lease.
if [ -z "@WHEELVERSION@" ]; then
if [ ! -x "$HOME/.pixi/bin/pixi" ] && ! command -v pixi > /dev/null 2>&1; then
    curl -fsSL https://pixi.sh/install.sh | sh > "$OUT/pixi_install.log" 2>&1
fi
PATH="$HOME/.pixi/bin:$PATH"
export PATH
command -v pixi > "$OUT/pixi_which.txt" 2>&1 || echo "NO PIXI" >> "$OUT/pixi_which.txt"

pixi install > "$OUT/pixi_env.log" 2>&1
echo "pixi_install_exit=$?" >> "$OUT/leg.txt"
pixi run mojo --version > "$OUT/mojo_version.txt" 2>&1 || true

# GATE 1: the device kernel's own invariance gates, on this silicon.
# gemm/checks/gemm_device_check.mojo runs every gate and reports every
# verdict before it raises, so a red here names WHICH gate a defect reaches.
tools/with_identical_mode.sh pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . \
    gemm/checks/gemm_device_check.mojo > "$OUT/device_check.log" 2>&1
echo "device_check_exit=$?" >> "$OUT/leg.txt"

# GATE 2: the card. Same invocation shape as the Mac's, driven through
# tools/gemm_card.sh so the mode read-back and the skipped-shape accounting
# are the same code on both ends.
MOJOLEARN_GEMM_CARD_FULL="@CARDFULL@" MOJOLEARN_IDENTITY_TRACE_DUMP="@DUMP@" \
    sh tools/gemm_card.sh device "$OUT/@VENDOR@.card" > "$OUT/card_driver.log" 2>&1
echo "card_exit=$?" >> "$OUT/leg.txt"

# GATE 3, optional: the column sweep on this backend. Off by default -- the
# Mac already answers "does the COLUMN change the product" for free, and an
# hour of lease is better spent on the thing only this silicon can answer.
if [ "@SWEEP@" = "1" ]; then
    MOJOLEARN_GEMM_CARD_ARM=device MOJOLEARN_COLUMN_OUT="$OUT/colinv" \
        sh tools/gemm_column_invariance.sh > "$OUT/column_invariance.log" 2>&1
    echo "column_invariance_exit=$?" >> "$OUT/leg.txt"
fi
fi

# MOJOLEARN_GEMM_LEG_EXTRA: the lane's own work, after the gates, same box,
# same lease. Bounded by the leg's poll deadline, not by this file.
if [ -f /root/gemm_leg_extra.sh ]; then
    sh /root/gemm_leg_extra.sh > "$OUT/extra.log" 2>&1
    echo "extra_exit=$?" >> "$OUT/leg.txt"
fi

echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/leg.txt"
# THE COMPLETION SENTINEL, WRITTEN LAST (DEVIATION 863). The driving host no
# longer holds an ssh session open for the whole run; it starts this body
# detached and polls for this file. Nothing else on the box distinguishes
# "the payload finished" from "the ssh dropped and the payload was killed",
# and leg_check_remote_body refuses a body that stopped writing it.
: > /root/gemm_leg.done
echo REMOTE_BODY_DONE
REMOTE_BODY
}

leg_body_phase8() {
    cat <<'REMOTE_BODY_P8'
#!/bin/sh
# Generated by tools/gemm_remote_leg.sh (DEVIATION 536, --payload phase8).
# RUNS ON THE POD.
#
# IT RUNS tools/e1_bootstrap.sh AND REIMPLEMENTS NOT ONE LINE OF PHASE 8. A
# copy of that loop here would be a second list of lanes to keep in step with
# e1_bootstrap.sh and e3_round_judge.sh, and the cards the judge read would
# not have come from the program the judge is named after.
#
# DELIBERATELY `set -u` AND NOT `set -e`. A lane that goes red is a RESULT and
# its card and log have to come home; dying at the first non-zero would fetch
# an empty directory and lose the finding. e1_bootstrap.sh says the same
# thing in its own words at phase 8: "a lane that fails here is a FINDING,
# never an abort".
#
# POSIX sh, but it invokes `bash` for the bootstrap on purpose:
# tools/e1_bootstrap.sh line 26 uses process substitution and IS a bash
# script. (`sh -n` reports a false syntax error there for the same reason.)
set -u
ROOT=/root/mojolearn
OUT=/root/gemm_leg_out
mkdir -p "$OUT"
cd "$ROOT" || exit 9

{
  echo "vendor=@VENDOR@"
  echo "payload=phase8"
  echo "commit=@COMMIT@"
  echo "work_timeout=@WORKTIMEOUT@"
  echo "e1_phases=@E1PHASES@"
  echo "e1_lanes=@E1LANES@"
  echo "p9_bindings=@P9BINDINGS@"
  echo "p9_lanes=@P9LANES@"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/leg.txt"

uname -a > "$OUT/uname.txt" 2>&1
@SMI@ > "$OUT/gpu.txt" 2>&1 || echo "no vendor smi tool answered" >> "$OUT/gpu.txt"

# THE MAMBA GATE'S SHAPE STAYS TINY ON A RENTED BOX. mamba_check.mojo reads
# MOJOLEARN_MAMBA_CHECK_B / _L / _DM from the environment (defaults B=1, L=4,
# d_model=8) and every shape is another compile inside the lease. These are
# UNSET rather than assumed absent: a pod template carries an environment of
# its own, and a widened shape would be invisible here until the bill.
unset MOJOLEARN_MAMBA_CHECK_B MOJOLEARN_MAMBA_CHECK_L MOJOLEARN_MAMBA_CHECK_DM

# THE SOURCE HASH, computed BEFORE pixi installs anything, with the same
# recipe the Mac used on the extracted archive. This box has no .git by
# design, so this is the only comparison of what was shipped against what
# ran -- and it is why e1_bootstrap.sh's own provenance step, which is
# `git rev-parse HEAD | tee commit.txt`, writes an EMPTY commit.txt here. The
# driving host rewrites that file from the sha it PINNED after the fetch and
# leaves commit_provenance.txt beside it saying so.
{ find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs shasum -a 256 2>/dev/null || \
  find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs sha256sum ; } \
  | { shasum -a 256 2>/dev/null || sha256sum ; } \
  | awk '{print $1}' > "$OUT/source_sha256.txt"

if [ ! -x "$HOME/.pixi/bin/pixi" ] && ! command -v pixi > /dev/null 2>&1; then
    curl -fsSL https://pixi.sh/install.sh | sh > "$OUT/pixi_install.log" 2>&1
fi
PATH="$HOME/.pixi/bin:$PATH"
export PATH

# THE HOST DRIVER IS NOT THE IMAGE'S TO CHOOSE, AND IT COST A WHOLE LEG.
# 2026-08-29: every lane and every tier on a rented RTX 4090 refused at the
# FIRST kernel launch with
#     Your current NVIDIA GPU driver version is not supported.
#     Required: driver version >= 580 (CUDA >= 13.0)
#     Detected: 570.195.03 (CUDA 12.8)
# The image pins CUDA; the DRIVER belongs to whichever host RunPod scheduled,
# so this can strike any NVIDIA leg at any time and is NOT fixed by pinning a
# different image. Thirty binaries built and not one kernel ran.
#
# MAX names the escape itself: point MODULAR_NVPTX_COMPILER_PATH at a system
# `ptxas` and it stops requiring the newer driver's embedded compiler. A CUDA
# devel image ships one. Exported ONLY when a ptxas is actually found and the
# variable is not already set, and LOGGED either way -- a silent fallback is
# how "it ran" and "it ran as intended" come apart.
# ONLY WHEN THE DRIVER NEEDS IT (2026-08-29). This exported the escape
# whenever a ptxas existed, so a driver-580 host that MAX supports natively
# was still compiled through the image's CUDA 12.4 ptxas, and the isolation
# forest kernel hung under that ptxas on three RTX 4090 hosts in a row while
# the one native H100 run (2026-08-28) passed. Below 580 the escape is the
# only way to run at all; at or above it, MAX's own compiler is the one the
# passing column used.
_drv_major="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)"
echo "host driver major: ${_drv_major:-unknown} (escape needed below 580)"
if [ -z "${MODULAR_NVPTX_COMPILER_PATH:-}" ] && [ "${_drv_major:-0}" -lt 580 ]; then
    for _px in /usr/local/cuda/bin/ptxas /usr/bin/ptxas \
               /usr/local/cuda-12.4/bin/ptxas /opt/cuda/bin/ptxas; do
        if [ -x "$_px" ]; then
            MODULAR_NVPTX_COMPILER_PATH="$_px"
            export MODULAR_NVPTX_COMPILER_PATH
            break
        fi
    done
fi
MOJOLEARN_P9_BINDINGS="@P9BINDINGS@"
export MOJOLEARN_P9_BINDINGS
MOJOLEARN_P9_LANES="@P9LANES@"
export MOJOLEARN_P9_LANES
MOJOLEARN_P9_TIERS="@P9TIERS@"
[ -n "$MOJOLEARN_P9_TIERS" ] && export MOJOLEARN_P9_TIERS || unset MOJOLEARN_P9_TIERS
MOJOLEARN_P9_BREAK="@P9BREAK@"
export MOJOLEARN_P9_BREAK
MOJOLEARN_P9_DIAG="@P9DIAG@"
[ -n "$MOJOLEARN_P9_DIAG" ] && export MOJOLEARN_P9_DIAG || unset MOJOLEARN_P9_DIAG
MOJOLEARN_P9_ONLY_DIAG="@P9ONLYDIAG@"
export MOJOLEARN_P9_ONLY_DIAG
MOJOLEARN_P9_DIAG_TIMEOUT="@P9DIAGTIMEOUT@"
export MOJOLEARN_P9_DIAG_TIMEOUT
MOJOLEARN_WHEEL_VERSION="@WHEELVERSION@"
[ -n "$MOJOLEARN_WHEEL_VERSION" ] && export MOJOLEARN_WHEEL_VERSION || unset MOJOLEARN_WHEEL_VERSION
MOJOLEARN_WHEEL_INDEX="@WHEELINDEX@"
export MOJOLEARN_WHEEL_INDEX
MOJOLEARN_GPU_ARCHS="@GPUARCHS@"
[ -n "$MOJOLEARN_GPU_ARCHS" ] && export MOJOLEARN_GPU_ARCHS || unset MOJOLEARN_GPU_ARCHS
{
    echo "p9_only_diag=$MOJOLEARN_P9_ONLY_DIAG"
    echo "p9_diag=${MOJOLEARN_P9_DIAG:-}"
    echo "p9_diag_timeout=$MOJOLEARN_P9_DIAG_TIMEOUT"
    echo "wheel_version=${MOJOLEARN_WHEEL_VERSION:-}"
    echo "wheel_index=$MOJOLEARN_WHEEL_INDEX"
    echo "gpu_archs=${MOJOLEARN_GPU_ARCHS:-none-build-box-device-only}"
} >> "$OUT/leg.txt"
MOJOLEARN_P9_VENDOR="nvidia-$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '-' | tr -d ',')"
export MOJOLEARN_P9_VENDOR

{
    echo "MODULAR_NVPTX_COMPILER_PATH=${MODULAR_NVPTX_COMPILER_PATH:-<none found>}"
    command -v nvidia-smi > /dev/null 2>&1 && \
        nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1
    command -v ptxas > /dev/null 2>&1 && ptxas --version 2>&1 | head -4
} > "$OUT/driver.txt" 2>&1
command -v pixi > "$OUT/pixi_which.txt" 2>&1 || echo "NO PIXI" >> "$OUT/pixi_which.txt"
command -v bash > "$OUT/bash_which.txt" 2>&1 || \
    echo "NO BASH ON THIS IMAGE -- tools/e1_bootstrap.sh cannot run" >> "$OUT/bash_which.txt"

# THE WORK IS BOUNDED IN CODE, exactly like the ready wait. The lease's
# watchdog is the backstop for a dead session, not a schedule: if it fires
# mid-bootstrap the box dies with every card still on it, because the fetch
# has not run yet. @WORKTIMEOUT@ seconds leaves the lease its reserve, so a
# leg that runs out of hour comes home with the lanes that finished.
if command -v timeout > /dev/null 2>&1; then
    MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_E1_PHASES="@E1PHASES@" MOJOLEARN_E1_LANES="@E1LANES@" timeout -k 30 @WORKTIMEOUT@ bash tools/e1_bootstrap.sh > "$OUT/bootstrap_console.log" 2>&1
    echo "bootstrap_exit=$?" >> "$OUT/leg.txt"
    echo "note: a bootstrap_exit of 124 is the work timeout firing" >> "$OUT/leg.txt"
else
    echo "no timeout(1) on this image: THE BOOTSTRAP RAN UNBOUNDED and the" >> "$OUT/leg.txt"
    echo "  lease watchdog is the only thing between it and the hour" >> "$OUT/leg.txt"
    MOJOLEARN_COMMIT="@COMMIT@" MOJOLEARN_E1_PHASES="@E1PHASES@" MOJOLEARN_E1_LANES="@E1LANES@" bash tools/e1_bootstrap.sh > "$OUT/bootstrap_console.log" 2>&1
    echo "bootstrap_exit=$?" >> "$OUT/leg.txt"
fi
tail -40 "$OUT/bootstrap_console.log"

# WHICH DIRECTORY DID IT WRITE? Read the bootstrap's own last line -- it
# prints `artifacts in <dir>` -- rather than guessing from a listing. The
# newest-directory fallback is for the run that never got that far, and WHICH
# ONE WAS USED is recorded rather than left to be inferred later.
E1DIR=$(sed -n 's|^artifacts in ||p' "$OUT/bootstrap_console.log" | tail -1)
if [ -n "$E1DIR" ] && [ -d "$E1DIR" ]; then
    echo "e1dir_source=the bootstrap's own 'artifacts in' line" >> "$OUT/leg.txt"
else
    E1DIR=$(ls -dt "$ROOT"/bench/results/e1/*/ 2>/dev/null | head -1)
    E1DIR=${E1DIR%/}
    echo "e1dir_source=newest directory under bench/results/e1 (the bootstrap never printed 'artifacts in')" >> "$OUT/leg.txt"
fi
echo "e1dir=$E1DIR" >> "$OUT/leg.txt"

if [ -n "$E1DIR" ] && [ -d "$E1DIR" ]; then
    cp "$OUT/source_sha256.txt" "$E1DIR/source_sha256.txt" 2>/dev/null
    ls "$E1DIR/lanes" > "$OUT/lanes_listing.txt" 2>&1 || \
        echo "NO lanes/ DIRECTORY" > "$OUT/lanes_listing.txt"
    grep 'PHASE8-FINDING' "$E1DIR/bootstrap.log" > "$OUT/phase8_findings.txt" 2>/dev/null
    echo "identical_cards=$(ls "$E1DIR"/lanes/*.identical.card 2>/dev/null | wc -l)" >> "$OUT/leg.txt"
    echo "fast_cards=$(ls "$E1DIR"/lanes/*.fast.card 2>/dev/null | wc -l)" >> "$OUT/leg.txt"
    echo "phase8_findings=$(grep -c 'PHASE8-FINDING' "$E1DIR/bootstrap.log" 2>/dev/null)" >> "$OUT/leg.txt"
else
    echo "NO ARTIFACT DIRECTORY: the bootstrap wrote nothing under bench/results/e1" >> "$OUT/leg.txt"
fi

echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/leg.txt"
cat "$OUT/leg.txt"
# THE COMPLETION SENTINEL, WRITTEN LAST (DEVIATION 863). The driving host no
# longer holds an ssh session open for the whole run; it starts this body
# detached and polls for this file. Nothing else on the box distinguishes
# "the payload finished" from "the ssh dropped and the payload was killed",
# and leg_check_remote_body refuses a body that stopped writing it.
: > /root/gemm_leg.done
echo REMOTE_BODY_DONE
REMOTE_BODY_P8
}

# ---------------------------------------------------------------------------
# THE SPEED PAYLOAD'S BODY (DEVIATION 1870). RUNS ON THE POD.
#
# It answers a question none of this file's other payloads asks: how fast is
# the arm an ORDINARY USER GETS, against the library an NVIDIA user would
# actually reach for, on NVIDIA silicon. So:
#
#   * NO `-D MOJOLEARN_NUMERIC_IDENTICAL=1` ANYWHERE IN HERE. Every Mojo
#     invocation below is a bare `pixi run mojo run`, which is the FAST path.
#     That is the whole point of the payload and it is the one thing about it
#     that must not be got wrong, which is why every driver prints the mode
#     it COMPILED in and the driving host refuses a leg whose arms reported
#     IDENTICAL.
#   * NO CARD DIFF, NO APPLE REFERENCE, NO IDENTITY CLAIM. A millisecond is
#     not a hash and this payload makes no statement about bits except one:
#     it records whether the FAST output moved between rounds, which is the
#     evidence for what IDENTICAL buys, measured on the same box in the same
#     hour.
#
# THE VENDOR ARMS RUN ON THE IMAGE'S SYSTEM PYTHON AND NOT UNDER PIXI, and
# that is deliberate rather than lazy. `[feature.gbmbench.dependencies]` pins
# python 3.14 because the prebuilt `bindings/mojolearn/*.so` were built against
# it, and RAPIDS ships for 3.10 through 3.13. Those two cannot share an
# interpreter, so putting cuML into the pixi environment would fail to
# resolve and take the Mojo half of the leg down with it. The RunPod pytorch
# image already carries a 3.11 with torch in it, which is exactly what the
# vendor arms need.
#
# EVERY ARM IS BOUNDED AND EVERY ARM IS ALLOWED TO FAIL. `set -u` and NOT
# `set -e`: an arm that cannot run is a RESULT about this box and this image,
# it is recorded as FSPEED-REFUSED and the leg goes on. Dying at the first
# non-zero would fetch an empty directory and lose every arm that worked,
# which is the failure DEVIATION 863 was written about.
# ---------------------------------------------------------------------------
leg_body_speed() {
    cat <<'REMOTE_BODY_SPEED'
#!/bin/sh
# Generated by tools/gemm_remote_leg.sh (--payload speed). RUNS ON THE POD.
# POSIX sh only: RunPod's Ubuntu images link /bin/sh to dash.
set -u
ROOT=/root/mojolearn
OUT=/root/gemm_leg_out
LOGS="$OUT/logs"
mkdir -p "$LOGS"
cd "$ROOT" || exit 9

{
  echo "vendor=@VENDOR@"
  echo "payload=speed"
  echo "family=@FAMILY@"
  echo "lanes=@SPEEDLANES@"
  echo "commit=@COMMIT@"
  echo "rounds=@SPEEDROUNDS@"
  echo "size=@SPEEDSIZE@"
  echo "dataset=@SPEEDDATASET@"
  echo "opponents=@OPPONENTS@"
  echo "rows_ladder=@SPEEDROWS@"
  echo "arm_budget=@ARMBUDGET@"
  echo "work_timeout=@WORKTIMEOUT@"
  echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/leg.txt"

uname -a > "$OUT/uname.txt" 2>&1
@SMI@ > "$OUT/gpu.txt" 2>&1 || echo "no vendor smi tool answered" >> "$OUT/gpu.txt"

# THE SOURCE HASH, computed BEFORE anything installs, with the same recipe
# the Mac used on the extracted archive. This box has no .git by design, so
# this is the only comparison of what was shipped against what ran.
{ find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs shasum -a 256 2>/dev/null || \
  find . -name '*.mojo' -not -path './.pixi/*' -not -path './bench/results/*' \
    | LC_ALL=C sort | xargs sha256sum ; } \
  | { shasum -a 256 2>/dev/null || sha256sum ; } \
  | awk '{print $1}' > "$OUT/source_sha256.txt"

if [ ! -x "$HOME/.pixi/bin/pixi" ] && ! command -v pixi > /dev/null 2>&1; then
    curl -fsSL https://pixi.sh/install.sh | sh > "$OUT/pixi_install.log" 2>&1
fi
PATH="$HOME/.pixi/bin:$PATH"
export PATH
command -v pixi > "$OUT/pixi_which.txt" 2>&1 || echo "NO PIXI" >> "$OUT/pixi_which.txt"
command -v python3 > "$OUT/python_which.txt" 2>&1 || echo "NO SYSTEM PYTHON3" >> "$OUT/python_which.txt"
python3 -c 'import sys; print(sys.version)' >> "$OUT/python_which.txt" 2>&1 || true

export MOJOLEARN_SPEED_ROUNDS="@SPEEDROUNDS@"
export MOJOLEARN_SPEED_SIZE="@SPEEDSIZE@"

# THE DEVICE NAME ON THE HEADER LINE. `bench/speed/seq_speed_main.mojo` takes
# it from the environment rather than from `DeviceContext`, so if this is left
# unset every one of its headers reads `device=unset` and the table cannot say
# which silicon it is about. Taken from the vendor's own tool, first field,
# with the spaces squeezed because the header is space-delimited `k=v`.
MOJOLEARN_SPEED_DEVICE=$(@SMI@ 2>/dev/null | head -1 | sed 's/,.*//' | sed 's/^ *//; s/ *$//; s/  */_/g')
if [ -z "$MOJOLEARN_SPEED_DEVICE" ]; then MOJOLEARN_SPEED_DEVICE="unknown-@VENDOR@"; fi
export MOJOLEARN_SPEED_DEVICE
echo "device=$MOJOLEARN_SPEED_DEVICE" >> "$OUT/leg.txt"

# WHERE THE TWO SIDES MEET. Several lanes have Mojo-only fixture builders and
# several compare outputs, so our arm writes the fixture (and, for the
# sequence lanes, its raw float32 output) here and the vendor arm reads it.
# Without this the vendor arm either refuses the lane by name or runs on data
# our arm never saw, and the second of those is much worse.
MOJOLEARN_SPEED_DUMP="$OUT/dump"
MOJOLEARN_SPEED_DUMP_DIR="$MOJOLEARN_SPEED_DUMP"
export MOJOLEARN_SPEED_DUMP MOJOLEARN_SPEED_DUMP_DIR
mkdir -p "$MOJOLEARN_SPEED_DUMP"

# ONE ARM, BOUNDED, ITS EXIT RECORDED, AND NEVER FATAL.
runarm() {
    _log="$1"; shift
    printf '\n=== %s :: %s ===\n' "$_log" "$*" >> "$OUT/console.log"
    if command -v timeout > /dev/null 2>&1; then
        timeout -k 15 @ARMBUDGET@ "$@" > "$LOGS/$_log" 2>&1
    else
        "$@" > "$LOGS/$_log" 2>&1
    fi
    _rc=$?
    echo "arm_exit ${_log}=$_rc" >> "$OUT/leg.txt"
    if [ "$_rc" = "124" ]; then
        # WRITTEN INTO THE ARM'S OWN LOG so the table builder carries it.
        # An arm killed by the clock that came home looking merely empty is
        # a silent cap, and a silent cap reads as coverage.
        echo "FSPEED-NOTE lane=${_log} arm=- KILLED BY THE PER-ARM BUDGET (@ARMBUDGET@s)" >> "$LOGS/$_log"
    fi
    tail -3 "$LOGS/$_log" >> "$OUT/console.log" 2>&1 || true
    return 0
}

# BUILD ONCE, RUN MANY, AND IT IS NOT A MICRO-OPTIMIZATION.
#
# `mojo run` COMPILES EVERY INVOCATION. One lane per process is a hard
# requirement here -- it is what stops one lane's failure taking the run down
# -- but paying a full compile per lane means the classical family compiles
# the SAME 2,400-line file twenty-two times inside a sixty-minute lease, and
# the sequence family six times. On a cold box that is the difference between
# a table and an empty directory.
#
# So each driver is BUILT once into a binary and the binary is executed per
# lane. The process isolation is unchanged: still one process per lane, still
# one lane's crash contained. What is dropped is only the repeated compile.
#
# A BUILD THAT FAILS IS RECORDED AND THE FAMILY CONTINUES. It is the single
# likeliest failure on this box -- no line of most of these lanes has ever
# been compiled for CUDA -- so it must produce a readable log rather than a
# silent absence, and the vendor arms must still run so the leg comes home
# with half a table instead of none.
BUILT=""
buildone() {
    _name="$1"; _src="$2"
    printf '
=== build %s ===
' "$_name" >> "$OUT/console.log"
    if command -v timeout > /dev/null 2>&1; then
        timeout -k 30 @BUILDBUDGET@ pixi run mojo build -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . "$_src" -o "$OUT/bin_$_name"             > "$LOGS/build.$_name.log" 2>&1
    else
        pixi run mojo build -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . "$_src" -o "$OUT/bin_$_name" > "$LOGS/build.$_name.log" 2>&1
    fi
    _rc=$?
    echo "build_exit ${_name}=$_rc" >> "$OUT/leg.txt"
    if [ "$_rc" = "0" ] && [ -x "$OUT/bin_$_name" ]; then
        BUILT="$BUILT $_name"
        return 0
    fi
    echo "  BUILD FAILED for $_name (exit $_rc); its lanes will have no arm of ours" >> "$OUT/console.log"
    tail -30 "$LOGS/build.$_name.log" >> "$OUT/console.log" 2>&1 || true
    return 1
}

builtok() {
    case " $BUILT " in *" $1 "*) return 0 ;; esac
    return 1
}

pipget() {
    # Best effort, logged, BOUNDED, never fatal. A vendor library that will
    # not install is a finding about this image and is recorded as one.
    #
    # THE BOUND IS THE POINT. RAPIDS is a multi-gigabyte resolve and it is
    # the one step in the classical family that can eat a sixty-minute
    # lease outright, leaving a box that was rented to measure things and
    # measured none. If it does not land inside the budget the vendor arms
    # refuse by name and OUR side is still timed, which is half a table
    # rather than none.
    printf '\n=== pip install %s ===\n' "$*" >> "$OUT/pip.log"
    if command -v timeout > /dev/null 2>&1; then
        timeout -k 30 @PIPBUDGET@ python3 -m pip install --no-input \
            --disable-pip-version-check "$@" >> "$OUT/pip.log" 2>&1
    else
        python3 -m pip install --no-input --disable-pip-version-check "$@" >> "$OUT/pip.log" 2>&1
    fi
    _prc=$?
    echo "pip_exit $*=$_prc" >> "$OUT/pip.log"
    echo "pip_exit $*=$_prc" >> "$OUT/leg.txt"
    if [ "$_prc" = "124" ]; then
        echo "  PIP INSTALL HIT ITS BUDGET (@PIPBUDGET@s): $*" >> "$OUT/console.log"
    fi
    return 0
}

# THE OPPONENT INSTALLER, WHICH IS NOT `pipget`.
#
# `pipget` exists for things OUR arms need (einops for the sequence corpus
# generator). This one is for the opponent libraries, and it has two rules
# `pipget` does not:
#
#   1. IT ONLY RUNS WHEN THE LEG IS ACTUALLY MEASURING AN OPPONENT. Every
#      caller is already inside an `opponents_wanted` guard; this is the
#      belt to that brace, so a future caller added outside the guard still
#      cannot spend a lease installing RAPIDS for a number that is going to
#      be read out of bench/OPPONENT_REFERENCE.md.
#
#   2. IT INSTALLS FROM THE STAGED, PINNED WHEELS AND NOT FROM PyPI.
#      /root/opponent-wheels/<set>/ arrives from R2 (DEVIATION 2704) with
#      every wheel checked against its size and sha256 in
#      bench/results/dataset_store/manifest.tsv, so the install is the same
#      bytes every lease. `--no-index` is the point: without it pip would
#      still reach pypi.org for anything the set happens not to hold, and a
#      row is only valid for the library version it was measured at.
#
# --allow-pypi-opponents (@PYPIOPPONENTS@) restores the old behaviour and says
# so in leg.txt and console.log, the same shape the model leg's
# --allow-hf-download uses. It is an opt-in, never a silent fallback.
OPPONENT_WHEEL_ROOT=/root/opponent-wheels

opponents_wanted() { [ "@OPPONENTS@" = "1" ]; }

opponent_find_links() {
    _ofl=""
    for _od in "$OPPONENT_WHEEL_ROOT"/*/; do
        [ -d "$_od" ] || continue
        if ls "$_od" 2> /dev/null | grep -q '\.whl$'; then
            _ofl="$_ofl --find-links $_od"
        fi
    done
    printf '%s' "$_ofl"
}

opponentget() {
    if ! opponents_wanted; then
        echo "opponent_install SKIPPED (opponents=0, the row is read from" \
             "bench/OPPONENT_REFERENCE.md): $*" >> "$OUT/leg.txt"
        return 0
    fi
    _ofl=$(opponent_find_links)
    if [ -n "$_ofl" ]; then
        printf '\n=== opponent install (staged wheels) %s ===\n' "$*" >> "$OUT/pip.log"
        # shellcheck disable=SC2086
        if command -v timeout > /dev/null 2>&1; then
            timeout -k 30 @PIPBUDGET@ python3 -m pip install --no-input \
                --disable-pip-version-check --no-index $_ofl "$@" >> "$OUT/pip.log" 2>&1
        else
            python3 -m pip install --no-input --disable-pip-version-check \
                --no-index $_ofl "$@" >> "$OUT/pip.log" 2>&1
        fi
        _orc=$?
        echo "opponent_install_exit $*=$_orc (staged wheels)" >> "$OUT/leg.txt"
        [ "$_orc" = "0" ] && return 0
        echo "  STAGED OPPONENT WHEELS DID NOT SATISFY: $*" >> "$OUT/console.log"
    else
        echo "opponent_wheels MISSING under $OPPONENT_WHEEL_ROOT" >> "$OUT/leg.txt"
    fi
    if [ "@PYPIOPPONENTS@" != "1" ]; then
        echo "opponent_install REFUSED (no staged wheel set and" \
             "--allow-pypi-opponents was not given; DEVIATION 2704 says the" \
             "bytes come from R2): $*" >> "$OUT/leg.txt"
        echo "  OPPONENT INSTALL REFUSED, arms will refuse by name: $*" >> "$OUT/console.log"
        return 0
    fi
    echo "  WARNING: --allow-pypi-opponents is set; resolving $* from PyPI." \
         "DEVIATION 2704 (2026-09-13) says opponent bytes come from the R2" \
         "store, pinned by size and sha256. A version resolved here is NOT" \
         "the version any row in bench/OPPONENT_REFERENCE.md was measured at" \
         "unless it is checked by hand." >> "$OUT/console.log"
    echo "opponent_install_pypi_fallback=1 ($*)" >> "$OUT/leg.txt"
    pipget "$@"
}

case "@FAMILY@" in
gemmseq)
    # torch is already in the image, so this family installs almost nothing.
    # `einops` is the exception and it is NOT optional: the corpus generator
    # both sequence arms import for their hash spec and their reference scan
    # uses `rearrange` and `repeat` at module scope. Measured 2026-08-25 --
    # without it EVERY torch arm died at import with "No module named
    # 'einops'" and the whole sequence half of the leg came home with our
    # side only and no opponent at all.
    pipget einops
    # The real mamba opponent, attempted ONCE and bounded. It publishes
    # wheels keyed to an exact (torch, CUDA, abi, python) tuple; when the
    # tuple matches this lands in under a minute, and when it does not pip
    # starts running nvcc over several dtype and dstate instantiations, which
    # does not fit in a lease. If it does not arrive, the torch reference
    # scan is the labelled fallback and the write-up has to say which ran.
    #
    # THE PyPI INSTALL WAS THE WRONG INSTALL AND IT COST US THE OPPONENT.
    #
    # `pip install mamba-ssm` has no matching wheel on PyPI for this
    # (torch, CUDA, abi, python) tuple, so it falls back to a SOURCE BUILD
    # that runs nvcc over many dtype/dstate instantiations. It does not
    # finish in 240 seconds and it does not finish in a lease. The 240s
    # bound then expired, `mamba-ssm-cuda` refused, and the mamba lane was
    # measured against `torch-ref-scan-gpu` -- A SEQUENTIAL PyTorch LOOP
    # OVER THE SEQUENCE. Being 2.14x faster than that is not a result about
    # Mamba; it is a result about a reference implementation, and it was
    # reported as though it were the former.
    #
    # The project publishes PREBUILT WHEELS on its GitHub releases, keyed by
    # exactly that tuple. So ASK THE BOX what its tuple is rather than
    # hardcoding one, build the two URLs, and install those. A wheel lands
    # in under a minute.
    # DISCOVER THE ASSET, DO NOT GUESS IT, AND INSTALL THE TWO SEPARATELY.
    #
    # The first attempt hardcoded `causal-conv1d v1.4.0` and `mamba-ssm
    # v2.2.4` and put BOTH in one pip command. The causal-conv1d asset name
    # was wrong, GitHub returned 404, and because they shared a command pip
    # never even tried the mamba_ssm wheel -- whose URL was correct. One
    # guessed version number cost the whole opponent for a second leg.
    #
    # So: ask the GitHub releases API which assets actually exist, match the
    # box's own (cuda, torch, abi, python) tag against them, and install each
    # wheel in ITS OWN command so one 404 cannot take the other down.
    # `mamba_ssm`'s `selective_scan_fn` -- the only thing this leg probes --
    # does not need causal_conv1d, so losing that one is survivable and
    # losing mamba_ssm is not.
    python3 - > /root/mamba_urls.txt 2>> "$OUT/pip.log" <<'MMTAG'
import json, sys, urllib.request

try:
    import torch
    tv = ".".join(torch.__version__.split(".")[:2])
    cu = "cu12" if (torch.version.cuda or "").startswith("12") else "cu11"
    abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
except Exception as e:
    sys.stderr.write("no torch tuple: %r\n" % (e,))
    raise SystemExit(0)
py = "cp%d%d" % (sys.version_info[0], sys.version_info[1])
want = "%storch%scxx11abi%s" % (cu, tv, abi)
sys.stderr.write("mamba wheel tag wanted: %s / %s\n" % (want, py))

for repo in ("state-spaces/mamba", "Dao-AILab/causal-conv1d"):
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/%s/releases?per_page=30" % repo,
            headers={"Accept": "application/vnd.github+json",
                     "User-Agent": "mojolearn-leg"})
        rels = json.load(urllib.request.urlopen(req, timeout=60))
    except Exception as e:
        sys.stderr.write("%s: releases API failed %r\n" % (repo, e))
        continue
    hit = None
    for rel in rels:                      # newest first
        for a in rel.get("assets") or []:
            n = a.get("name", "")
            if want in n and py in n and n.endswith(".whl"):
                hit = a["browser_download_url"]
                break
        if hit:
            break
    if hit:
        print(hit)
    else:
        sys.stderr.write("%s: NO asset matches %s / %s\n" % (repo, want, py))
MMTAG
    echo "mamba_wheel_urls=$(tr '\n' ' ' < /root/mamba_urls.txt)" >> "$OUT/leg.txt"
    if ! opponents_wanted; then
        # The mamba-ssm and causal-conv1d wheels are an OPPONENT, fetched from
        # a GitHub release. At opponents=0 the mamba row for this
        # (GPU, driver, version, shape) is read from
        # bench/OPPONENT_REFERENCE.md and nothing is downloaded or installed.
        echo "mamba_ssm_install=SKIPPED at opponents=0 (read the row)" >> "$OUT/leg.txt"
    elif [ -s /root/mamba_urls.txt ] && command -v timeout > /dev/null 2>&1; then
        while read -r _w; do
            [ -n "$_w" ] || continue
            timeout -k 15 420 python3 -m pip install --no-input \
                --no-build-isolation "$_w" >> "$OUT/pip.log" 2>&1
            echo "mamba_wheel_exit $(basename "$_w" | cut -c1-24)=$?" >> "$OUT/leg.txt"
        done < /root/mamba_urls.txt
    else
        echo "mamba_ssm_install=SKIPPED, no matching wheel was discovered" >> "$OUT/leg.txt"
    fi
    # THE PROBE, for the same reason the LightGBM one exists: an install
    # exit code says pip ran, and only a CALL says the fused kernel is
    # there. If this says NO then the mamba lane's only opponent is the
    # reference scan, and THAT HAS TO BE SAID BESIDE THE NUMBER rather than
    # discovered later in a log.
    python3 - >> "$LOGS/mamba_ssm_probe.log" 2>&1 <<'MMPROBE'
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
d, n, L = 4, 8, 16
dev = "cuda"
u = torch.randn(1, d, L, device=dev)
delta = torch.rand(1, d, L, device=dev)
A = -torch.rand(d, n, device=dev)
B = torch.randn(1, n, L, device=dev)
C = torch.randn(1, n, L, device=dev)
out = selective_scan_fn(u, delta, A, B, C)
torch.cuda.synchronize()
print("MAMBA_SSM_PROBE=ok shape=%s" % (tuple(out.shape),))
MMPROBE
    if grep -q MAMBA_SSM_PROBE=ok "$LOGS/mamba_ssm_probe.log" 2>/dev/null; then
        echo "mamba_ssm_works=yes" >> "$OUT/leg.txt"
    else
        echo "mamba_ssm_works=NO" >> "$OUT/leg.txt"
        echo "mamba_ssm_probe_says=$(tail -1 "$LOGS/mamba_ssm_probe.log" 2>/dev/null)" >> "$OUT/leg.txt"
    fi
    # OURS FIRST, EVERY LANE, because the torch arm reads the raw output our
    # arm dumped in order to answer whether the two sides computed the same
    # thing. A vendor arm that ran before its dump existed refuses the
    # agreement line and the row becomes a pair of timings with nothing
    # tying them together.
    buildone gemmspeed bench/speed/gemm_speed_main.mojo
    buildone seqspeed  bench/speed/seq_speed_main.mojo
    for L in @SPEEDLANES@; do
        MOJOLEARN_SPEED_LANE="$L"; export MOJOLEARN_SPEED_LANE
        case "$L" in
            gemm) builtok gemmspeed && runarm "gemm.gemm.ours.log" "$OUT/bin_gemmspeed" ;;
            *)    builtok seqspeed  && runarm "seq.$L.ours.log"    "$OUT/bin_seqspeed" ;;
        esac
    done
    # THE CORRECTNESS GATES RUN BESIDE THE SPEED DRIVERS, on the same box,
    # in the same lease, and they are NOT optional here.
    #
    # DEVIATION 1876 changed which kernel the FAST arm of transformer/ and
    # mamba/ uses. FAST has never been bit-stable and the profile's promise
    # lives entirely on the IDENTICAL side, so that is legitimate -- but
    # those two lanes have FAST-mode gates with tolerances as tight as
    # rtol 1e-7, and a different summation order can cross that. A speed win
    # measured while a correctness gate quietly went red is not a win, and
    # this Mac is not allowed to run them. So they run here, and their exit
    # codes come home in leg.txt beside the numbers they justify.
    runarm "verify.transformer_block.fast.log" \
        pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . transformer/checks/transformer_check.mojo
    runarm "verify.mamba_block.fast.log" \
        pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . mamba/checks/mamba_check.mojo
    # AND UNDER IDENTICAL, WHICH IS THE HALF THAT IS EASY TO SKIP.
    #
    # DEVIATION 1876 puts the vendor kernel behind a comptime gate, so the
    # claim is that IDENTICAL is untouched -- not slower, not different, not
    # compiled at all. That is REASONING about a `comptime if`, and the
    # profile this whole repository is built on is the thing it would break.
    # Reasoning is not what this lane accepts anywhere else and it is not
    # accepted here. The two gates run again with the define set, on the same
    # box, in the same lease.
    runarm "verify.transformer_block.identical.log" \
        sh tools/with_identical_mode.sh pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . \
            transformer/checks/transformer_check.mojo
    runarm "verify.mamba_block.identical.log" \
        sh tools/with_identical_mode.sh pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . \
            mamba/checks/mamba_check.mojo
    # THE OPPONENT ARMS OF THIS FAMILY: cuBLAS and the torch sequence scans.
    # Both are measured once per (GPU model, driver, torch version, shape) and
    # read from bench/OPPONENT_REFERENCE.md afterwards, so at opponents=0 they
    # do not run and the skip is recorded rather than looking like a failure.
    # OUR arms and the two correctness gates above are untouched by this.
    if opponents_wanted; then
        runarm "gemm.gemm.cublas.log" python3 tools/speed_gemm_arm.py --rounds "@SPEEDROUNDS@"
        for L in @SPEEDLANES@; do
            [ "$L" = "gemm" ] && continue
            runarm "seq.$L.torch.log" python3 tools/speed_torch_seq.py \
                --lane "$L" --rounds "@SPEEDROUNDS@" --dump-dir "$MOJOLEARN_SPEED_DUMP"
        done
    else
        echo "vendor_arm_skipped gemmseq=opponents-0-read-the-table" >> "$OUT/leg.txt"
    fi
    ;;
classical)
    # RAPIDS is the install that can eat the lease. It runs FIRST so that a
    # failure is known before any Mojo time is spent, and it is bounded.
    #
    # IT ALSO DOES NOT RUN AT ALL UNLESS THIS LEG OWES A MISSING ROW. cuML and
    # cuVS are measured once per (GPU model, driver, version, shape) and read
    # from bench/OPPONENT_REFERENCE.md thereafter; `opponentget` is a no-op at
    # opponents=0, which is the default. The version pin is explicit for the
    # same reason: `cuml-cu12` with no `==` is a different library every few
    # weeks and a row measured against one is not a row about the other.
    opponentget "cuml-cu12==26.8.0" "cuvs-cu12==26.8.1"
    pipget scikit-learn scipy
    buildone classicalspeed bench/speed/classical_speed_main.mojo
    for L in @SPEEDLANES@; do
        MOJOLEARN_SPEED_LANE="$L"; export MOJOLEARN_SPEED_LANE
        builtok classicalspeed && runarm "classical.$L.ours.log" "$OUT/bin_classicalspeed"
        # NO --lane FLAG: tools/speed_cuml_arm.py takes its lane from
        # MOJOLEARN_SPEED_LANE, which is already exported above, and has no
        # argparse at all. Passing a flag it does not know would abort the
        # arm on every lane.
        #
        # AND IT ONLY RUNS WHEN A ROW IS OWED. At opponents=0 the cuML number
        # for this (GPU, driver, version, shape) is already in
        # bench/OPPONENT_REFERENCE.md and re-measuring it is the thing the
        # standing rule forbids. The skip is recorded so the leg's reader can
        # see that the missing vendor log is a decision and not a failure.
        if opponents_wanted; then
            runarm "classical.$L.vendor.log" \
                python3 tools/speed_cuml_arm.py
        else
            echo "vendor_arm_skipped $L=opponents-0-read-the-table" >> "$OUT/leg.txt"
        fi
    done
    ;;
forest)
    # THE BINDINGS HAVE TO BE BUILT HERE AND THEY NEVER HAVE BEEN.
    #
    # `bindings/mojolearn/*.so` are NOT committed (`git ls-files` finds zero),
    # and this leg ships `git archive` at a pinned sha, so the box receives
    # no binaries at all. The ones on the Mac would be useless anyway: they
    # are Apple objects. Every one of these is therefore a FIRST-EVER CUDA
    # BUILD of that binding, which is the likeliest thing in this family to
    # fail, so each is bounded and each records its own exit code and none of
    # them is fatal. A family that comes home with the vendor arms timed and
    # ours missing still says something true about this box.
    #
    # WHICH FOUR, AND WHY THOSE: gbdt (all three boosting lanes), rf, trees
    # (extratrees), svm (which carries isolation forest). estimators comes
    # first because build_gbdt.sh links against it.
    #
    # SYSTEM python3 IS THE RIGHT INTERPRETER FOR THESE, and that is checked
    # rather than assumed: `bindings/build_rf.sh` smoke-tests its own output
    # with `python3`, so the extension is meant to import there. That matters
    # because the vendor arms cannot run under pixi at all -- RAPIDS and
    # CatBoost want 3.10 to 3.13 and the gbmbench feature pins 3.14 -- so
    # both sides of this family have to meet on the image's python.
    # THE BASE EXTENSION IS FIRST AND ITS SCRIPT IS NOT NAMED LIKE THE
    # OTHERS. `bindings/build.sh` emits `bindings/mojolearn/_mojolearn.so`;
    # every other script is `build_<name>.sh`. Leaving it out of the loop is
    # what broke the 2026-08-25 trees leg, and the failure did not look like
    # a missing dependency at all:
    #
    #   ImportError: cannot import name '_mojolearn' from partially
    #   initialized module 'mojolearn' ... (circular import)
    #
    # THREE OF FIVE BUILDS "FAILED" AND NOT ONE OF THEM WAS A COMPILE ERROR.
    # Each script's smoke test copies `bindings/mojolearn/` into a temp
    # directory and drops in the ONE .so it just built. On this Mac that
    # directory already holds `_mojolearn.so` from some earlier build, so the
    # package imports and the smoke passes. On the box it holds only .py
    # files -- the .so are untracked and the leg ships `git archive` -- so
    # `__init__.py`'s `from .cluster import KMeans` reaches
    # `from . import _mojolearn` and there is nothing there. gbdt, rf and
    # trees each compiled correctly and then failed to import a package that
    # was missing its base.
    #
    # A LOCAL BUILD ARTIFACT WAS LOAD-BEARING AND NOBODY KNEW, which is the
    # same class of thing as a benchmark that only passes because a cache is
    # warm. It is invisible on any machine that has ever built the package.
    # DEVIATION 1880 -- TWO PASSES, AND NO ORDERING CAN REPLACE THEM.
    #
    # Every build_*.sh ends in a smoke test that copies `bindings/mojolearn/`
    # into a temp directory, drops in the ONE .so it just built, and imports
    # the package. `__init__.py` pulls in several submodules, so that import
    # needs EVERY sibling extension present -- and each script installs its
    # own .so only AFTER its smoke passes. The dependency is circular and it
    # cannot be ordered away: with base first, base's smoke died on a missing
    # `_mojolearn_estimators`; with estimators first, the others died on a
    # missing `_mojolearn`. Both were observed, an hour apart, on two rented
    # boxes.
    #
    # THE REPOSITORY ALREADY KNEW. bindings/build.sh:315 says it in as many
    # words -- "four gates fail on the siblings' not-yet-built .so files. The
    # caller that sets this owns end-to-end verification" -- and provides
    # MOJOLEARN_SKIP_BUILD_GATE, which installs the artifact and skips the
    # smoke. It is invisible on any machine that has ever built the package,
    # because there the siblings are already sitting in the directory.
    #
    # PASS 1 installs all six with the gate skipped. PASS 2 re-runs them with
    # the gate LIVE, against a now-complete package, so nothing is taken on
    # trust: the smoke tests are the only thing that launches kernels through
    # these extensions, and every broken build in this family's history
    # imported fine and died at the first launch. Pass 2's exit codes are the
    # ones recorded as `binding_build_exit`; pass 1's are recorded separately
    # so a failure can be attributed to the right pass.
    # DEVIATION 1881 -- EVERY BINDING, NOT THE SIX THIS FAMILY USES.
    #
    # `mojolearn/__init__.py` imports the WHOLE package surface, so `import
    # mojolearn` needs every extension present regardless of which lane is
    # being timed. With six built, the base gate died on `_mojolearn_solver`
    # (`__init__.py:106` -> `_hierarchy_impl` -> `_mojolearn_solver`) and the
    # ARMS would have died on it too: nothing in this family touches the
    # solver, and it is still required to import the package at all.
    #
    # THE LIST IS DERIVED FROM THE FILESYSTEM rather than written out, so it
    # cannot drift the way the six-name list did. `bindings/build.sh` is
    # named on its own because it is the one script that is not
    # `build_<name>.sh`, which is what hid it in the first place.
    _bscripts="bindings/build.sh $(ls bindings/build_*.sh 2>/dev/null | tr '\n' ' ')"
    # The build scripts' own smoke gates run `python3 - <<PY` with numpy.
    # On the AMD images /opt/conda's python3 has no numpy, so on the
    # 2026-08-27_181248 leg the gbdt MOJO BUILD SUCCEEDED and the gate then
    # died on `import numpy` -- reported as a build failure. Same cure as
    # the forest driver: pixi's interpreter first on PATH, but ONLY for
    # these build invocations -- the later pip step must keep installing
    # into the image's python, not pixi's env.
    _BPATH="$PATH"
    if [ "@VENDOR@" = "amd" ]; then
        _BPATH="$PWD/.pixi/envs/default/bin:$PATH"
    fi
    for _pass in 1 2; do
        for _bs in $_bscripts; do
            _b=$(basename "$_bs" .sh | sed 's/^build_//; s/^build$/base/')
            printf '\n=== pass %s: %s ===\n' "$_pass" "$_bs" >> "$OUT/console.log"
            if [ "$_pass" = "1" ]; then
                _skip=1
            else
                _skip=""
            fi
            if command -v timeout > /dev/null 2>&1; then
                PATH="$_BPATH" MOJOLEARN_SKIP_BUILD_GATE="$_skip" timeout -k 30 @BUILDBUDGET@ \
                    bash "$_bs" > "$LOGS/build.binding.$_b.pass$_pass.log" 2>&1
            else
                PATH="$_BPATH" MOJOLEARN_SKIP_BUILD_GATE="$_skip" \
                    bash "$_bs" > "$LOGS/build.binding.$_b.pass$_pass.log" 2>&1
            fi
            _brc=$?
            if [ "$_pass" = "1" ]; then
                echo "binding_install_exit ${_b}=$_brc" >> "$OUT/leg.txt"
            else
                echo "binding_build_exit ${_b}=$_brc" >> "$OUT/leg.txt"
            fi
            tail -4 "$LOGS/build.binding.$_b.pass$_pass.log" >> "$OUT/console.log" 2>&1 || true
        done
    done
    # THE ONE CHECK THAT ACTUALLY PREDICTS WHETHER THE ARMS CAN RUN. Every
    # gate above is per-extension; this is the thing the arms themselves do.
    # Recorded rather than fatal: if it fails the lanes will refuse by name
    # anyway, and this line says WHY in one place instead of six times.
    # FROM `bindings/`, WHICH IS WHERE THE PACKAGE LIVES. The first version of
    # this check ran from the repo root and reported
    # `ModuleNotFoundError: No module named 'mojolearn'` while all ten
    # extensions were built, installed and importable -- a red light on a
    # healthy build, which is the worst kind of check to have. The arms get
    # this right on their own (`forest_speed_arm.py` puts `bindings/` on
    # sys.path), so the check has to do what the arms do rather than
    # something adjacent to it.
    ( cd bindings && python3 -c "import mojolearn; print('mojolearn imports OK', mojolearn.__file__)" ) \
        > "$LOGS/import_mojolearn.log" 2>&1
    echo "import_mojolearn_exit=$?" >> "$OUT/leg.txt"
    tail -3 "$LOGS/import_mojolearn.log" >> "$OUT/console.log" 2>&1 || true
    ls -la bindings/mojolearn/*.so > "$OUT/bindings_listing.txt" 2>&1 \
        || echo "NO .so BUILT AT ALL" > "$OUT/bindings_listing.txt"

    # THE OPPONENT WHEELS, ONLY WHEN A ROW IS OWED, AND FROM R2 WHEN THEY ARE.
    # Measured cold start of this one step: 16-26 s across six legs
    # (bench/results/trees_identical/*/logs/setup.txt, istella_ranking_2026-09-15
    # `pip_opponents 0 22`). It is the cheap part; `opponentget "cuml-cu12..."`
    # below and the LightGBM CUDA build are the expensive ones.
    #
    # THE VERSIONS ARE PINNED. Every CatBoost, XGBoost and LightGBM row in
    # bench/OPPONENT_REFERENCE.md names 1.2.10 / 3.2.0 / 4.7.0; an unpinned
    # install resolves to whatever shipped this week and quietly rebinds those
    # rows to bytes they were never measured against.
    opponentget "catboost==1.2.10" "xgboost==3.2.0" "lightgbm==4.7.0"
    pipget scikit-learn
    # THE DATASETS ARE FETCHED AS THEIR OWN NAMED STEP, ONCE, BEFORE ANY ARM.
    #
    # `year` is a 211 MB zip plus a decode to a ~170 MB npz, and `covtype`
    # comes through sklearn's fetcher. Both CACHE -- year into
    # GBM_BENCH_DATA/year_speed.npz, covtype into ~/scikit_learn_data -- so
    # the cost is paid once and every later lane reads the cache.
    #
    # LEFT INSIDE THE ARMS IT WOULD BE PAID INSIDE A 600s PER-ARM BUDGET, and
    # worse than that: an arm killed mid-download leaves no cache, so the NEXT
    # lane starts the same download from zero, and six lanes could spend a
    # whole lease downloading the same file six times and timing nothing. The
    # budget here is generous because this is a network fetch and not a
    # measurement, and its exit code is recorded so a table missing the year
    # rows says WHY.
    if command -v timeout > /dev/null 2>&1; then
        timeout -k 30 1200 python3 tools/speed_gbdt_arm.py --download year \
            > "$LOGS/download.year.log" 2>&1
        echo "download_exit year=$?" >> "$OUT/leg.txt"
        timeout -k 30 600 python3 tools/speed_gbdt_arm.py --download covtype \
            > "$LOGS/download.covtype.log" 2>&1
        echo "download_exit covtype=$?" >> "$OUT/leg.txt"
        # HIGGS IS 2.6 GB AND ONLY FETCHED WHEN THE LADDER ASKS FOR IT.
        # The budget is 2400s because it is a 2.6 GB pull PLUS a gzip csv
        # parse of 11M x 29 that runs several minutes, and both happen here,
        # once, rather than inside a 600s per-arm budget six times over.
        if [ "@SPEEDDATASET@" = "higgs" ]; then
            timeout -k 30 2400 python3 tools/speed_gbdt_arm.py --download higgs \
                > "$LOGS/download.higgs.log" 2>&1
            echo "download_exit higgs=$?" >> "$OUT/leg.txt"
        fi
    fi
    opponentget "cuml-cu12==26.8.0"
    # LightGBM's CUDA learner is NOT in the wheel and has to be built. It is
    # attempted LAST of the installs and bounded, because it has been
    # measured at fifteen to thirty minutes and this lease is sixty.
    if command -v timeout > /dev/null 2>&1; then
        # `lightgbm_cuda_build_exit=0` WAS A LYING EXIT CODE.
        #
        # On 2026-08-25 this build reported success and produced a CPU-ONLY
        # wheel, and every `lightgbm-cuda` arm in every lane then refused
        # with "CUDA Tree Learner was not enabled in this build". LightGBM
        # is the lossguide lane's OWN ALGORITHM, so the missing opponent is
        # missing exactly where it would be strongest, and its absence
        # flatters us. That is not a gap to leave unexamined.
        #
        # Two changes, and then a PROBE that does not trust either of them:
        #
        #   --no-cache-dir   pip caches a wheel built from an sdist keyed by
        #                    the sdist, NOT by --config-settings. A build
        #                    from an earlier install WITHOUT the CUDA flag
        #                    is therefore a cache hit for this one, and it
        #                    installs, and it reports success.
        #   CMAKE_ARGS       the same define by the second route, so a
        #                    backend that drops --config-settings still
        #                    gets it.
        rm -rf /root/.cache/pip/wheels 2>/dev/null || true
        if ! opponents_wanted; then
            # THE MOST EXPENSIVE STEP IN THE FAMILY, AND AT opponents=0 IT BUYS
            # A NUMBER THAT IS ALREADY IN A FILE. Measured: 268 s on an H100
            # (bench/results/istella_ranking_2026-09-15/status.tsv
            # `lgbm_cuda_build 0 268`), ~344 s on another H100 and ~255 s on an
            # L40S (bench/results/trees_identical/*/logs/setup.txt), and once
            # exit 143 -- killed by its own budget, leaving a CPU-only wheel
            # that reported success (bench/results/nvidia_identical_trees_2026-09-10).
            echo "lightgbm_cuda_build=SKIPPED at opponents=0; the LightGBM CUDA" \
                 "row is read from bench/OPPONENT_REFERENCE.md. Pass --opponents" \
                 "only when this (GPU, driver, version, dataset) has no row." >> "$OUT/leg.txt"
        elif [ "@LGBMCUDA@" != "1" ]; then
            echo "lightgbm_cuda_build=SKIPPED by --no-lgbm-cuda; the wheel's" \
                 "CPU learner still runs and every lightgbm-cuda arm will" \
                 "refuse by name" >> "$OUT/leg.txt"
        else
        # CUDACXX: pip's isolated build env resolves the CUDA compiler
        # through CMake's enable_language(CUDA), which walks CUDACXX and
        # PATH -- and the leg's non-interactive ssh shell has neither.
        # Leg 2026-08-27_031904: "No CMAKE_CUDA_COMPILER could be found",
        # build exit 1, wheel came out CPU-only and every lightgbm-cuda
        # arm refused. The devel images keep nvcc at /usr/local/cuda/bin.
        CMAKE_ARGS="-DUSE_CUDA=ON" \
        CUDACXX=/usr/local/cuda/bin/nvcc \
        PATH="/usr/local/cuda/bin:$PATH" \
        timeout -k 30 @LGBMBUILD@ python3 -m pip install --no-input \
            --no-cache-dir --force-reinstall \
            --no-binary lightgbm \
            --config-settings=cmake.define.USE_CUDA=ON lightgbm \
            >> "$OUT/pip.log" 2>&1
        echo "lightgbm_cuda_build_exit=$?" >> "$OUT/leg.txt"
        # THE PROBE. An exit code says the build ran; only a fit on the
        # device says the learner is in it. Sixteen rows, two leaves, one
        # iteration -- it costs nothing and it is the difference between
        # "we built it" and "it works". Recorded as its own line so the
        # table's reader can see WHY a lightgbm-cuda row is missing without
        # reading a 40 MB pip log.
        python3 - >> "$LOGS/lightgbm_cuda_probe.log" 2>&1 <<'LGBMPROBE'
import numpy as np, lightgbm as lgb
x = np.random.default_rng(0).normal(size=(64, 4)).astype(np.float32)
y = (x[:, 0] > 0).astype(np.float32)
m = lgb.LGBMRegressor(device="cuda", n_estimators=1, num_leaves=2,
                      min_child_samples=1, verbose=-1)
m.fit(x, y)
print("LIGHTGBM_CUDA_PROBE=ok")
LGBMPROBE
        if grep -q LIGHTGBM_CUDA_PROBE=ok "$LOGS/lightgbm_cuda_probe.log" 2>/dev/null; then
            echo "lightgbm_cuda_works=yes" >> "$OUT/leg.txt"
        else
            echo "lightgbm_cuda_works=NO" >> "$OUT/leg.txt"
            echo "lightgbm_cuda_probe_says=$(tail -1 "$LOGS/lightgbm_cuda_probe.log" 2>/dev/null)" >> "$OUT/leg.txt"
        fi
        fi
    else
        echo "lightgbm_cuda_build=SKIPPED, no timeout(1) to bound it" >> "$OUT/leg.txt"
    fi
    # ONE PROCESS PER LANE, BOTH SIDES IN IT, ALTERNATING ROUND BY ROUND.
    #
    # This used to be two processes per lane: `--ours-only` here and
    # tools/speed_gbdt_arm.py separately. That splits the arms across two
    # processes, and a ratio built from two processes is exposed to
    # everything that can change between them. This box is shared and
    # throttled and this repository has measured one drifting 1.7x inside
    # twenty minutes; the whole reason the interleaved format exists is that
    # a box which throttles mid-run throttles BOTH arms and the ratio
    # survives what an absolute number does not.
    #
    # Without `--ours-only`, forest_speed_arm.py appends the opponents to its
    # own rotation -- ours first, then theirs, no arm twice in a row -- which
    # is the format every other comparison in this repository quotes.
    #
    # `--ours-only` stays in that file for the case it was written for: two
    # CUDA runtimes that will not coexist in one process. If a lane crashes
    # on import, splitting it is the fallback, and then the split has to be
    # said out loud beside the number.
    #
    # THE LADDER IS THE INNER LOOP, ON PURPOSE. Rungs of one lane run
    # back to back, so the thing that varies between two rungs is the row
    # count and not forty minutes of a shared box's thermal history. Each
    # rung is a separate process because each rung is a different fit; what
    # is interleaved WITHIN a rung is ours against theirs, which is the
    # comparison the ratio is made of.
    # WHICH PYTHON DRIVES THE FOREST ARMS. On the NVIDIA images python3 is
    # the interpreter the opponents were pip-installed into, and it stays.
    # On the AMD images /opt/conda's python3 has no numpy and its libstdc++
    # predates GLIBCXX_3.4.30, the Mojo runtime's floor (leg 2026-08-26:
    # our arms crashed at import while the refusal lines printed fine), and
    # every opponent on AMD refuses by name anyway -- so the driver runs on
    # pixi's interpreter, the one the bindings were built against.
    FOREST_PY=python3
    if [ "@VENDOR@" = "amd" ]; then
        FOREST_PY=".pixi/envs/default/bin/python"
    fi
    for L in @SPEEDLANES@; do
        # THE iforest LANE KEEPS ITS OWN DATASET AND THE LINE SAYS SO.
        # An isolation forest scored on data with no planted anomalies has
        # no accuracy column, and a timing with no accuracy column is the
        # thing this whole slice refuses to print. So the ladder's dataset
        # is NOT forced onto it; it runs its `anomaly` fixture, whose row
        # count --rows still climbs.
        _dsflag=""
        if [ -n "@SPEEDDATASET@" ] && [ "$L" != "iforest" ]; then
            _dsflag="--dataset @SPEEDDATASET@"
        fi
        # AT opponents=0 THE ARM RUNS OURS ONLY. forest_speed_arm.py already
        # has the switch; without it the arm interleaves CatBoost, XGBoost,
        # LightGBM and cuML into its rotation, which is a re-measurement of
        # four tuples that bench/OPPONENT_REFERENCE.md already holds rows for.
        # With --opponents the interleaving comes back, because a row that is
        # genuinely missing has to be measured in the same process as ours.
        _oursflag="--ours-only"
        opponents_wanted && _oursflag=""
        if [ -z "@SPEEDROWS@" ]; then
            runarm "forest.$L.log" \
                "$FOREST_PY" bench/speed/forest_speed_arm.py --lane "$L" $_dsflag $_oursflag
        else
            for R in @SPEEDROWS@; do
                runarm "forest.$L.r$R.log" \
                    "$FOREST_PY" bench/speed/forest_speed_arm.py --lane "$L" \
                        $_dsflag $_oursflag --rows "$R"
            done
        fi
    done
    ;;
checks)
    # DEVIATION 2266: conformance checks on a rented GPU. A `bench:` lane
    # needs the gbdt binding (check-bfa-oracle imports _mojolearn_gbdt) and
    # the bench environment, which pixi installs on first use inside the
    # arm's budget; the other lanes need only the default environment.
    case " @SPEEDLANES@ " in
        *" bench:"*)
            for _pass in 1 2; do
                if [ "$_pass" = "1" ]; then _skip=1; else _skip=""; fi
                MOJOLEARN_SKIP_BUILD_GATE="$_skip" bash bindings/build_gbdt.sh \
                    > "$LOGS/build.binding.gbdt.pass$_pass.log" 2>&1
                echo "binding_build_exit gbdt.pass$_pass=$?" >> "$OUT/leg.txt"
            done
            ;;
    esac
    for L in @SPEEDLANES@; do
        _tag=$(printf '%s' "$L" | tr '/:' '__')
        case "$L" in
            *.mojo)
                runarm "checks.$_tag.fast.log" pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -I . "$L"
                runarm "checks.$_tag.identical.log" pixi run mojo run -j ${MOJOLEARN_COMPILE_JOBS:-1} -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . "$L"
                ;;
            bench:*)
                runarm "checks.$_tag.log" pixi run -e bench "${L#bench:}"
                ;;
            *)
                runarm "checks.$_tag.log" pixi run "$L"
                ;;
        esac
    done
    ;;
esac

# WHAT ACTUALLY CAME OUT, counted on the box, so a fetch that loses files is
# distinguishable from a run that produced none.
echo "fspeed_lines=$(cat "$LOGS"/*.log 2>/dev/null | grep -c '^FSPEED')" >> "$OUT/leg.txt"
echo "fspeed_rounds=$(cat "$LOGS"/*.log 2>/dev/null | grep -c '^FSPEED ')" >> "$OUT/leg.txt"
echo "fspeed_refused=$(cat "$LOGS"/*.log 2>/dev/null | grep -c '^FSPEED-REFUSED')" >> "$OUT/leg.txt"
# THE MODE WITNESS, READ BACK ON THE BOX. Every `ours` header must say FAST.
# One that says IDENTICAL means a correctly-labelled measurement of the WRONG
# ARM, which is the failure this repository has already been bitten by three
# times in one day.
echo "ours_headers_fast=$(grep -h '^FSPEED-HEADER' "$LOGS"/*.log 2>/dev/null | grep -c 'arm=ours mode=FAST')" >> "$OUT/leg.txt"
echo "ours_headers_identical=$(grep -h '^FSPEED-HEADER' "$LOGS"/*.log 2>/dev/null | grep -c 'arm=ours mode=IDENTICAL')" >> "$OUT/leg.txt"

echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/leg.txt"
cat "$OUT/leg.txt"
: > /root/gemm_leg.done
echo REMOTE_BODY_DONE
REMOTE_BODY_SPEED
}

leg_check_remote_body() {
    _body="$OUT/remote_body.sh"
    # SUBSTITUTION, AND THEN A CHECK THAT IT HAPPENED. A `sed` without `/g`
    # has already left one of this repository's guards holding a literal
    # placeholder, so the trailing grep is the part that matters: it does not
    # trust /g, it verifies that no placeholder survived.
    sed -e "s|@VENDOR@|$VENDOR|g" \
        -e "s|@COMMIT@|$COMMIT|g" \
        -e "s|@FAMILY@|$SPEED_FAMILY|g" \
        -e "s|@SPEEDLANES@|$SPEED_LANES|g" \
        -e "s|@SPEEDROUNDS@|$SPEED_ROUNDS|g" \
        -e "s|@SPEEDDATASET@|$SPEED_DATASET|g" \
        -e "s|@SPEEDROWS@|$SPEED_ROWS|g" \
        -e "s|@LGBMCUDA@|$SPEED_LGBM_CUDA|g" \
        -e "s|@OPPONENTS@|$SPEED_OPPONENTS|g" \
        -e "s|@PYPIOPPONENTS@|$SPEED_PYPI_OPPONENTS|g" \
        -e "s|@SPEEDSIZE@|$SPEED_SIZE|g" \
        -e "s|@ARMBUDGET@|$ARM_BUDGET|g" \
        -e "s|@BUILDBUDGET@|$BUILD_BUDGET|g" \
        -e "s|@PIPBUDGET@|$PIP_BUDGET|g" \
        -e "s|@LGBMBUILD@|$LGBM_BUILD|g" \
        -e "s|@CARDFULL@|$CARD_FULL|g" \
        -e "s|@SWEEP@|$SWEEP|g" \
        -e "s|@DUMP@|$LEG_DUMP|g" \
        -e "s|@WORKTIMEOUT@|$WORK_TIMEOUT|g" \
        -e "s|@RELEASEBUILDCAP@|$RUNPOD_RELEASE_BUILD_CAP|g" \
        -e "s|@NVIDIACAMPAIGN@|$NVIDIA_CAMPAIGN|g" \
        -e "s|@BUILDJOBS@|$BUILD_JOBS|g" \
        -e "s|@BUILDCORES@|$BUILD_CORES|g" \
        -e "s|@QUALIFY@|$LEG_QUALIFY|g" \
        -e "s|@QUALWHEEL@|$QUAL_BASE|g" \
        -e "s|@QUALSHA@|$QUAL_SHA|g" \
        -e "s|@MAMBACERTONLY@|$MAMBA_CERT_ONLY|g" \
        -e "s|@CONTINUEDCERT@|$CONTINUED_CERT_CHECKS|g" \
        -e "s|@KNNLAYOUTONLY@|$KNN_LAYOUT_ONLY|g" \
        -e "s|@E1PHASES@|$E1_PHASES|g" \
        -e "s|@E1LANES@|$E1_LANES|g" \
        -e "s|@P9BINDINGS@|$P9_BINDINGS|g" \
        -e "s|@P9LANES@|$P9_LANES|g" \
        -e "s|@P9TIERS@|$P9_TIERS|g" \
        -e "s|@P9BREAK@|$P9_BREAK|g" \
        -e "s|@P9DIAG@|$P9_DIAG|g" \
        -e "s|@P9ONLYDIAG@|$P9_ONLY_DIAG|g" \
        -e "s|@P9DIAGTIMEOUT@|$P9_DIAG_TIMEOUT|g" \
        -e "s|@WHEELVERSION@|$WHEEL_VERSION|g" \
        -e "s|@WHEELINDEX@|$WHEEL_INDEX|g" \
        -e "s|@GPUARCHS@|$GPU_ARCHS|g" \
        -e "s|@BYTELMPYTHON@|$BYTE_LM_PYTHON|g" \
        -e "s|@BYTELMSHAPE@|$BYTE_LM_SHAPE|g" \
        -e "s|@BYTELMSHAPEONLY@|$BYTE_LM_SHAPE_ONLY|g" \
        -e "s|@COMPACTACTION@|$BYTE_RESUME_ACTION|g" \
        -e "s|@BASEHANDOFFSHA@|$BYTE_BASE_SHA|g" \
        -e "s|@FOREIGNHANDOFFSHA@|$BYTE_FOREIGN_SHA|g" \
        -e "s|@FOREIGNCHECKPOINTSHA@|$BYTE_CHECKPOINT_SHA|g" \
        -e "s|@SMI@|$SMI_CMD|g" \
        "$_body" > "$_body.subst"
    mv "$_body.subst" "$_body"
    if grep -q '@[A-Z][A-Z_]*@' "$_body"; then
        echo "  UNSUBSTITUTED PLACEHOLDER in the remote body:"
        grep -n '@[A-Z][A-Z_]*@' "$_body" | sed 's/^/    /'
        return 1
    fi
    # POSIX SYNTAX CHECK BEFORE IT IS EVER SHIPPED. The pod's /bin/sh is
    # dash, this Mac's is not, so `dash -n` runs when it is available and
    # `sh -n` always does.
    sh -n "$_body" || { echo "  the remote body is not valid sh"; return 1; }
    if command -v dash > /dev/null 2>&1; then
        dash -n "$_body" || { echo "  the remote body is not valid DASH"; return 1; }
    fi
    # COMMENTS ARE NOT CODE. The first version of this grep matched the
    # remote body's own header, which explains that `exec -a` is a bashism --
    # a check that fails on its own documentation is a check that will be
    # deleted by the third person who hits it. Found by running it.
    # `local` is matched after ANY of start-of-line, space, tab, `;` or `{`,
    # because `f() { local x=1; }` is the spelling that actually appears and
    # an anchored `^ *local ` walks straight past it.
    # AWK ENDS A RULE AT A NEWLINE unless the line ends in `&&`, `||` or `{`.
    # A version of this split before the `{`, which awk read as TWO rules --
    # a bare pattern (default action: print the line) plus an unconditional
    # print -- so it "found" a bashism on every line including the comments.
    # Caught by running it against a file with three planted bashisms.
    awk '!/^[[:space:]]*#/ &&
         (/exec -a/ || /\[\[/ || /(^|[;{ \t])local / || /<\(/ ||
          /(^|[;{ \t])function / || /(^|[;{ \t])source / || /echo -e/) {
             print FNR ": " $0
         }' "$_body" > "$TMPD/bashisms"
    if [ -s "$TMPD/bashisms" ]; then
        echo "  BASHISM in the remote body (the pod runs dash):"
        sed 's/^/    /' "$TMPD/bashisms"
        return 1
    fi
    # THE SENTINEL IS WHAT THE POLL LOOP WAITS FOR (DEVIATION 863). A body
    # that stopped writing it would make every leg poll all the way to its
    # outer deadline and then report a complete run as a cut-off one, which
    # is a false finding about the box printed with total confidence.
    if ! grep -q 'gemm_leg.done' "$_body"; then
        echo "  the remote body never writes /root/gemm_leg.done."
        echo "  That file is the poll loop's only 'the payload finished'"
        echo "  signal; without it every leg waits out its outer deadline and"
        echo "  then calls a finished run partial."
        return 1
    fi
    if [ "$PAYLOAD" = "phase8" ]; then
        # THE TWO THINGS THIS PAYLOAD IS ABOUT, checked in the shipped text
        # rather than believed from the heredoc above it.
        if ! grep -q 'bash tools/e1_bootstrap.sh' "$_body"; then
            echo "  the phase8 body does not run tools/e1_bootstrap.sh."
            echo "  A body that reimplements phase 8 is a second lane list"
            echo "  and the judge would be reading cards from a different"
            echo "  program than the one it is named after."
            return 1
        fi
        if [ -z "$E1_PHASES" ] || ! grep -Fq "MOJOLEARN_E1_PHASES=\"$E1_PHASES\"" "$_body"; then
            echo "  the bootstrap body does not select the requested phases ($E1_PHASES)."
            echo "  An empty selector runs every phase and can exhaust the lease"
            echo "  before the requested cross-GPU cards are produced."
            return 1
        fi
        if ! grep -q 'unset MOJOLEARN_MAMBA_CHECK_B' "$_body"; then
            echo "  the phase8 body does not unset the mamba shape variables."
            echo "  MOJOLEARN_MAMBA_CHECK_B/_L/_DM widen the mamba gate and"
            echo "  every shape is another compile inside the lease."
            return 1
        fi
    fi
    if [ "$PAYLOAD" = "mamba" ]; then
        if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
            if ! grep -q 'bash tools/knn_layout_dispatch_price.sh' "$_body" || \
               ! grep -q 'MOJOLEARN_LAYOUT_PRICE_OUT=' "$_body"; then
                echo "  the layout-only body is missing its payload or artifact path."
                return 1
            fi
            return 0
        fi
        if ! grep -q "pixi run mamba-backward-cert-$VENDOR" "$_body"; then
            echo "  the mamba body does not invoke its certification payload."
            return 1
        fi
        if ! grep -q 'MOJOLEARN_MAMBA_CERT_OUT=' "$_body"; then
            echo "  the mamba body does not pin a fetchable artifact path."
            return 1
        fi
    fi
    return 0
}

leg_ship_and_run() {
    leg_say "shipping the COMMIT ($COMMIT), not the working tree"
    # NOT the result directories. On 2026-08-29 the archive was 337 MB gzipped
    # and one upload took 34 of a 60-minute lease; bench/results/e1, e1g and
    # fast_speed are 840 MB of OTHER legs' output the box never reads (every
    # diff and table runs on the Mac after the fetch). Without them: 115 MB
    # before fast_speed, less after. The commit is still exact for the source.
    leg_git_archive "$COMMIT" | gzip > "$TMPD/src.tgz"
    if [ "$PAYLOAD" = "mamba" ]; then
        _ship_bytes=$(wc -c < "$TMPD/src.tgz" | tr -d ' ')
        [ "$_ship_bytes" -le "$LEG_MAMBA_ARCHIVE_MAX_BYTES" ] || leg_die \
"REFUSING TO SHIP AN OVERSIZED MAMBA ARCHIVE: $_ship_bytes bytes.
  The strict certificate source cap is $LEG_MAMBA_ARCHIVE_MAX_BYTES bytes;
  a broad path was likely added to LEG_ARCHIVE_PATHS_MAMBA."
        leg_say "  bounded Mamba source archive: $_ship_bytes bytes compressed"
    fi
    # The Mac's half of the two-sided source hash, computed from the ARCHIVE
    # so that what is compared is what was SHIPPED.
    mkdir -p "$TMPD/archive"
    gzip -dc "$TMPD/src.tgz" | ( cd "$TMPD/archive" && tar xf - )
    if [ "$PAYLOAD" = "mamba" ] &&
       find "$TMPD/archive/checks/native_tests/fixtures/mamba" -type f \
           ! -path "$TMPD/archive/checks/native_tests/fixtures/mamba/gen_corpus.py" -print \
           | grep -q .; then
        leg_die "REFUSING TO SHIP CORPUS DATA: only checks/native_tests/fixtures/mamba/gen_corpus.py is a certificate dependency."
    fi
    # A PIPELINE'S STATUS IS ITS LAST COMMAND'S, so neither `git archive` nor
    # the untar above can report a failure through `set -e`. Check the
    # RESULT instead: the file the leg is entirely about has to be in there.
    for _need in $(leg_archive_required); do
        [ -f "$TMPD/archive/$_need" ] || leg_die \
"THE ARCHIVE DOES NOT CONTAIN $_need.
  Either 'git archive' of $COMMIT failed, or that file is not committed at
  this commit. Shipping it would rent a box to build nothing."
    done
    leg_source_sha_recipe "$TMPD/archive" > "$OUT/source_sha256_local.txt"
    if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
        # Keep imports from adding untracked bytecode to the source transport manifest.
        # The source checkout the packer reads: this one, or the frozen
        # source checkout tools/release.py names when the release tooling
        # runs from a newer commit (MOJOLEARN_SOURCE_CHECKOUT).
        python3 -B - "$TMPD/archive" "${MOJOLEARN_SOURCE_CHECKOUT:-$REPO}" > "$OUT/source_inventory_local.json" <<'RELEASE_SOURCE'
import json, pathlib, subprocess, sys
archive, local=map(pathlib.Path, sys.argv[1:])
sys.path.insert(0,str(archive/'tools'))
from check_linux_release_qualification import native_inventory
received=native_inventory(archive)
# Judge TRACKED sources only: an ignored or untracked file (a generated table,
# local test output) is never in the archive and never ships.
tracked=set(subprocess.run(['git','-C',str(local),'ls-files','-z'],check=True,capture_output=True,timeout=60).stdout.decode().split('\0'))
if received!=[e for e in native_inventory(local) if e[0] in tracked]: raise SystemExit('Release archive lacks or changes canonical current native source')
print(json.dumps(received, separators=(',', ':')))
RELEASE_SOURCE
        [ "$?" = 0 ] || leg_die 'Could not bind full release source inventory'
    fi
    if [ "$NVIDIA_CAMPAIGN" = 4 ] || [ "$NVIDIA_CAMPAIGN" = 5 ] || [ "$NVIDIA_CAMPAIGN" = 6 ]; then
        python3 "$TMPD/archive/tools/training_validation_admit.py" \
            --inventory-root "$TMPD/archive" > "$OUT/source_inventory_local.json" \
            || leg_die "Could not freeze the training source inventory"
    fi
    leg_say "  archive source sha256: $(cut -c1-32 < "$OUT/source_sha256_local.txt")"

    if [ -n "$PUBLIC_GITHUB_SOURCE" ]; then
        leg_ssh 'rm -rf /root/mojolearn /root/gemm_leg_out' > /dev/null
        leg_public_source_fetch
    else
        leg_ssh 'rm -rf /root/mojolearn /root/gemm_leg_out && mkdir -p /root/mojolearn' \
            > /dev/null
        leg_ssh 'cd /root/mojolearn && tar xzf -' < "$TMPD/src.tgz"
    fi
    # THE ROUTE OVERLAY (tools/route_overlay_lib.sh): the release tooling's
    # copy of each box-side tool that differs from the source commit's,
    # extracted over the unpacked source; before and after sha256 recorded.
    if [ -n "${MOJOLEARN_ROUTE_OVERLAY:-}" ]; then
        . "$(dirname "$0")/route_overlay_lib.sh"
        ro_prepare "$MOJOLEARN_ROUTE_OVERLAY" "${MOJOLEARN_ROUTE_OVERLAY_SHA256:-}" "$TMPD" \
            || leg_die "route overlay refused"
        leg_ssh "$(ro_remote_cmd /root/mojolearn)" < "$MOJOLEARN_ROUTE_OVERLAY" > "$OUT/route-overlay.txt" \
            || leg_die "route overlay failed on the box"
        ro_verify "$OUT/route-overlay.txt" || leg_die "route overlay not verified"
        leg_say "  route overlay from the tooling checkout: $RO_FILES"
    fi
    # DEVIATION 2704 (2026-09-13): every leg stages its datasets and
    # corpora from R2 here, after the source is unpacked and before any body
    # runs; a raw download on the box is a fallback that stage.log makes
    # visible. Default keys: the neural corpora (this runner's payloads);
    # MOJOLEARN_STAGE_KEYS overrides, "" turns it off.
    #
    # WHAT THIS LEG STAGES DEPENDS ON THE FAMILY, because the default keys used
    # to be the neural corpora only and the forest family then spent its lease
    # downloading `year` (a 211 MB zip plus a decode) and `covtype` (sklearn's
    # fetcher) and, on a higgs ladder, a 2.6 GB gzip and its parse -- all three
    # of which are pinned npz keys in the store that land exactly where
    # tools/speed_gbdt_arm.py looks, so it returns early and fetches nothing.
    #
    # AND THE OPPONENT WHEELS RIDE THE SAME PATH WHEN THE LEG IS MEASURING AN
    # OPPONENT. DEVIATION 2704 put the corpora in R2 and left the opponents on
    # PyPI; `opponents/<set>` closes that. R2 charges no egress and a pod pulls
    # at datacenter speed, so 2.4 GB of pinned wheels arrives in the time pip
    # used to spend resolving 1.2 GB of RAPIDS metadata -- and it arrives as
    # THE SAME BYTES every lease, which is what makes a row in
    # bench/OPPONENT_REFERENCE.md mean anything.
    _stage_default="corpus/enwik8/input.txt corpus/pile_github/input.txt"
    case "$SPEED_FAMILY" in
        forest)
            _stage_default="gbm-bench/taxi/taxi_speed.npz gbm-bench/year/year_speed.npz gbm-bench/covtype/covtype_speed.npz"
            [ "$SPEED_DATASET" = "higgs" ] && _stage_default="$_stage_default gbm-bench/higgs/higgs_speed.npz"
            [ "$SPEED_DATASET" = "istella" ] || [ "$SPEED_DATASET" = "istellareg" ] \
                && _stage_default="$_stage_default gbm-bench/istella/istella_speed.npz"
            if [ "$SPEED_OPPONENTS" = 1 ]; then
                _stage_default="$_stage_default opponents/trees-linux-x86_64-cp311 opponents/rapids-linux-x86_64-cp311"
            fi
            ;;
        classical)
            [ "$SPEED_OPPONENTS" = 1 ] \
                && _stage_default="$_stage_default opponents/rapids-linux-x86_64-cp311"
            ;;
    esac
    MOJOLEARN_STAGE_KEYS="${MOJOLEARN_STAGE_KEYS-$_stage_default}" \
        sh tools/stage_from_r2.sh "$SSH_TARGET" > "$OUT/stage.log" 2>&1 || {
            leg_say "$(tail -1 "$OUT/stage.log")"
            [ "${MOJOLEARN_STAGE_STRICT:-0}" != 1 ] || leg_die "Strict R2 staging failed; payload not started"
        }
    leg_say "$(tail -1 "$OUT/stage.log")"
    # lane/r2-binding-cache (2026-09-15). DEFAULT ON since 2026-09-19:
    # staging hands the box presigned URLs for tools/bincache.py, and the leg
    # bodies that opt in (`$BINCACHE bindings/build_X.sh`, which is
    # `python3 tools/bincache.py build ...`) then resolve a family they have
    # already built at this commit, on this arch, on this image, from R2
    # instead of compiling it. It was DEFAULT OFF for four days and in that
    # time the stage and promote steps below ran for no one: no body ever
    # opted in, so the cache was staged, unused and promoted empty, while
    # three legs on 2026-09-19 each spent 10 to 20 minutes rebuilding the
    # SAME families at the SAME commit.
    #
    # ON IS SAFE TO DEFAULT because every half of it fails soft: staging
    # failing leaves no URL map, and no URL map makes tools/bincache.py a
    # pass-through to `sh bindings/build_X.sh`. MOJOLEARN_BINCACHE=0 turns
    # the whole thing off, on the Mac and on the box (bincache.py reads the
    # same variable).
    #
    # Never on a qualification leg: a release keeps "verify on a box that did
    # not build it" literal, and its wheels never pass through the cache.
    #
    # A RELEASE BUILD (campaign 7) NEEDS MORE THAN 64 UPLOAD SLOTS. One set is
    # 75 builds at 83c64c8a1 (43 GPU bindings over three tiers and 32 host
    # families); with the default 64 every 0.8.19 H100 leg ended on eleven
    # `miss+built-not-uploaded:no-slot` rows, so those eleven could never
    # be served to the next leg. 192 is tools/runpod_cpu_leg.sh's
    # --release-bincache figure.
    _bc_slots="${MOJOLEARN_BINCACHE_SLOTS:-64}"
    [ "$NVIDIA_CAMPAIGN" = 7 ] && _bc_slots="${MOJOLEARN_BINCACHE_SLOTS:-192}"
    if [ "${MOJOLEARN_BINCACHE:-1}" = 1 ] && [ "$LEG_QUALIFY" != 1 ]; then
        MOJOLEARN_BINCACHE_SLOTS="$_bc_slots" \
        sh tools/bincache_leg.sh stage "$SSH_TARGET" "runpod:$IMAGE" > "$OUT/bincache_stage.log" 2>&1 || true
        leg_say "$(tail -1 "$OUT/bincache_stage.log")"
    fi
    if [ "$NVIDIA_CAMPAIGN" = 6 ]; then
        leg_ssh 'python3 /root/mojolearn/tools/training_validation_admit.py --inventory-root /root/mojolearn' > "$OUT/source_inventory_preship_remote.json" || leg_die "Remote compact source inventory unavailable"
        cmp "$OUT/source_inventory_local.json" "$OUT/source_inventory_preship_remote.json" || leg_die "Compact source differs before data/model launch"
        case "$VENDOR" in nvidia) _byte_vendor=cuda; _foreign_vendor=hip ;; amd) _byte_vendor=hip; _foreign_vendor=cuda ;; esac
        python3 -B "$TMPD/archive/tools/byte_lm_handoff_transport.py" pack "$BYTE_BASE_DIR" --output "$TMPD/baseline.zip" --sha256 "$BYTE_BASE_SHA" --vendor "$_byte_vendor" --kind baseline128 || leg_die "Pinned baseline packing failed"
        leg_ssh 'umask 077; mkdir /root/byte-lm-handoffs' || leg_die "Handoff destination already exists"
        leg_ssh 'cat > /root/byte-lm-handoffs/baseline.zip' < "$TMPD/baseline.zip"
        leg_ssh "python3 -B /root/mojolearn/tools/byte_lm_handoff_transport.py unpack /root/byte-lm-handoffs/baseline.zip --output /root/byte-lm-handoffs/baseline --sha256 $BYTE_BASE_SHA --vendor $_byte_vendor --kind baseline128" > "$OUT/baseline-transport.log" 2>&1 || leg_die "Remote baseline handoff refused"
        if [ "$BYTE_RESUME_ACTION" = resume128 ]; then
            python3 -B "$TMPD/archive/tools/byte_lm_handoff_transport.py" pack "$BYTE_FOREIGN_DIR" --output "$TMPD/foreign.zip" --sha256 "$BYTE_FOREIGN_SHA" --vendor "$_foreign_vendor" --kind head64 || leg_die "Pinned foreign packing failed"
            leg_ssh 'cat > /root/byte-lm-handoffs/foreign.zip' < "$TMPD/foreign.zip"
            leg_ssh "python3 -B /root/mojolearn/tools/byte_lm_handoff_transport.py unpack /root/byte-lm-handoffs/foreign.zip --output /root/byte-lm-handoffs/foreign --sha256 $BYTE_FOREIGN_SHA --vendor $_foreign_vendor --kind head64" > "$OUT/foreign-transport.log" 2>&1 || leg_die "Remote foreign handoff refused"
        fi
    fi
    if [ "$LEG_QUALIFY" = 1 ]; then
        # THE BYTES QUALIFIED ARE THE BYTES PUBLISHED: sha compared both ends.
        leg_say "shipping the repaired wheel ($(wc -c < "$QUAL_WHEEL" | tr -d ' ') bytes, sha256 $QUAL_SHA)"
        leg_ssh "cat > /root/$QUAL_BASE" < "$QUAL_WHEEL" || leg_die "wheel upload failed"
        _rsha=$(leg_ssh "sha256sum /root/$QUAL_BASE" | cut -d' ' -f1)
        [ "$_rsha" = "$QUAL_SHA" ] || leg_die "wheel sha mismatch after transfer ($_rsha)"
        leg_ssh 'mkdir -p /root/proofs'
        for _p in "$QUAL_PROOFS"/*.json; do
            leg_ssh "cat > /root/proofs/$(basename "$_p")" < "$_p" || leg_die "proof upload failed: $_p"
        done
        # checks/native_tests/fixtures/mamba is excluded from the archive on purpose; the INSTALLED
        # jobs read it. Only the three CORPUS_CASES names, 4.6 MB not 63.
        _cases=$(python3 -c "import sys;sys.path.insert(0,'$PWD/tools');from verify_linux_surface_qualification import CORPUS_CASES;print(' '.join(CORPUS_CASES))")
        [ -n "$_cases" ] || leg_die "could not read CORPUS_CASES"
        # shellcheck disable=SC2086
        ( cd "$PWD" && python3 tools/fixture_packs.py unpack > /dev/null && tar czf "$TMPD/corpus.tgz" $(for _c in $_cases; do echo "checks/native_tests/fixtures/mamba/$_c"; done) ) || leg_die "corpus tar failed"
        # transformer/corpus TOO (92 KB). The bounded mamba archive carries
        # transformer/corpus/gen_corpus.py but not the corpus itself, and the
        # installed transformer surface asserts the corpus landed -- it failed
        # in all three modes on the first sm_89 column for exactly that reason,
        # while both DigitalOcean columns passed because their whole-tree
        # archive happened to include it.
        ( cd "$PWD" && tar czf "$TMPD/tcorpus.tgz" transformer/corpus ) || leg_die "transformer corpus tar failed"
        leg_ssh 'cat > /root/tcorpus.tgz' < "$TMPD/tcorpus.tgz" || leg_die "transformer corpus upload failed"
        leg_ssh 'tar -xzf /root/tcorpus.tgz -C /root/mojolearn' || leg_die "transformer corpus unpack failed"
        leg_ssh 'test -d /root/mojolearn/transformer/corpus' || leg_die "transformer corpus did not land"
        leg_ssh 'cat > /root/corpus.tgz' < "$TMPD/corpus.tgz" || leg_die "corpus upload failed"
        leg_ssh 'tar -xzf /root/corpus.tgz -C /root/mojolearn' || leg_die "corpus unpack failed"
        for _c in $_cases; do
            leg_ssh "test -f /root/mojolearn/checks/native_tests/fixtures/mamba/$_c/x.f32" || leg_die "corpus case $_c did not land"
        done
        leg_say "shipped wheel, $(ls "$QUAL_PROOFS"/*.json | wc -l | tr -d ' ') proofs and the corpora"
    fi
    if [ -n "$LEG_EXTRA" ] && [ "$PAYLOAD" = "gemm" ]; then
        [ -f "$LEG_EXTRA" ] || leg_die "MOJOLEARN_GEMM_LEG_EXTRA=$LEG_EXTRA does not exist."
        sh -n "$LEG_EXTRA" || leg_die "MOJOLEARN_GEMM_LEG_EXTRA=$LEG_EXTRA is not valid sh."
        cp "$LEG_EXTRA" "$OUT/extra_body.sh"
        leg_ssh 'umask 022; cat > /root/gemm_leg_extra.sh' < "$LEG_EXTRA"
        leg_say "shipped the extra body: $LEG_EXTRA"
    else
        leg_ssh 'rm -f /root/gemm_leg_extra.sh' > /dev/null 2>&1 || true
    fi
    leg_ssh 'umask 022; cat > /root/gemm_leg.sh' < "$OUT/remote_body.sh"
    leg_run_payload
}

# ---------------------------------------------------------------------------
# DEVIATION 863 -- THE PAYLOAD RUNS DETACHED AND THIS LEG POLLS IT
#
# It used to be one foreground `leg_ssh 'sh /root/gemm_leg.sh'` with `|| true`
# after it. Under --payload phase8 that holds an ssh session open for the
# length of a whole bootstrap: measured 27 minutes on an H100 and 18 on an
# MI325X ON IMAGES THAT ALREADY HAD PIXI, and this lane's images do not. One
# dropped ssh -- a wifi blip, a closed lid, ServerAliveInterval giving up
# after ninety seconds -- did two things, and the second is much worse than
# the first. The remote `sh` took SIGHUP and the bootstrap died mid-lane; and
# the `|| true` swallowed it, so this script walked on to the fetch, brought
# home whichever half of phase 8 had finished, terminated the box and
# reported a leg. NOTHING IN THE ARTIFACTS SAID THE RUN WAS CUT OFF. That is
# a fabricated column, and one whole rental to discover.
#
# So the body is started with `nohup`, in the background, writing to a file
# on the box, and polled with short ssh calls that are each allowed to fail
# and be retried. The sentinel is a file the body writes as its last act. The
# liveness test is `kill -0` on the remote pid, so THREE states are told
# apart: finished (sentinel), still running (pid alive), and DIED WITHOUT
# FINISHING (no sentinel, no pid) -- which is a finding and is recorded as
# one rather than passed off as a complete run.
#
# The body still bounds itself with `timeout @WORKTIMEOUT@`. The deadline
# here is that plus a margin, and it is the bound for the case where the
# body is gone, the sentinel never appeared, and the image had no timeout(1).
# ---------------------------------------------------------------------------
leg_run_payload() {
    leg_say "starting the payload DETACHED on the box, then polling for it"
    leg_ssh 'rm -f /root/gemm_leg.done /root/gemm_leg_console.log;
             nohup sh /root/gemm_leg.sh > /root/gemm_leg_console.log 2>&1 < /dev/null &
             echo "REMOTE_PID=$!"' > "$OUT/remote_start.log" 2>&1 || true
    sed 's/^/    /' "$OUT/remote_start.log"
    _rpid=$(sed -n 's/^REMOTE_PID=//p' "$OUT/remote_start.log" | tr -d "\r" | tail -1)
    if [ -z "$_rpid" ]; then
        leg_die "THE PAYLOAD DID NOT START. The box answered without a pid, so
  there is nothing running there and polling would poll to the deadline for
  no reason. Read $OUT/remote_start.log. Terminating."
    fi
    # THE OUTER DEADLINE IS CAPPED BY THE LEASE, not only by the work bound.
    # Two reasons, and the second one only shows on a bad day. The body binds
    # itself with timeout(1) at WORK_TIMEOUT, so a little past that is all a
    # healthy run needs. But when the POD dies -- the on-pod watchdog fires,
    # RunPod evicts it, the network goes -- every poll from then on is simply
    # unreachable, and an uncapped deadline would sit here retrying a box that
    # no longer exists, for as long as the work bound allowed, with the fetch
    # and the terminate still waiting behind it. The cap leaves the lease its
    # last five minutes so the fetch below still has somewhere to run.
    _polllimit=$(( WORK_TIMEOUT + 240 ))
    # The lease starts before source transfer, which can consume minutes.
    # Using MINUTES again here silently restarted the lease clock.
    _lease_deadline=$(sed -n 's/^deadline_epoch=//p' "$LEASE_DIR/$POD_ID.lease")
    case "$_lease_deadline" in
        ''|*[!0-9]*) leg_die "Cannot read the armed lease deadline; refusing unbounded polling." ;;
    esac
    _leasecap=$(( _lease_deadline - $(date -u +%s) - 300 ))
    if [ "$_leasecap" -le 0 ]; then
        echo "Lease fetch reserve already reached; fetching partial artifacts."
        FETCH_RED=1
        return 0
    fi
    if [ "$_polllimit" -gt "$_leasecap" ]; then _polllimit=$_leasecap; fi
    leg_say "  remote pid $_rpid; polling every 30s, giving up after ${_polllimit}s"
    _pdeadline=$(( $(date -u +%s) + _polllimit ))
    _unreach=0
    while : ; do
        if [ "$(date -u +%s)" -ge "$_pdeadline" ]; then
            echo "    OUTER POLL DEADLINE reached (${_polllimit}s)."
            echo "    The body bounds itself with timeout(1) at ${WORK_TIMEOUT}s,"
            echo "    so getting here means either that bound did not hold (no"
            echo "    timeout(1) on the image, or no sentinel written) or the"
            echo "    box stopped answering and never came back. Fetching what"
            echo "    exists, then terminating."
            FETCH_RED=1
            break
        fi
        _st=$(leg_ssh "if [ -f /root/gemm_leg.done ]; then echo LEG_DONE;
                       elif kill -0 $_rpid 2>/dev/null; then echo LEG_RUNNING;
                       else echo LEG_GONE; fi" 2>/dev/null) || _st=""
        case "$_st" in
            *LEG_DONE*)
                leg_say "  the payload finished (its sentinel is on the box)"
                break ;;
            *LEG_RUNNING*)
                _unreach=0 ;;
            *LEG_GONE*)
                echo "    THE PAYLOAD PROCESS IS GONE AND WROTE NO SENTINEL."
                echo "    It was killed, or it died before its last line. What"
                echo "    is on the box is a PARTIAL run. The fetch below still"
                echo "    happens so the finding comes home, and this leg goes"
                echo "    red rather than reporting a clean column."
                FETCH_RED=1
                break ;;
            *)
                # AN UNANSWERED POLL IS NOT A DEAD RUN. The work is detached
                # from the ssh session on purpose, so a poll that fails is a
                # statement about the network and about nothing else. Say so
                # occasionally and keep going until the deadline.
                _unreach=$((_unreach + 1))
                if [ "$_unreach" = "1" ] || [ "$_unreach" = "10" ]; then
                    echo "    poll $_unreach: the box did not answer. The payload is"
                    echo "    DETACHED, so this says nothing about the run itself."
                    echo "    Retrying until the deadline."
                fi
                # DEVIATION 2292: after three unanswered polls, ask a neutral
                # host whether this machine has a network at all. Polling
                # continues either way -- the payload is detached and the link
                # may come back inside the lease -- but the log stops implying
                # the box is at fault when it is not.
                if [ "$_unreach" = "3" ] || [ "$_unreach" = "30" ] || [ "$_unreach" = "60" ]; then
                    if leg_uplink_down; then
                        echo "    THIS MACHINE HAS NO UPLINK. No neutral host answered"
                        echo "    either, so the silence is HERE, not on the box. The"
                        echo "    payload is detached and its own dead-man will end the"
                        echo "    box at the lease whatever this end does. Still polling"
                        echo "    in case the link returns before the lease expires."
                        UPLINK_FAULT=1
                    else
                        echo "    poll $_unreach: neutral hosts DO answer, so this"
                        echo "    machine has a network and the BOX is the silent end."
                    fi
                fi ;;
        esac
        sleep 30
    done
    leg_ssh 'cat /root/gemm_leg_console.log' > "$OUT/remote_console.log" 2>/dev/null \
        || echo "    could not read the remote console log"
    tail -5 "$OUT/remote_console.log" | sed 's/^/    /'
}

leg_fetch_e1dir() {
    # THE CARDS THE JUDGE READS. tools/e3_round_judge.sh wants one bootstrap
    # directory per machine under bench/results/e1/, so the box's lands
    # beside the Mac's with a name the judge's own label_of resolves to
    # $VLABEL. This is the phase8 payload's whole deliverable.
    _rd=$(sed -n 's/^e1dir=//p' "$OUT/remote/leg.txt" 2>/dev/null | tail -1)
    if [ -z "$_rd" ]; then
        # DEVIATION 864 -- ASK THE BOX BEFORE GIVING UP. leg.txt is written by
        # the remote body and arrives through the tar in leg_fetch, and either
        # of those can fail on its own while the bootstrap directory is
        # sitting on the pod, intact, one ssh away. This is the LAST MOMENT
        # that directory exists: the terminate is two steps below. Giving up
        # here threw away the entire deliverable of a paid leg because a small
        # text file did not come home.
        # The fallback is the one the remote body itself uses -- the newest
        # directory under bench/results/e1 -- and it is ANNOUNCED, because a
        # directory picked by mtime is a weaker claim than one the bootstrap
        # named in its own output.
        _rd=$(leg_ssh 'ls -dt /root/mojolearn/bench/results/e1/*/ 2>/dev/null | head -1' 2>/dev/null | tr -d "\r" | sed 's|/$||')
        if [ -n "$_rd" ]; then
            echo "  NO e1dir RECORDED in the box's leg.txt. Asked the box"
            echo "  directly and took the NEWEST directory under"
            echo "  bench/results/e1:"
            echo "    $_rd"
            echo "  That is an mtime guess and not the bootstrap's own answer."
            echo "  Read $E1_DEST/bootstrap.log to confirm it is this run's."
        else
            echo "  NO e1dir RECORDED, and the box has no directory under"
            echo "  bench/results/e1 either, so there is nothing to fetch for"
            echo "  the judge. Read $OUT/remote/bootstrap_console.log."
            return 1
        fi
    fi
    mkdir -p "$E1_DEST"
    # A PIPELINE'S STATUS IS ITS LAST COMMAND'S, so neither the remote tar
    # nor ssh can report a failure here. Check the RESULT instead.
    leg_ssh "cd '$_rd' && tar czf - ." | ( cd "$E1_DEST" && tar xzf - ) || true
    if [ -d "$E1_DEST/lanes" ] || [ -f "$E1_DEST/bootstrap.log" ]; then
        echo "  fetched $_rd"
        echo "       -> $E1_DEST"
    else
        echo "  FETCH FAILED for $_rd -- neither lanes/ nor bootstrap.log"
        echo "  arrived. It is still on the box, which is about to be"
        echo "  terminated, so read $OUT/remote/ for what did come home."
        return 1
    fi
    # COMMIT ATTRIBUTION ON A BOX WITH NO .git. e1_bootstrap.sh's provenance
    # step is `git rev-parse HEAD | tee commit.txt`, and this leg ships a
    # `git archive`, so on the pod that command writes an EMPTY commit.txt --
    # the same failure as the AMD leg whose commit.txt read "unknown" -- and
    # the judge's section 1 would read this column as MISSING. The sha is
    # written here from the sha this leg PINNED, and commit_provenance.txt
    # says so IN THE DIRECTORY, because a file that looks like git's output
    # and is not must say which it is. What it rests on is not a belief:
    # source_sha256 is compared at both ends in step 8.
    printf '%s\n' "$COMMIT" > "$E1_DEST/commit.txt"
    {
        echo "commit.txt in this directory was written by"
        echo "tools/gemm_remote_leg.sh --payload phase8, NOT by git on the box."
        echo
        echo "commit=$COMMIT_LINE"
        echo "vendor=$VENDOR"
        echo "remote_dir=$_rd"
        echo "pod=$POD_ID"
        echo
        echo "The box has no .git: the source arrives as 'git archive' at a"
        echo "pinned sha (see this leg's header for why a clone and a bundle"
        echo "were both rejected), so the bootstrap's own 'git rev-parse HEAD'"
        echo "wrote an empty file. The evidence that the box ran this commit"
        echo "is source_sha256.txt, computed with one recipe at both ends:"
        echo "  here:  $(cat "$OUT/source_sha256_local.txt" 2>/dev/null)"
        echo "  there: $(cat "$OUT/remote/source_sha256.txt" 2>/dev/null)"
    } > "$E1_DEST/commit_provenance.txt"
    return 0
}

leg_fetch() {
    mkdir -p "$OUT/remote"
    leg_ssh 'cd /root/gemm_leg_out && tar czf - .' | ( cd "$OUT/remote" && tar xzf - ) \
        || echo "  FETCH FAILED -- the remote log is /root/gemm_leg_out"
    # lane/r2-binding-cache: the Mac copies what the box uploaded to its
    # content address; the box never holds a credential that could.
    #
    # THE RELEASE BUILD RECORDS ITS UPLOADS ELSEWHERE. bindings/linux/
    # build_sets.sh writes them under <release-build>/build/bincache (its
    # MOJOLEARN_BINCACHE_OUT), not /root/gemm_leg_out/bincache, and this step
    # only ever looked at the latter: every campaign-7 leg from 0.8.16 to
    # 0.8.19 uploaded its bindings to the inbox and none was ever promoted,
    # so the next release leg missed all of them (75 of 75 at 0.8.19, the
    # same build_svm_host.sh key built twice). Both directories are promoted.
    if [ "${MOJOLEARN_BINCACHE:-1}" = 1 ]; then
        : > "$OUT/bincache_promote.log"
        for _bcd in "$OUT/remote/bincache" "$OUT/remote/release-build/build/bincache"; do
            [ -f "$_bcd/uploads.tsv" ] || continue
            sh tools/bincache_leg.sh promote "$_bcd" >> "$OUT/bincache_promote.log" 2>&1 || true
            echo "  $(tail -1 "$OUT/bincache_promote.log")"
        done
    fi
    if [ "$PAYLOAD" = "phase8" ]; then
        leg_fetch_e1dir || FETCH_RED=1
    fi
    # THE KEY LEAVES THE BOX BEFORE THE BOX DOES. Its only jobs -- letting an
    # operator self-terminate from the pod, and giving the ps check a pattern
    # file -- are both finished here. If the terminate below then fails, what
    # is left billing is a box with no credential on it rather than a box
    # with a live API key in a file.
    leg_ssh 'rm -f /root/.mojolearn-rp.key' > /dev/null 2>&1 \
        || echo "  could not remove the key file from the pod (it dies with the pod)"
    find "$OUT/remote" -mindepth 1 -maxdepth 1 | sed 's|.*/|    |'
}

# ---------------------------------------------------------------------------
# the dry run
# ---------------------------------------------------------------------------

R_PASS=0
R_FAIL=0
R_BLOCK=0
rok()  { R_PASS=$((R_PASS + 1)); printf '  ok    %s\n' "$1"; }
rbad() { R_FAIL=$((R_FAIL + 1)); printf '  FAIL  %s\n' "$1"; [ -n "${2:-}" ] && printf '        %s\n' "$2"; return 0; }
# TWO KINDS OF RED, KEPT APART ON PURPOSE. `rbad` means THIS SCRIPT is
# broken. `rblock` means the script is fine and the WORLD is not ready --
# a dirty tree, a live lease. Collapsing them into one number is how an
# operator learns to read "DRY RUN: RED" as "the tree is dirty again" and
# then walks past a real plumbing failure wearing the same word.
rblock() { R_BLOCK=$((R_BLOCK + 1)); printf '  BLOCK %s\n' "$1"; [ -n "${2:-}" ] && printf '        %s\n' "$2"; return 0; }

leg_rehearse() {
    echo
    echo "== dry run: every path except the paid ones =="
    echo "   A PATH THAT HAS NEVER RUN IS A PATH NOBODY HAS TESTED. This"
    echo "   repository has four separate scars from guard bugs that were"
    echo "   found only by running the guard, so these are executed on every"
    echo "   dry run rather than described in a comment."
    echo

    _layout_fixture="$TMPD/layout-artifact-fixture"
    mkdir -p "$_layout_fixture"
    printf 'layout_exit=0\n' > "$_layout_fixture/leg.txt"
    : > "$_layout_fixture/layout-console.log"
    if leg_layout_artifacts "$_layout_fixture"; then
        rok "LAYOUT1 a fetched empty console with successful status is valid"
    else
        rbad "LAYOUT1 a fetched empty console with successful status is valid"
    fi
    rm "$_layout_fixture/layout-console.log"
    if leg_layout_artifacts "$_layout_fixture" >/dev/null 2>&1; then
        rbad "LAYOUT2 a missing console is refused"
    else
        rok "LAYOUT2 a missing console is refused"
    fi
    : > "$_layout_fixture/layout-console.log"
    printf 'layout_exit=1\n' > "$_layout_fixture/leg.txt"
    if leg_layout_artifacts "$_layout_fixture" >/dev/null 2>&1; then
        rbad "LAYOUT3 a failed payload is refused even with a console"
    else
        rok "LAYOUT3 a failed payload is refused even with a console"
    fi
    rm "$_layout_fixture/leg.txt"
    if leg_layout_artifacts "$_layout_fixture" >/dev/null 2>&1; then
        rbad "LAYOUT4 a missing payload status is refused"
    else
        rok "LAYOUT4 a missing payload status is refused"
    fi

    # -- A. argument validation ---------------------------------------------
    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" walrus 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "exactly 'nvidia' or 'amd'"; then
        rok "A1 an unknown vendor is refused by name (exit 2)"
    else
        rbad "A1 an unknown vendor is refused by name" "got exit $_rc"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia amd 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "two vendors given"; then
        rok "A2 two vendors in one leg are refused"
    else
        rbad "A2 two vendors in one leg are refused" "got exit $_rc"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --rent --minutes 90 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "HARD CAP"; then
        rok "A3 --minutes 90 is refused before anything else is checked"
    else
        rbad "A3 --minutes 90 is refused" "got exit $_rc: $_out"
    fi

    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE MOJOLEARN_NVIDIA_CAMPAIGN MOJOLEARN_KNN_LAYOUT_ONLY; MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --rent 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "RUNPOD_API_KEY"; then
        rok "A4 --rent without a key refuses and rents nothing"
    else
        rbad "A4 --rent without a key refuses" "got exit $_rc: $_out"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 MOJOLEARN_NVIDIA_CAMPAIGN=0 MOJOLEARN_KNN_LAYOUT_ONLY=1 "$0" amd --payload mamba 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "1" ] && echo "$_out" | grep -q 'KNN layout-only requires nvidia'; then
        rok "A4-layout-vendor layout-only refuses AMD"
    else
        rbad "A4-layout-vendor layout-only refuses AMD" "got exit $_rc: $_out"
    fi
    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 MOJOLEARN_NVIDIA_CAMPAIGN=0 MOJOLEARN_KNN_LAYOUT_ONLY=1 "$0" nvidia --payload gemm 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "1" ] && echo "$_out" | grep -q 'KNN layout-only requires nvidia'; then
        rok "A4-layout-payload layout-only refuses a non-mamba transport"
    else
        rbad "A4-layout-payload layout-only refuses a non-mamba transport" "got exit $_rc: $_out"
    fi
    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 MOJOLEARN_NVIDIA_CAMPAIGN=1 MOJOLEARN_KNN_LAYOUT_ONLY=1 "$0" nvidia --payload mamba 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "1" ] && echo "$_out" | grep -q 'cannot run alongside'; then
        rok "A4-layout-conflict layout-only refuses NVIDIA campaign"
    else
        rbad "A4-layout-conflict layout-only refuses NVIDIA campaign" "got exit $_rc: $_out"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --payload lanes 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "unknown payload"; then
        rok "A5 an unknown payload is refused by name (exit 2)"
    else
        rbad "A5 an unknown payload is refused by name" "got exit $_rc: $_out"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --payload phase8 --column-sweep 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "column-sweep belongs to the gemm payload"; then
        rok "A6 --column-sweep is refused under phase8 rather than ignored"
    else
        rbad "A6 --column-sweep is refused under phase8" "got exit $_rc: $_out"
    fi

    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --payload phase8 --local-card /tmp/nope.card 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "local-card belongs to the gemm payload"; then
        rok "A7 --local-card is refused under phase8 rather than ignored"
    else
        rbad "A7 --local-card is refused under phase8" "got exit $_rc: $_out"
    fi

    # -- B. the interlock ---------------------------------------------------
    # `trap - EXIT` first: leg_create_pod refuses by calling leg_die, and a
    # shell that runs EXIT traps inside ( ) would otherwise delete this dry
    # run's temp directory out from under the checks that follow.
    _out=$( ( trap - EXIT; MOJOLEARN_GEMM_LEG_REHEARSAL=1
              export MOJOLEARN_GEMM_LEG_REHEARSAL
              leg_create_pod 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "INTERLOCK"; then
        rok "B1 the paid call is fenced: a rehearsal child cannot create a pod"
    else
        rbad "B1 the paid call is fenced" "got exit $_rc: $_out"
    fi

    # -- C. the guard's refusal paths (the real guard, no pod) --------------
    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh arm gemm-dryrun-pod "dry target" 60 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "REFUSING to arm"; then
        rok "C1 runpod_guard.sh arm REFUSES without a key"
    else
        rbad "C1 runpod_guard.sh arm REFUSES without a key" "got exit $_rc: $_out"
    fi

    _out=$(tools/runpod_guard.sh check gemm-dryrun-no-such-pod 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "NO LEASE"; then
        rok "C2 runpod_guard.sh check calls an unknown pod UNGUARDED"
    else
        rbad "C2 runpod_guard.sh check on an unknown pod" "got exit $_rc: $_out"
    fi

    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh reap --force gemm-dryrun-no-such-pod 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "reap needs RUNPOD_API_KEY"; then
        rok "C3 runpod_guard.sh reap refuses without a key"
    else
        rbad "C3 runpod_guard.sh reap refuses without a key" "got exit $_rc: $_out"
    fi

    # C4 IS THE CHECK THAT FOUND THE PIPELINE BUG. leg_arm used to indent the
    # guard's output with `| sed`, so its status was SED's and a refusal read
    # as a successful arm -- rule 1 defeated by an indent, invisible until
    # something ran it.
    # POD_ID and SSH_TARGET are set INSIDE the subshell on purpose: the
    # rehearsal must not leave a fake pod id where the teardown can see it.
    # shellcheck disable=SC2030
    _out=$( ( trap - EXIT; unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE
              POD_ID=gemm-dryrun-pod; SSH_TARGET="dry target"
              leg_arm 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" != "0" ] && echo "$_out" | grep -q "ARM REFUSED"; then
        rok "C4 leg_arm turns the guard's refusal into a refusal, not a pass"
    else
        rbad "C4 leg_arm propagates the guard's refusal" "IT DID NOT. Work would start on an unguarded box. got exit $_rc"
    fi

    # C5-C11 ARE THE GUARD'S TWO CLOSED DEFECTS, PROVED. Both lived on the
    # paid path, so both are exercised here against no pod and no API: a
    # fabricated lease directory (MOJOLEARN_LEASE_DIR), a `--dry-run` reap
    # that calls nothing, and stub `ssh` / `curl` that record their own argv
    # instead of connecting. Every one of them has an ACCEPT case beside the
    # refusal, because a guard that refuses everything passes a test that
    # only feeds it the bad case.
    _cfake="rpa_FAKE_KEY_FOR_REHEARSAL_0000"
    ( umask 077; printf '%s' "$_cfake" > "$TMPD/cfake.key" )

    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh reap --force 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "would terminate EVERY"; then
        rok "C5 'reap --force' with no pod id is REFUSED (it used to reap every lease)"
    else
        rbad "C5 'reap --force' with no pod id is refused" "got exit $_rc: $_out"
    fi

    # THE ACCEPT CASE FOR C5: the same command WITH --all must get PAST the
    # form check and die at the key gate instead. Without this, a reap that
    # refused every invocation would pass C5.
    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh reap --force --all 2>&1 ) ) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "reap needs RUNPOD_API_KEY"; then
        rok "C5b 'reap --force --all' is ACCEPTED by the form check (it stops at the key)"
    else
        rbad "C5b the reap-everything form is still reachable by name" "got exit $_rc: $_out"
    fi

    _out=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh reap --wat 2>&1 ) ) && _rc=0 || _rc=$?
    _out2=$( ( unset RUNPOD_API_KEY MOJOLEARN_RUNPOD_KEY_FILE; tools/runpod_guard.sh reap podA podB 2>&1 ) ) && _rc2=0 || _rc2=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "unknown option" \
       && [ "$_rc2" = "2" ] && echo "$_out2" | grep -q "two pod ids"; then
        rok "C6 reap refuses an unknown option and two pod ids, both by name"
    else
        rbad "C6 reap's argument validation" "unknown-option: exit $_rc; two-ids: exit $_rc2"
    fi

    # The fabricated lease directory. `gemm-dry-zbroken` sorts LAST on
    # purpose: the inheritance bug it tests can only show when a READABLE
    # lease was sourced before it.
    _ld="$TMPD/leases"
    rm -rf "$_ld"; mkdir -p "$_ld"
    _nowe=$(date -u +%s)
    printf "pod='gemm-dry-expired'\ntarget='-p 1 root@nowhere'\narmed_utc='x'\ndeadline_epoch=%s\nminutes=60\n" \
        "$((_nowe - 600))" > "$_ld/gemm-dry-expired.lease"
    printf "pod='gemm-dry-live'\ntarget='-p 2 root@nowhere'\narmed_utc='x'\ndeadline_epoch=%s\nminutes=60\n" \
        "$((_nowe + 3600))" > "$_ld/gemm-dry-live.lease"
    printf "# truncated lease: it names no pod and no deadline\nminutes=60\n" \
        > "$_ld/gemm-dry-zbroken.lease"

    _out=$(MOJOLEARN_LEASE_DIR="$_ld" tools/runpod_guard.sh reap --force gemm-dry-live --dry-run 2>&1) && _rc=0 || _rc=$?
    if echo "$_out" | grep -q "WOULD TERMINATE gemm-dry-live" \
       && ! echo "$_out" | grep -q "gemm-dry-expired"; then
        rok "C7 'reap --force <pod-id>' terminates THAT POD AND NOTHING ELSE"
    else
        rbad "C7 the pod id scopes the reap" "IT DID NOT. Other lanes' boxes are in range of this command. got: $_out"
    fi

    _out=$(MOJOLEARN_LEASE_DIR="$_ld" tools/runpod_guard.sh reap --force --all --dry-run 2>&1) && _rc=0 || _rc=$?
    if echo "$_out" | grep -q "WOULD TERMINATE gemm-dry-live" \
       && echo "$_out" | grep -q "WOULD TERMINATE gemm-dry-expired"; then
        rok "C7b '--force --all' still selects every lease (the scoping is not just always-one)"
    else
        rbad "C7b --force --all selects every lease" "got: $_out"
    fi

    _out=$(MOJOLEARN_LEASE_DIR="$_ld" tools/runpod_guard.sh reap --dry-run 2>&1) && _rc=0 || _rc=$?
    if echo "$_out" | grep -q "WOULD TERMINATE gemm-dry-expired" \
       && echo "$_out" | grep -q "leaving gemm-dry-live alone"; then
        rok "C8 a plain reap takes the EXPIRED lease and leaves the live one alone"
    else
        rbad "C8 a plain reap is expiry-scoped" "got: $_out"
    fi

    _n=$(MOJOLEARN_LEASE_DIR="$_ld" tools/runpod_guard.sh reap --force --all --dry-run 2>&1 \
         | grep -c 'WOULD TERMINATE gemm-dry-live' || true)
    _out=$(MOJOLEARN_LEASE_DIR="$_ld" tools/runpod_guard.sh reap --force --all --dry-run 2>&1) && _rc=0 || _rc=$?
    if [ "${_n:-0}" = "1" ] && echo "$_out" | grep -q "SKIPPING unreadable lease"; then
        rok "C9 a truncated lease file is SKIPPED and does not inherit the previous pod"
    else
        rbad "C9 a truncated lease cannot make the reap terminate the wrong pod" "gemm-dry-live was selected ${_n:-0} time(s) and it must be exactly 1. The lease file is '.'-sourced into the loop's own shell, so an unreadable one inherits the previous iteration's pod and this loop DELETES what \$pod names."
    fi

    # C10: THE KEY DOES NOT REACH THE POD IN AN ARGV. A stub `ssh` records
    # its own argv and its stdin and answers what the guard greps for. The
    # guard is invoked with stdin on /dev/null so the stub's second `cat`
    # cannot block; the credential push makes its own pipe.
    _sd="$TMPD/stub"; rm -rf "$_sd"; mkdir -p "$_sd"
    _rec="$TMPD/rec"; rm -rf "$_rec"; mkdir -p "$_rec"
    {
        echo '#!/bin/sh'
        echo '# stub ssh for the dry run: records argv and stdin, connects to nothing.'
        echo "printf '%s\n' \"\$@\" >> $_rec/argv.txt"
        echo "cat >> $_rec/stdin.bin"
        echo 'echo CREDENTIAL_ON_POD'
        echo 'echo "WATCHDOG_ARMED pid=4242 secs=3600"'
    } > "$_sd/ssh"
    chmod 700 "$_sd/ssh"
    _ld2="$TMPD/leases2"; rm -rf "$_ld2"; mkdir -p "$_ld2"
    ( trap - EXIT
      PATH="$_sd:$PATH"; export PATH
      RUNPOD_API_KEY="$_cfake"; export RUNPOD_API_KEY
      MOJOLEARN_LEASE_DIR="$_ld2"; export MOJOLEARN_LEASE_DIR
      tools/runpod_guard.sh arm gemm-dry-armpod "-p 9 root@nowhere" 60
    ) > "$TMPD/c10.out" 2>&1 < /dev/null || true
    if [ ! -s "$_rec/argv.txt" ]; then
        rbad "C10 the key never enters an ssh argv" "THE STUB RECORDED NOTHING. The check proved nothing: $(head -3 "$TMPD/c10.out")"
    elif ! grep -q 'gemm-dry-armpod' "$_rec/argv.txt"; then
        rbad "C10 the key never enters an ssh argv" "the recorded argv does not even name the pod, so it is not the arm's argv"
    elif ! grep -q -F -f "$TMPD/cfake.key" "$_rec/stdin.bin" 2>/dev/null; then
        rbad "C10 the key reaches the pod on STDIN" "IT DID NOT. Either the credential push did not run or it sent something else."
    elif grep -q -F -f "$TMPD/cfake.key" "$_rec/argv.txt"; then
        rbad "C10 the key never enters an ssh argv" "THE KEY IS IN THE ARM'S ARGV. Anything running ps on the pod can read it, and so can anything on this Mac."
    else
        rok "C10 arm: the key travels on ssh STDIN and appears in NO argv, on either machine"
    fi

    # C11: the same property for the guard's own DELETE. A stub `curl`
    # records its argv and copies whatever `-K` pointed at, so the test can
    # see both halves: the config carries the key, the command line does not.
    {
        echo '#!/bin/sh'
        echo '# stub curl for the dry run: records argv and the -K config, calls nothing.'
        echo "printf '%s\n' \"\$@\" >> $_rec/curl_argv.txt"
        echo 'prev=""'
        echo 'for a in "$@"; do'
        echo "  if [ \"\$prev\" = \"-K\" ]; then cat \"\$a\" >> $_rec/curl_config.txt; fi"
        echo '  prev="$a"'
        echo 'done'
        echo 'exit 0'
    } > "$_sd/curl"
    chmod 700 "$_sd/curl"
    _ld3="$TMPD/leases3"; rm -rf "$_ld3"; mkdir -p "$_ld3"
    printf "pod='gemm-dry-reappod'\ntarget='-p 3 root@nowhere'\narmed_utc='x'\ndeadline_epoch=%s\nminutes=60\n" \
        "$((_nowe - 60))" > "$_ld3/gemm-dry-reappod.lease"
    ( trap - EXIT
      PATH="$_sd:$PATH"; export PATH
      RUNPOD_API_KEY="$_cfake"; export RUNPOD_API_KEY
      MOJOLEARN_LEASE_DIR="$_ld3"; export MOJOLEARN_LEASE_DIR
      tools/runpod_guard.sh reap --force gemm-dry-reappod
    ) > "$TMPD/c11.out" 2>&1 < /dev/null || true
    if [ ! -s "$_rec/curl_argv.txt" ]; then
        rbad "C11 the key never enters curl's argv" "THE STUB RECORDED NOTHING, so the check proved nothing: $(head -3 "$TMPD/c11.out")"
    elif ! grep -q -F -f "$TMPD/cfake.key" "$_rec/curl_config.txt" 2>/dev/null; then
        rbad "C11 the reap's curl config carries the key" "IT DOES NOT, so -K would send no auth and every terminate would 401"
    elif grep -q -F -f "$TMPD/cfake.key" "$_rec/curl_argv.txt"; then
        rbad "C11 the key never enters curl's argv" "THE KEY IS IN curl's COMMAND LINE on this machine"
    else
        rok "C11 reap: the key is in a 0600 curl config and in NO argv"
    fi

    # -- D and E belong to the gemm payload: leg_require_identical and
    # leg_diff_cards are on ITS path and not on phase8's, where the mode
    # read-back is per lane (group P) and the judge does the diffing, and
    # not on speed's, which has no card and asserts the OPPOSITE mode --
    # `leg_require_identical` would refuse every log a speed leg produces,
    # correctly, because a FAST banner is exactly what that payload wants.
    if [ "$PAYLOAD" = "speed" ] || [ "$PAYLOAD" = "mamba" ]; then
        rok "D/E skipped: the $PAYLOAD payload has no gemm card"
    fi
    if [ "$PAYLOAD" != "phase8" ] && [ "$PAYLOAD" != "speed" ] && [ "$PAYLOAD" != "mamba" ]; then

    # -- D. the contamination guard -----------------------------------------
    printf '== bench/gemm_card_main.mojo [FAST] ==\nstages: 60 over 20 shapes; 0 skipped\n' > "$TMPD/fast.log"
    if leg_require_identical "$TMPD/fast.log" "rehearsal" > "$TMPD/d1.out" 2>&1; then
        rbad "D1 a [FAST] banner is rejected" "it was ACCEPTED, which means every card this leg produces could be the wrong arithmetic"
    else
        if grep -q CONTAMINATED "$TMPD/d1.out"; then
            rok "D1 a [FAST] banner is rejected as CONTAMINATED"
        else
            rbad "D1 a [FAST] banner is rejected" "rejected, but not with the contamination message"
        fi
    fi

    printf 'warning: something\nstages: 60\n' > "$TMPD/nobanner.log"
    if leg_require_identical "$TMPD/nobanner.log" "rehearsal" > "$TMPD/d2.out" 2>&1; then
        rbad "D2 a log with no banner is rejected" "it was ACCEPTED"
    else
        if grep -q '<no banner>' "$TMPD/d2.out"; then
            rok "D2 a log with no banner is rejected and says so"
        else
            rbad "D2 a log with no banner" "rejected without naming the missing banner"
        fi
    fi

    printf '== bench/gemm_card_main.mojo [IDENTICAL] ==\n' > "$TMPD/ident.log"
    if leg_require_identical "$TMPD/ident.log" "rehearsal" > /dev/null 2>&1; then
        rok "D3 an [IDENTICAL] banner is accepted (the guard is not just always-red)"
    else
        rbad "D3 an [IDENTICAL] banner is accepted" "it was rejected"
    fi

    if leg_require_identical "$TMPD/does-not-exist.log" "rehearsal" > "$TMPD/d4.out" 2>&1; then
        rbad "D4 a missing log is rejected" "it was ACCEPTED"
    else
        rok "D4 a missing log is rejected"
    fi

    if leg_require_file "$TMPD/no-such.card" "rehearsal" > /dev/null 2>&1; then
        rbad "D5 a missing card is rejected" "it was ACCEPTED"
    else
        rok "D5 a missing card is rejected"
    fi

    # -- E. the differ plumbing, both outcomes -------------------------------
    if [ -s "$LOCAL_CARD" ]; then
        cp "$LOCAL_CARD" "$TMPD/synth_same.card"
        if leg_diff_cards "$LOCAL_CARD" "$TMPD/synth_same.card" "$TMPD/diff_same.txt" > "$TMPD/e1.out" 2>&1; then
            rok "E1 a synthetic remote card equal to the local one reports NO DIVERGENCE"
        else
            rbad "E1 equal cards report no divergence" "$(tail -3 "$TMPD/e1.out")"
        fi

        _tag=$(awk -F'\t' '!/^#/ && NF==5 { c++; if (c==3) { print $2; exit } }' "$LOCAL_CARD")
        awk -F'\t' -v OFS='\t' '
            !/^#/ && NF==5 { c++; if (c==3) { $5 = ($5 ~ /^0/ ? "1" : "0") substr($5,2) } }
            { print }' "$LOCAL_CARD" > "$TMPD/synth_diff.card"
        if leg_diff_cards "$LOCAL_CARD" "$TMPD/synth_diff.card" "$TMPD/diff_planted.txt" > "$TMPD/e2.out" 2>&1; then
            rbad "E2 a planted divergence is caught" "THE DIFF CAME BACK GREEN. The differ plumbing is inert and no red this leg can produce means anything."
        else
            if grep -q "FIRST DIVERGING STAGE: $_tag" "$TMPD/e2.out"; then
                rok "E2 a planted divergence at '$_tag' is caught and NAMED"
            else
                rbad "E2 a planted divergence is named" "caught, but the reported stage was not $_tag"
            fi
        fi
        # E3: A CARD THE DIFFER CANNOT READ IS NOT A DIVERGENCE. Exit 2 is
        # a parse or dump-integrity failure and it VOIDS the report. The
        # first version of leg_diff_cards read every non-zero status as
        # "they diverge", which would have filed an unreadable card as a
        # cross-vendor finding.
        awk -F'\t' -v OFS='\t' '
            !/^#/ && NF==5 { c++; if (c==2) { $5 = "not-a-hash" } }
            { print }' "$LOCAL_CARD" > "$TMPD/synth_unreadable.card"
        leg_diff_cards "$LOCAL_CARD" "$TMPD/synth_unreadable.card" \
            "$TMPD/diff_unreadable.txt" > "$TMPD/e3.out" 2>&1 && _rc=0 || _rc=$?
        if [ "$_rc" = "2" ] && grep -q "COULD NOT READ" "$TMPD/e3.out"; then
            rok "E3 a card the differ cannot parse is called UNREADABLE, not divergent"
        else
            rbad "E3 an unparseable card is not reported as a divergence" "got exit $_rc: $(head -3 "$TMPD/e3.out")"
        fi

        # E4: a side that emitted a different number of launch-geometry
        # blocks is a bigger finding than any hash, and it must not be
        # reported as a stage divergence.
        { cat "$LOCAL_CARD"; grep -v '^#' "$LOCAL_CARD"; } > "$TMPD/synth_blocks.card"
        leg_diff_cards "$LOCAL_CARD" "$TMPD/synth_blocks.card" \
            "$TMPD/diff_blocks.txt" > "$TMPD/e4.out" 2>&1 && _rc=0 || _rc=$?
        if [ "$_rc" != "0" ] && grep -q "BLOCK COUNT MISMATCH" "$TMPD/e4.out"; then
            rok "E4 a block-count mismatch is named, not read as a divergence"
        else
            rbad "E4 a block-count mismatch is named" "got exit $_rc: $(head -3 "$TMPD/e4.out")"
        fi
    else
        rbad "E1/E2/E3/E4 the differ plumbing" "no local card to rehearse against"
    fi

    fi

    # -- F. the remote body --------------------------------------------------
    COMMIT="${COMMIT:-0000000}"
    if leg_build_remote_body > "$TMPD/f1.out" 2>&1; then
        rok "F1 the remote body substitutes cleanly and passes a POSIX sh check"
    else
        rbad "F1 the remote body is built and syntax-checked" "$(cat "$TMPD/f1.out")"
    fi
    # SABOTAGE: prove the placeholder check is not inert. A guard that has
    # never fired is a guard nobody has any reason to believe.
    printf '\n# @LEFTOVER@\n' >> "$OUT/remote_body.sh"
    if grep -q '@[A-Z][A-Z_]*@' "$OUT/remote_body.sh"; then
        rok "F2 the leftover-placeholder detector sees a planted @LEFTOVER@"
    else
        rbad "F2 the leftover-placeholder detector" "it did not see a planted placeholder"
    fi
    sed '$d' "$OUT/remote_body.sh" > "$TMPD/rb" && mv "$TMPD/rb" "$OUT/remote_body.sh"

    # F3: the poll loop's sentinel, proved against a body that stopped
    # writing it. Without this the leg would wait out its outer deadline and
    # then call a complete run partial -- a false finding about the box,
    # printed with the same confidence as a true one.
    cp "$OUT/remote_body.sh" "$TMPD/body.keep3"
    grep -v 'gemm_leg.done' "$TMPD/body.keep3" > "$OUT/remote_body.sh"
    if ( trap - EXIT; leg_check_remote_body ) > "$TMPD/f3.out" 2>&1; then
        rbad "F3 a body that writes no completion sentinel is refused" "IT WAS ACCEPTED. Every leg would poll to its outer deadline and then report a finished run as cut off."
    elif grep -q 'never writes /root/gemm_leg.done' "$TMPD/f3.out"; then
        rok "F3 a body that stopped writing the poll sentinel is refused, by name"
    else
        rbad "F3 a body with no sentinel is refused BY NAME" "it was refused for another reason: $(head -2 "$TMPD/f3.out")"
    fi
    cp "$TMPD/body.keep3" "$OUT/remote_body.sh"

    # -- M. the dead-man (DEVIATION 862) -------------------------------------
    # It is armed BEFORE the create call and it is the ONLY guard covering the
    # window before the on-pod watchdog exists, so it gets what the guard
    # itself gets: composed for real, syntax-checked, proved to keep the key
    # out of every argv, and then RUN against stub `curl` and stub `sleep` so
    # the DELETE it would issue is RECORDED rather than assumed. A guard that
    # has never fired is a guard nobody has any reason to believe.
    _dm="$TMPD/deadman"; rm -rf "$_dm"
    if ( trap - EXIT; RUNPOD_API_KEY="$_cfake"
         leg_write_deadman "$_dm" 0 mojolearn-gemm-dry-podname ) > "$TMPD/m1.out" 2>&1; then
        rok "M1 the dead-man composes, substitutes cleanly and passes sh -n"
    else
        rbad "M1 the dead-man is built and syntax-checked" "$(cat "$TMPD/m1.out")"
    fi

    if [ ! -f "$_dm/deadman.sh" ]; then
        rbad "M2 the dead-man's key is in a 0600 config and in no script" "no dead-man script was composed at all"
    elif ! grep -q -F -f "$TMPD/cfake.key" "$_dm/curlrc" 2>/dev/null; then
        rbad "M2 the dead-man's curl config carries the key" "IT DOES NOT, so every DELETE it issues would 401. It would fire and fail, which is the worst kind of guard."
    elif grep -q -F -f "$TMPD/cfake.key" "$_dm/deadman.sh"; then
        rbad "M2 the key is NOT in the dead-man's script" "THE KEY IS IN THE SCRIPT ITSELF -- a file that outlives this process by design, sitting next to the pod name it is for."
    else
        rok "M2 the dead-man's key is in a 0600 curl config, and in no script and no argv"
    fi

    if [ -f "$_dm/deadman.sh" ]; then
        printf '# @LEFTOVER@\n' >> "$_dm/deadman.sh"
        if grep -q '@[A-Z][A-Z0-9_]*@' "$_dm/deadman.sh"; then
            rok "M3 the dead-man's leftover-placeholder detector sees a planted @LEFTOVER@"
        else
            rbad "M3 the dead-man's placeholder detector is not inert" "it did not see a planted placeholder. A missed @SECS@ would leave the guard sleeping on a literal string, which is to say not guarding."
        fi
        sed '$d' "$_dm/deadman.sh" > "$TMPD/dmrb" && mv "$TMPD/dmrb" "$_dm/deadman.sh"
        chmod 700 "$_dm/deadman.sh"
    fi

    # M4: RUN IT. `sleep` and `curl` are stubs, so it waits for nothing and
    # calls nothing, but every other line is the real one -- the id file it
    # reads, the two DELETE urls it walks, and the credential it removes on
    # the way out.
    {
        echo '#!/bin/sh'
        echo '# stub sleep for the dry run: the dead-man must not actually wait.'
        echo 'exit 0'
    } > "$_sd/sleep"
    chmod 700 "$_sd/sleep"
    : > "$_rec/curl_argv.txt"; : > "$_rec/curl_config.txt"
    printf '%s\n' "gemm-dry-deadpod" > "$_dm/pod_id.txt"
    ( trap - EXIT
      PATH="$_sd:$PATH"; export PATH
      sh "$_dm/deadman.sh" ) > "$TMPD/m4.out" 2>&1 || true
    if ! grep -q 'gemm-dry-deadpod' "$_rec/curl_argv.txt" 2>/dev/null; then
        rbad "M4 the dead-man DELETEs the pod it was armed for" "IT CALLED NOTHING NAMING THAT POD. An armed dead-man that issues no DELETE is a lease file with nothing behind it: $(head -3 "$TMPD/m4.out")"
    elif ! grep -qx 'DELETE' "$_rec/curl_argv.txt"; then
        rbad "M4 the dead-man issues a DELETE" "it called curl for that pod, but not with -X DELETE"
    elif grep -q -F -f "$TMPD/cfake.key" "$_rec/curl_argv.txt"; then
        rbad "M4 the key never enters the dead-man's curl argv" "THE KEY IS IN A COMMAND LINE that, unlike this leg, lives for the whole lease."
    elif ! grep -q -F -f "$TMPD/cfake.key" "$_rec/curl_config.txt" 2>/dev/null; then
        rbad "M4 the dead-man's -K config carries the key at the moment it fires" "it does not, so the DELETE would 401"
    elif [ -f "$_dm/curlrc" ]; then
        rbad "M4 the dead-man removes its credential when it fires" "the 0600 curl config is still on disk after the only job it existed for"
    else
        rok "M4 the dead-man fires: DELETEs its pod by id on both endpoints, keeps the key out of every argv, and removes the credential afterwards"
    fi
    rm -f "$_sd/sleep"

    # M5: THE BY-NAME PATH, WHICH M4 DOES NOT REACH. M4 plants an id file, so
    # it walks the DELETE straight away; the branch that matters most is the
    # other one -- no id, because the create response was unreadable. That is
    # the leg-10 shape exactly (tools/e2_remote_leg.sh: a droplet created, a
    # body nobody could parse, an orphan found by hand nineteen minutes
    # later). Its parser is a separate file for this reason, so it can be fed
    # a planted listing here without an API and without a pod.
    printf '%s' '{"items":[{"id":"other-lane-pod","name":"mojolearn-e2-nv"},{"id":"gemm-dry-bynamepod","name":"mojolearn-gemm-dry-podname"}]}' \
        > "$TMPD/m5_pods.json"
    _m5=$("$PY" "$_dm/byname.py" "$TMPD/m5_pods.json" mojolearn-gemm-dry-podname 2>&1)
    if [ "$_m5" = "gemm-dry-bynamepod" ]; then
        rok "M5 the dead-man's by-name lookup finds ITS pod and no other lane's"
    else
        rbad "M5 the by-name lookup selects this leg's pod only" "it returned '$_m5' and it must be exactly 'gemm-dry-bynamepod'. This is the branch that runs when the create response was unparseable, which is the one case an id-keyed guard cannot cover -- and a lookup that over-matches would terminate another lane's box."
    fi

    # -- P. the phase8 payload -----------------------------------------------
    if [ "$PAYLOAD" = "phase8" ]; then
        # P1 IS THE ONE THAT KEEPS THE REST HONEST: every check below reads
        # $LANES, and a lane list that quietly fell back to a literal would
        # make all of them pass while the newest lane went unchecked.
        # CONTINUATION-AWARE since 2026-08-29. This was a single-line `sed`
        # and the judge's lane loop grew past one line when the list went from
        # 7 lanes to 23 -- so the extraction returned EMPTY and this guard went
        # red. That is the guard working: an empty extraction is precisely the
        # "quietly fell back to a literal" case it exists to catch. Join the
        # backslash continuations first, then match.
        _raw=$(awk '
            /^for lane in/ { buf = $0; while (buf ~ /\\$/) { sub(/\\$/, "", buf); getline nxt; buf = buf nxt } print buf; exit }
        ' tools/e3_round_judge.sh | sed -n 's/^for lane in \(.*\); do$/\1/p' | tr -s ' ')
        if [ -n "$_raw" ] && echo " $_raw " | grep -q ' mamba '; then
            rok "P1 the lane list is READ OUT OF tools/e3_round_judge.sh ($_raw)"
        else
            rbad "P1 the lane list comes from the judge, not a copy" "the extraction returned '$_raw', so the leg would use a literal list that goes stale the next time a lane is added"
        fi

        # P2: the fetched directory's NAME is what the judge labels the
        # column from, and this asks the judge's OWN label_of rather than a
        # copy of its patterns.
        _lo=$(sed -n '/^label_of() {/,/^}/p' tools/e3_round_judge.sh)
        if [ -n "$_lo" ]; then
            _got=$( eval "$_lo"; label_of "$E1_DEST" )
            if [ "$_got" = "$VLABEL" ]; then
                rok "P2 the judge's own label_of reads $(basename "$E1_DEST") as $_got"
            else
                rbad "P2 the fetched directory is labelled $VLABEL by the judge" "label_of said '$_got'. The column would be judged under the wrong name."
            fi
        else
            rbad "P2 label_of could not be read out of tools/e3_round_judge.sh" "the naming of $E1_DEST is then unverified"
        fi

        _p8="$TMPD/p8"
        rm -rf "$_p8"; mkdir -p "$_p8/lanes"
        printf '# format: mojolearn-identity-trace v1\n0\tp8.in.a\tf32\t4\t0123456789abcdef\n' \
            > "$_p8/lanes/gemm.identical.card"

        printf '== bench/gemm_card_main.mojo [IDENTICAL] ==\n' > "$_p8/lanes/gemm.identical.log"
        if ( trap - EXIT; E1_DEST="$_p8"; LANES="gemm"; leg_phase8_artifacts ) > "$TMPD/p3.out" 2>&1; then
            if grep -q 'mode read back from the run = \[IDENTICAL\]' "$TMPD/p3.out"; then
                rok "P3 a lane whose run reports [IDENTICAL] is accepted (the guard is not just always-red)"
            else
                rbad "P3 an [IDENTICAL] lane is accepted and says so" "$(head -3 "$TMPD/p3.out")"
            fi
        else
            rbad "P3 an [IDENTICAL] lane is accepted" "it was rejected: $(head -3 "$TMPD/p3.out")"
        fi

        printf '== bench/gemm_card_main.mojo [FAST] ==\n' > "$_p8/lanes/gemm.identical.log"
        if ( trap - EXIT; E1_DEST="$_p8"; LANES="gemm"; leg_phase8_artifacts ) > "$TMPD/p4.out" 2>&1; then
            rbad "P4 an IDENTICAL card whose run reports [FAST] is caught" "IT WAS ACCEPTED. Every card this payload brings home could be the wrong arithmetic."
        else
            if grep -q CONTAMINATED "$TMPD/p4.out"; then
                rok "P4 an IDENTICAL card whose run reports [FAST] is CONTAMINATED"
            else
                rbad "P4 a [FAST] lane is rejected" "rejected, but not with the contamination message"
            fi
        fi

        printf 'warning: something, and no mode line anywhere\n' > "$_p8/lanes/gemm.identical.log"
        if ( trap - EXIT; E1_DEST="$_p8"; LANES="gemm"; leg_phase8_artifacts ) > "$TMPD/p5.out" 2>&1; then
            if grep -q UNWITNESSED "$TMPD/p5.out"; then
                rok "P5 a lane with no banner is called UNWITNESSED, not passed and not failed (linkage and mamba are both like this)"
            else
                rbad "P5 an unwitnessed lane is named" "accepted without saying the mode was never witnessed"
            fi
        else
            rbad "P5 an unwitnessed lane is reported, not failed" "it was treated as red; linkage and mamba would make every leg red"
        fi

        if ( trap - EXIT; E1_DEST="$_p8"; LANES="cd"; leg_phase8_artifacts ) > "$TMPD/p6.out" 2>&1; then
            rbad "P6 a lane with no card at all is caught" "IT WAS ACCEPTED"
        else
            if grep -q 'NO CARD' "$TMPD/p6.out"; then
                rok "P6 a lane with no IDENTICAL card is named, and the judge's MISSING is predicted"
            else
                rbad "P6 a missing lane card is named" "rejected for the wrong reason"
            fi
        fi

        if ( trap - EXIT; E1_DEST="$TMPD/no-such-column"; LANES="gemm"; leg_phase8_artifacts ) > "$TMPD/p7.out" 2>&1; then
            rbad "P7 a column with no lanes/ directory is caught" "IT WAS ACCEPTED"
        else
            rok "P7 a column with no lanes/ directory at all is caught"
        fi

        # P8: the two content checks in leg_check_remote_body, proven against
        # a planted body. A body that had stopped running e1_bootstrap.sh, or
        # had stopped unsetting the mamba shape, must not ship.
        cp "$OUT/remote_body.sh" "$TMPD/body.keep"
        grep -v 'bash tools/e1_bootstrap.sh' "$TMPD/body.keep" > "$OUT/remote_body.sh"
        if ( trap - EXIT; leg_check_remote_body ) > "$TMPD/p8.out" 2>&1; then
            rbad "P8 a body that does not run e1_bootstrap.sh is refused" "IT WAS ACCEPTED. The leg could ship a copy of phase 8 and the judge would never know."
        elif grep -q 'does not run tools/e1_bootstrap.sh' "$TMPD/p8.out"; then
            rok "P8 a body that stopped running tools/e1_bootstrap.sh is refused, by name"
        else
            rbad "P8 a body that stopped running e1_bootstrap.sh is refused BY NAME" "it was refused for another reason: $(head -2 "$TMPD/p8.out")"
        fi
        grep -v 'unset MOJOLEARN_MAMBA_CHECK_B' "$TMPD/body.keep" > "$OUT/remote_body.sh"
        if ( trap - EXIT; leg_check_remote_body ) > "$TMPD/p9.out" 2>&1; then
            rbad "P9 a body that does not pin the mamba shape is refused" "IT WAS ACCEPTED. A widened mamba shape is another compile inside the lease."
        elif grep -q 'does not unset the mamba shape' "$TMPD/p9.out"; then
            rok "P9 a body that stopped unsetting the mamba shape is refused, by name"
        else
            rbad "P9 a body that stopped unsetting the mamba shape is refused BY NAME" "it was refused for another reason: $(head -2 "$TMPD/p9.out")"
        fi
        cp "$TMPD/body.keep" "$OUT/remote_body.sh"
    fi

    # -- K. key hygiene ------------------------------------------------------
    # A LOW-ENTROPY FAKE, never a real key: this string is written to disk and
    # quoted in output.
    _fake="rpa_FAKE_KEY_FOR_REHEARSAL_0000"
    ( umask 077; printf '%s' "$_fake" > "$TMPD/fake.key" )
    if leg_assert_keyfile_hygiene "$TMPD/fake.key" > /dev/null 2>&1; then
        rok "K1 a 0600 key file outside the repo passes the hygiene check"
    else
        rbad "K1 key-file hygiene accepts a good file" "it was rejected"
    fi

    chmod 644 "$TMPD/fake.key"
    if ( trap - EXIT; leg_assert_keyfile_hygiene "$TMPD/fake.key" ) > "$TMPD/k2.out" 2>&1; then
        rbad "K2 a world-readable key file is refused" "mode 644 was ACCEPTED"
    else
        if grep -q "must be 600" "$TMPD/k2.out"; then
            rok "K2 a world-readable key file is refused by mode"
        else
            rbad "K2 a world-readable key file is refused" "refused for the wrong reason"
        fi
    fi
    chmod 600 "$TMPD/fake.key"

    # THE PROBE HAS TO BE INSIDE THE CHECKOUT or the check it is testing has
    # nothing to fire on. The first version put it under $OUT, which the
    # operator can point anywhere -- with MOJOLEARN_GEMM_LEG_OUT set outside
    # the repo the probe passed the hygiene check and K3 reported a failure
    # that was really the probe's. Under bench/results/ rather than the repo
    # root so a stray `git add` of a source path cannot pick it up, and
    # removed immediately either way.
    _probe="$REPO/bench/results/.gemm_leg_keyprobe_$$.key"
    mkdir -p "$REPO/bench/results"
    ( umask 077; printf '%s' "$_fake" > "$_probe" )
    if ( trap - EXIT; leg_assert_keyfile_hygiene "$_probe" ) > "$TMPD/k3.out" 2>&1; then
        rbad "K3 a key file inside the checkout is refused" "it was ACCEPTED"
    else
        if grep -q "INSIDE this repository" "$TMPD/k3.out"; then
            rok "K3 a key file inside the checkout is refused"
        else
            rbad "K3 a key file inside the checkout is refused" "refused for the wrong reason"
        fi
    fi
    rm -f "$_probe"

    # K4: the curl config carries the key and the curl ARGV does not.
    _saved_rc="$CURLRC"
    CURLRC="$TMPD/rehearsal.curlrc"
    ( trap - EXIT; RUNPOD_API_KEY="$_fake"; leg_curlrc )
    if grep -q -F -f "$TMPD/fake.key" "$CURLRC"; then
        _argv="curl -K $CURLRC -o $TMPD/rp.body -w %{http_code} -X GET $RP_HOST$RP_PODS_PATH"
        if printf '%s' "$_argv" | grep -q -F -f "$TMPD/fake.key"; then
            rbad "K4 the key is in the config file and NOT in the argv" "the key appears in the command line"
        else
            rok "K4 the key is in the 0600 config file and not in curl's argv"
        fi
    else
        rbad "K4 the config file carries the key" "the key is not in the config file, so -K would send no auth"
    fi
    CURLRC="$_saved_rc"

    # K5: the ps detector, and a SABOTAGE proving it is not inert. The
    # negative case (nothing on this machine has the key in an argv) cannot
    # distinguish "clean" from "broken grep", so a line containing the fake
    # key is appended to a copy of the dump and the detector must find it.
    # WHAT THIS PROVES: that `grep -F -f keyfile dump` finds a key in a ps
    # dump. WHAT IT DOES NOT PROVE: that ps on the POD renders argv the way
    # this Mac's does. That is checked for real by leg_check_key_not_in_ps
    # on the first paid run.
    ps -eo args= > "$TMPD/ps.txt" 2>/dev/null || ps ax > "$TMPD/ps.txt"
    if grep -q -F -f "$TMPD/fake.key" "$TMPD/ps.txt"; then
        rbad "K5 no process on this machine has the key in its argv" "the fake key is in a live command line"
    else
        cp "$TMPD/ps.txt" "$TMPD/ps_sab.txt"
        printf 'sh -c something --token %s\n' "$_fake" >> "$TMPD/ps_sab.txt"
        if grep -q -F -f "$TMPD/fake.key" "$TMPD/ps_sab.txt"; then
            rok "K5 the ps detector finds a planted key and finds none in the real dump"
        else
            rbad "K5 the ps detector is not inert" "IT DID NOT FIND A PLANTED KEY. Every 'KEY_NOT_IN_PS' this leg prints would be meaningless."
        fi
    fi

    # -- L. the reference leg ------------------------------------------------
    if [ "$PAYLOAD" = "phase8" ]; then
        if [ "$APPLE_MISSING" = "1" ]; then
            rblock "L1 an Apple column exists at this commit" "THERE IS NONE. The box would produce seven cards with nothing to compare them to, and the judge's section 1 refuses a round whose columns record different commits. Make it here first: bash tools/e1_bootstrap.sh -- or name one with --apple-dir."
        else
            rok "L1 the Apple column exists at this commit ($APPLE_DIR)"
        fi
    elif [ "$PAYLOAD" = "speed" ] || [ "$PAYLOAD" = "mamba" ]; then
        # NOT `rok`, and the distinction matters. There is no Apple
        # reference here at all and there is not supposed to be one: a
        # millisecond from an M4 cannot enter a table of H100 milliseconds.
        # Printing "ok, the reference is a real measurement" would be a
        # green check on a thing that does not exist.
        rok "L1 no Apple reference is required for the $PAYLOAD payload"
    else
        rok "L1 the Apple reference card is a real measurement"
    fi

    # Explicit pins must fail closed before the paid path can be reached.
    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --payload mamba --source-ref refs/mojolearn-missing-source-ref-test --rent 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "invalid source ref"; then
        rok "G0a an unknown --source-ref refuses before rental"
    else
        rbad "G0a an unknown --source-ref refuses before rental" "got exit $_rc: $_out"
    fi
    _out=$(MOJOLEARN_GEMM_LEG_REHEARSAL=1 "$0" nvidia --payload gemm --source-ref "$COMMIT" --rent 2>&1) && _rc=0 || _rc=$?
    if [ "$_rc" = "2" ] && echo "$_out" | grep -q "only with --payload mamba"; then
        rok "G0b --source-ref refuses other payloads"
    else
        rbad "G0b --source-ref refuses other payloads" "got exit $_rc: $_out"
    fi

    # -- G. source shipping --------------------------------------------------
    if leg_git_archive "$COMMIT" > "$TMPD/dry.tar" 2>"$TMPD/g1.err"; then
        mkdir -p "$TMPD/dryarch"
        ( cd "$TMPD/dryarch" && tar xf "$TMPD/dry.tar" )
        _h=$(leg_source_sha_recipe "$TMPD/dryarch")
        if [ ${#_h} -eq 64 ]; then
            rok "G1 git archive extracts and hashes to a 64-hex source sha ($(echo "$_h" | cut -c1-16)...)"
        else
            rbad "G1 the source hash recipe" "got '$_h'"
        fi
        _miss=""
        for _need in $(leg_archive_required); do
            [ -f "$TMPD/dryarch/$_need" ] || _miss="$_miss $_need"
        done
        if [ -z "$_miss" ]; then
            rok "G2 the archive contains everything the $PAYLOAD payload runs ($(leg_archive_required))"
        else
            rbad "G2 the archive contains what the $PAYLOAD payload runs" "MISSING:$_miss -- the leg would rent a box to build nothing"
        fi
        if [ "$PAYLOAD" = "mamba" ]; then
            if [ "$NVIDIA_CAMPAIGN" = 7 ]; then
                if python3 - "$TMPD/dryarch" "$REPO" > "$TMPD/g2a.out" 2>&1 <<'RELEASE_DRY_INVENTORY'
import pathlib, subprocess, sys
archive, local = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(archive / 'tools'))
from check_linux_release_qualification import native_inventory
tracked = set(subprocess.run(['git', '-C', str(local), 'ls-files', '-z'], check=True,
                             capture_output=True, timeout=60).stdout.decode().split('\0'))
local_tracked = [e for e in native_inventory(local) if e[0] in tracked]
assert native_inventory(archive) == local_tracked, 'Canonical release source inventory differs'
RELEASE_DRY_INVENTORY
                then
                    rok "G2a the release archive matches the complete canonical native inventory"
                else
                    rbad "G2a the release archive covers current native source" "$(cat "$TMPD/g2a.out")"
                fi
            elif [ -f "$TMPD/dryarch/checks/native_tests/fixtures/mamba/gen_corpus.py" ] &&
               [ -f "$TMPD/dryarch/tools/with_build_lock.sh" ] &&
               [ -f "$TMPD/dryarch/checks/kernel_matrix.mojo" ]; then
                rok "G2a the Mamba transitive dependencies are present"
            else
                rbad "G2a Mamba transitive dependencies are present" \
                    "requires gen_corpus.py, with_build_lock.sh and checks/kernel_matrix.mojo"
            fi
            _archive_bytes=$(wc -c < "$TMPD/dry.tar" | tr -d ' ')
            _archive_gzip_bytes=$(gzip -c "$TMPD/dry.tar" | wc -c | tr -d ' ')
            if [ "$_archive_gzip_bytes" -gt "$LEG_MAMBA_ARCHIVE_MAX_BYTES" ]; then
                rbad "G2b the Mamba source archive is bounded" \
                    "$_archive_gzip_bytes compressed bytes exceeds $LEG_MAMBA_ARCHIVE_MAX_BYTES; a broad path was likely added"
            elif [ -d "$TMPD/dryarch/checks/native_tests/fixtures/mamba" ] && find "$TMPD/dryarch/checks/native_tests/fixtures/mamba" -type f \
                    ! -path "$TMPD/dryarch/checks/native_tests/fixtures/mamba/gen_corpus.py" -print \
                    | grep -q .; then
                rbad "G2b the Mamba source archive excludes corpus data" \
                    "only checks/native_tests/fixtures/mamba/gen_corpus.py may be shipped for the oracle"
            else
                rok "G2b the Mamba source archive is $_archive_gzip_bytes compressed bytes ($_archive_bytes tar) and ships no corpus data"
            fi
        fi
    else
        rbad "G1 git archive" "$(cat "$TMPD/g1.err")"
    fi

    if leg_check_tree_clean > "$TMPD/g3.out" 2>&1; then
        rok "G3 the working tree is clean for every path that reaches the bits"
    else
        rblock "G3 the working tree is clean for the leg's source paths" "--rent WOULD REFUSE right now. The local card comes from the tree and the remote card comes from the commit, so this is two variables:
$(sed 's/^/        /' "$TMPD/g3.out")"
    fi

    echo
    echo "  $R_PASS passed, $R_FAIL failed, $R_BLOCK blocking this box from being rented"
    [ "$R_FAIL" -eq 0 ] || return 1
    [ "$R_BLOCK" -eq 0 ] || return 3
    return 0
}

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

TMPD=$(mktemp -d "${TMPDIR:-/tmp}/gemm-leg.XXXXXX")
chmod 700 "$TMPD"
CURLRC="$TMPD/curlrc"

if [ "$MODE" = "reap" ]; then
    # LAYER TWO ON ITS OWN. The guard reaps; this adds the verification the
    # guard does not do, because "the DELETE returned 200" and "the pod is
    # gone" are different claims and only the second one stops the bill.
    leg_load_key || leg_die "reap needs RUNPOD_API_KEY (or MOJOLEARN_RUNPOD_KEY_FILE)."
    leg_curlrc
    # shellcheck disable=SC2031
    if [ -n "$POD_ID" ]; then
        echo "reaping $POD_ID"
        MODE=reap leg_terminate
        [ "$POD_TERMINATED" = "1" ] || exit 1
    else
        echo "reaping every EXPIRED lease (unexpired ones are left alone):"
        tools/runpod_guard.sh list 2>&1 | sed 's/^/  /' || true
        tools/runpod_guard.sh reap 2>&1 | sed 's/^/  /' || true
        echo
        echo "Unexpired leases are NOT reaped by this. To end one early:"
        echo "  tools/gemm_remote_leg.sh reap <pod-id>"
    fi
    POD_ID=""
    exit 0
fi

# THE KEY IS CHECKED BEFORE ANY WORK AND BEFORE ANY DIRECTORY IS CREATED.
# Renting needs BOTH --rent and a key. Checking it here rather than after the
# local card means a keyless --rent costs nothing, leaves nothing behind, and
# -- the part that matters -- can never reach the create call by falling
# through a later branch.
if [ "$MODE" = "rent" ]; then
    leg_load_key || leg_die "REFUSING to rent: RUNPOD_API_KEY is not set.
  Renting needs BOTH --rent and a key, deliberately. Without the key the
  guard cannot arm an on-pod watchdog either, and an unarmed box is an
  orphan that has not happened yet:
    export RUNPOD_API_KEY=...      (or MOJOLEARN_RUNPOD_KEY_FILE=<0600 file>)"
fi

mkdir -p "$OUT"
echo "== gemm.fp32.v1 remote leg (DEVIATION 536) =="
if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
echo "   profile:  k-NN layout dispatch gates and prices only (mamba transport)"
elif [ "$PAYLOAD" = "mamba" ]; then
echo "   profile:  strict Mamba backward certificate with retained native bytes"
else
echo "   profile:  mojolearn.identical.gemm.fp32.v1"
fi
echo "   vendor:   $VENDOR    label in the diff: $VLABEL"
echo "   payload:  $PAYLOAD$( [ "$PAYLOAD" = phase8 ] && echo '   (tools/e1_bootstrap.sh; phase 8 is seven lanes)' )"
if [ "$PAYLOAD" = "speed" ]; then
echo "   family:   $SPEED_FAMILY"
echo "   lanes:    $SPEED_LANES"
echo "   rounds:   $SPEED_ROUNDS timed per arm, size=$SPEED_SIZE, per-arm budget ${ARM_BUDGET}s"
if [ -n "$SPEED_DATASET" ] || [ -n "$SPEED_ROWS" ]; then
    echo "   dataset:  ${SPEED_DATASET:-<lane default>}"
    echo "   LADDER:   rows = ${SPEED_ROWS:-<shipped>}"
    echo "             Each rung is a separate fit of the SAME lane at a"
    echo "             different row count, scored on the SAME held-out"
    echo "             tail, so the rungs are comparable to each other."
fi
echo "   MODE:     FAST. No -D MOJOLEARN_NUMERIC_IDENTICAL anywhere in this"
echo "             payload. This leg measures the arm a user gets and makes"
echo "             NO identity claim about it."
elif [ "$PAYLOAD" = "mamba" ]; then
echo "   MODE:     IDENTICAL. Strict public-prefill backward gates for"
echo "             Mamba 1/2/3 plus Mamba2 multichunk/state; no timing claim."
fi
echo "   mode:     $MODE$( [ "$MODE" = dry ] && echo '  (nothing is rented; --rent opts in)' )"
echo "   gpu:      $GPU_ID"
echo "   image:    $IMAGE"
echo "   lease:    $MINUTES minutes (hard cap $MINUTES_CAP)"
echo "   out:      $OUT"
echo

COMMIT_LINE=$(git log -1 --format='%h parent %p' "$COMMIT" -- 2>/dev/null || echo unknown)
{
    echo "$COMMIT"
} > "$OUT/commit.txt"
{
    echo "commit=$COMMIT_LINE"
    if [ -n "$SOURCE_REF" ]; then echo "source_ref=$SOURCE_REF"; fi
    echo "vendor=$VENDOR"
    echo "gpu_requested=$GPU_ID"
    echo "gpu_count=${MOJOLEARN_GEMM_LEG_GPU_COUNT:-1}"
    echo "image=$IMAGE"
    echo "minutes=$MINUTES"
    if [ -n "$SEGMENT_LEASE" ]; then echo "segment_lease_requested=$SEGMENT_LEASE"; echo "dollar_cap_requested=$DOLLAR_CAP"; fi
    echo "mode=$MODE"
    echo "card_full=${CARD_FULL:-<unset>}"
    echo "trace_dump=${LEG_DUMP:-<unset>}"
    echo "started=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/leg.txt"
echo "   commit:   $COMMIT_LINE"
if [ -n "$SOURCE_REF" ]; then
    echo "   source:   archive of $SOURCE_REF; working-tree edits are not shipped"
fi
echo

if [ "$PAYLOAD" = "speed" ] || [ "$PAYLOAD" = "mamba" ]; then

echo "== step 1: THERE IS NO APPLE REFERENCE, AND THAT IS THE POINT =="
echo "   This payload builds NOTHING on this Mac and compares nothing to it."
if [ "$PAYLOAD" = "mamba" ]; then
echo "   The semantic oracle and $VLABEL dumps are generated together on"
echo "   the pod; the fetched strict certificate is self-contained."
else
echo "   A wall-clock number is a property of ONE box, and the comparison"
echo "   that matters is made ON the rented box, in one hour, between our"
echo "   FAST arm and the vendor's own library running on the same silicon"
echo "   under the same thermal conditions. Carrying an M4 millisecond into"
echo "   that table would be comparing two machines and calling it a"
echo "   comparison of two libraries."
echo
echo "   What comes home is FSPEED lines. The verdict is"
echo "   tools/fast_speed_table.py, run HERE, over the fetched logs."
fi

elif [ "$PAYLOAD" = "phase8" ]; then

echo "== step 1: the Apple reference column =="
echo "   The phase8 payload builds NOTHING on this Mac. Its reference is an"
echo "   Apple bootstrap directory that already exists, and the comparison"
echo "   is made by tools/e3_round_judge.sh once the box's directory lands"
echo "   beside it -- this leg does not diff phase-8 cards."
LANES=$(leg_lanes)
echo "   lanes (read out of tools/e3_round_judge.sh section 7): $LANES"
# WHOSE GUARD THIS IS. The Apple column exists so phase 8's cards have
# something to be diffed against. A leg whose phase list does not INCLUDE
# phase 8 writes no cards, so demanding a reference for them refuses a run
# that needs none -- which is what happened on 2026-08-29 to a phase-9-only
# stability leg, whose whole question ("does one box agree with itself?") is
# answered without a second column by construction.
_wants_phase8=1
case ",${E1_PHASES}," in
    ,,) _wants_phase8=1 ;;          # empty means every phase, so phase 8 too
    *,8,*) _wants_phase8=1 ;;
    *) _wants_phase8=0 ;;
esac
if [ "$_wants_phase8" = "0" ]; then
    echo "   phase 8 is NOT in MOJOLEARN_E1_PHASES=$E1_PHASES, so no lane cards"
    echo "   are written and no Apple reference column is required."
    APPLE_MISSING=0
elif leg_apple_column; then
    :
else
    APPLE_MISSING=1
    if [ "$MODE" = "rent" ]; then
        leg_die "NOTHING IS RENTED WITHOUT AN APPLE COLUMN AT THIS COMMIT.
  The box would produce seven cards with nothing to compare them to, and
  the Mac's column cannot be made later at this commit once the shared
  checkout has moved on. Make it first (it costs nothing but the build
  lock):
    bash tools/e1_bootstrap.sh
  or name an existing one:  --apple-dir bench/results/e1/<stamp>-...
  This is the phase8 payload's L1: the gemm payload refuses to rent
  against a reference card it does not have, for the same reason."
    fi
    echo "  (dry run: continuing so the rest of the plumbing is exercised)"
fi

else

echo "== step 1: the Apple reference card =="
if leg_local_card; then
    if [ -f "$OUT/local/apple.card.log" ]; then
        leg_require_identical "$OUT/local/apple.card.log" "local card" || {
            [ "$MODE" = "rent" ] && leg_die "the LOCAL card is not IDENTICAL. Nothing is rented against a reference this leg cannot trust."
            echo "  (dry run: continuing so the rest of the plumbing is still exercised)"
        }
    fi
    echo "  local card: $LOCAL_CARD ($(grep -c . "$LOCAL_CARD") lines)"
else
    if [ "$MODE" = "rent" ]; then
        leg_die "THE LOCAL CARD FAILED. There is nothing to diff a remote card
  against, so nothing is rented. Fix the local device arm first:
    tools/gemm_card.sh device /tmp/apple.card"
    fi
    LOCAL_CARD_SYNTHETIC=1
    echo "  LOCAL CARD FAILED. In --rent this aborts before any billing."
    echo "  The dry run continues with a synthetic card so the plumbing below"
    echo "  is still exercised, and says so rather than quietly substituting."
    LOCAL_CARD="$OUT/local/apple.card"
    {
        echo "# format: mojolearn-identity-trace v1"
        echo "# SYNTHETIC. Not a measurement. The local device arm failed."
        printf '0\tsynthetic.in.a\tf32\t16\t0123456789abcdef\n'
        printf '1\tsynthetic.in.b\tf32\t16\t123456789abcdef0\n'
        printf '2\tsynthetic.out\tf32\t16\tfedcba9876543210\n'
        printf '3\tsynthetic.out2\tf32\t16\t0f1e2d3c4b5a6978\n'
    } > "$LOCAL_CARD"
fi

fi

if [ "$MODE" = "dry" ]; then
    leg_rehearse || DRY_RC=$?
    echo
    echo "== what --rent WOULD do, in order =="
    echo "   1. list leases here and pods there; refuse if either is occupied"
    echo "   1b. ARM A DETACHED DEAD-MAN HERE, before the create: it ends a"
    echo "      pod named mojolearn-gemm-$VENDOR-<stamp> after"
    echo "      $((READY_TIMEOUT + MINUTES * 60 + 300))s even if this process is killed"
    echo "   2. POST $RP_HOST$RP_PODS_PATH  ->  a $GPU_ID pod named"
    echo "      mojolearn-gemm-$VENDOR-<stamp>   [THE BILL STARTS HERE]"
    echo "   3. wait up to ${READY_TIMEOUT}s for ssh; time out -> TERMINATE"
    echo "   4. tools/runpod_guard.sh arm <pod> '<ssh>' $MINUTES"
    echo "      refusal -> TERMINATE, no work, no card"
    echo "   5. key to the pod on stdin (0600), then read the pod's ps back"
    echo "   6. git archive $COMMIT -> the box; compare source sha both ways"
    if [ "$PAYLOAD" = "phase8" ] && [ "$_wants_phase8" = "0" ]; then
    echo "   7. bash tools/e1_bootstrap.sh, DETACHED and polled, bounded at"
    echo "      ${WORK_TIMEOUT}s so the fetch keeps its reserve. PHASE 8 IS NOT"
    echo "      IN MOJOLEARN_E1_PHASES=$E1_PHASES, so NO lanes/*.card is written"
    echo "      and nothing here is a cross-vendor claim."
    echo "      READ THIS BEFORE RENTING: phase 9 builds EVERY tier it compares"
    echo "      -- fast and identical -- because a phase subset skips phase 3."
    echo "      That is $(echo "$P9_BINDINGS" | wc -w | tr -d ' ') bindings x 2 tiers of builds. Thirty builds"
    echo "      took FIFTY MINUTES on a rented RTX 4090 and about three on the"
    echo "      M4: build time on a pod is not build time on the Mac, and the"
    echo "      ${WORK_TIMEOUT}s bound is what stands between that and a lease"
    echo "      spent entirely compiling. bootstrap_exit=124 in remote/leg.txt"
    echo "      says so if it fires."
    echo "      bindings: $P9_BINDINGS"
    echo "      lanes:    ${P9_LANES:-<all of them>}"
    echo "      A LANE WHOSE BINDING IS NOT IN THAT SET REPORTS REFUSED, which"
    echo "      is a result and not a silence -- but it is not a measurement,"
    echo "      so the two lists have to name the same thing."
    echo "   8. fetch the bootstrap directory to"
    echo "      $E1_DEST; rewrite its commit.txt"
    echo "      from the pinned sha; read stability/*.txt back"
    echo "   9. NO SECOND COLUMN NEEDED. The question is whether ONE box agrees"
    echo "      with itself, and the box answered it."
    elif [ "$PAYLOAD" = "phase8" ]; then
    echo "   7. bash tools/e1_bootstrap.sh, DETACHED and polled, bounded at"
    echo "      ${WORK_TIMEOUT}s so the fetch keeps its reserve; phase 8 writes"
    echo "      lanes/*.card"
    echo "      READ THIS BEFORE RENTING: phase 8 loops 'for mode in fast"
    echo "      identical', so the ENTIRE FAST PASS -- seven lanes, arm and"
    echo "      check, roughly twenty compiles -- runs BEFORE the first"
    echo "      IDENTICAL card is written. The whole bootstrap was 27 min"
    echo "      (H100) and 18 min (MI325X) on images that ALREADY HAD PIXI;"
    echo "      a cold pixi install here is unmeasured. If the ${WORK_TIMEOUT}s"
    echo "      bound fires inside the fast pass the box comes home with NO"
    echo "      identical cards at all, and that is a clock finding, not a"
    echo "      silicon one. bootstrap_exit=124 in remote/leg.txt says so."
    echo "   8. fetch the bootstrap directory to"
    echo "      $E1_DEST; rewrite its commit.txt"
    echo "      from the pinned sha; read each lane's mode back"
    echo "   9. NO DIFF HERE. tools/e3_round_judge.sh section 7 judges it"
    else
    if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
    echo "   7. only four-arm public k-NN checks and pricing, bounded at ${WORK_TIMEOUT}s"
    echo "   8. fetch layout-price logs, status and source/binary hashes"
    echo "   9. require layout_exit=0; compare exact full outputs after collection"
    elif [ "$PAYLOAD" = "mamba" ]; then
    echo "   7. mamba-backward-cert-$VENDOR, bounded at ${WORK_TIMEOUT}s"
    echo "   8. fetch manifests, native gradient bytes, logs and SHA256SUMS"
    echo "   9. require five GREEN rows, valid native bytes and IDENTICAL mode"
    elif [ "$PAYLOAD" = "speed" ]; then
    echo "   7. the bench/speed/ drivers, FAST (NO -D define), and the"
    echo "      vendor arms, on the box, one arm per process, each bounded"
    echo "      at ${ARM_BUDGET}s: family=$SPEED_FAMILY"
    echo "      lanes: $SPEED_LANES"
    echo "   8. fetch the FSPEED logs; REFUSE any 'ours' header that says"
    echo "      IDENTICAL, because this payload is the FAST arm"
    echo "   9. no diff. tools/fast_speed_table.py builds the ratio table"
    echo "      HERE, from the logs, after the box is gone"
    elif [ "$PAYLOAD" = "phase8" ]; then
    echo "   7. tools/e1_bootstrap.sh, phases ${E1_PHASES:-all}, bounded"
    echo "   8. fetch the bootstrap directory; read the mode back per lane"
    echo "   9. no diff. tools/e3_round_judge.sh section 7 is the verdict"
    else
    echo "   7. gemm_device_check.mojo, then gemm_card.sh device, IDENTICAL"
    echo "   8. fetch; read the mode back out of BOTH remote logs"
    echo "   9. diff against the Apple card; name the FIRST diverging stage"
    fi
    fi
    echo "  10. reap, verify by asking the API, print the lease remaining"
    echo
    echo "   the command:"
    echo "     export RUNPOD_API_KEY=...   # or MOJOLEARN_RUNPOD_KEY_FILE"
    if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
    echo "     MOJOLEARN_KNN_LAYOUT_ONLY=1 tools/gemm_remote_leg.sh $VENDOR --payload mamba --source-ref $COMMIT --rent --minutes $MINUTES --work-timeout $WORK_TIMEOUT"
    elif [ "$PAYLOAD" = "phase8" ]; then
    echo "     tools/gemm_remote_leg.sh $VENDOR --payload phase8 --rent --minutes $MINUTES"
    elif [ "$PAYLOAD" = "mamba" ]; then
    if [ -n "$SOURCE_REF" ]; then
        echo "     tools/gemm_remote_leg.sh $VENDOR --payload mamba --source-ref $COMMIT --rent --minutes $MINUTES"
    else
        echo "     tools/gemm_remote_leg.sh $VENDOR --payload mamba --rent --minutes $MINUTES"
    fi
    else
    echo "     tools/gemm_remote_leg.sh $VENDOR --rent --minutes $MINUTES"
    fi
    echo
    if [ "${DRY_RC:-0}" = "1" ]; then
        echo "DRY RUN: RED -- THIS SCRIPT is broken (a FAIL above). Fix it"
        echo "before renting anything: every one of those checks stands"
        echo "between a paid box and an orphan."
        exit 1
    fi
    if [ "${DRY_RC:-0}" = "3" ]; then
        echo "DRY RUN: the plumbing is GREEN and the box CANNOT BE RENTED YET"
        echo "(a BLOCK above). Nothing here is broken; the world is not ready."
        exit 3
    fi
    echo "DRY RUN: GREEN, and nothing was rented. That is a statement about"
    echo "THIS SCRIPT'S plumbing, not about cross-vendor identity, which no"
    echo "dry run can say anything about at all."
    exit 0
fi

# ---- from here on it costs money ------------------------------------------

echo
echo "== step 2: pre-flight =="
leg_curlrc

if ! leg_check_tree_clean; then
    if [ -n "$SOURCE_REF" ]; then
        leg_die "REFUSING to rent: the conservative source-path clean-tree gate failed.
  The payload is pinned to $COMMIT via --source-ref; working-tree edits
  are not included in its archive. Resolve the listed edits before renting."
    fi
    leg_die "REFUSING to rent against a dirty tree.
  Payload source paths must be clean before the pinned commit is shipped.
  Resolve the listed edits before renting."
fi
leg_build_remote_body || leg_die "the remote body did not build. Nothing rented."
leg_preflight

echo
echo "== step 3: the box =="
leg_create_pod
leg_wait_ready

echo
echo "== step 4: the lease, BEFORE any work =="
leg_arm

echo
echo "== step 5: the key on the pod, and where it is visible =="
leg_key_to_pod 2>&1 | sed 's/^/    /' || true
# ASSERTED, NOT RECORDED. Until 2026-08-24 `tools/runpod_guard.sh arm` put
# the key in the argv of the remote `sh -c` that sshd spawns, so this check
# was a MEASUREMENT of a known residue and could not be a gate. That leak is
# closed -- the guard sends its credential on stdin into a 0600 curl config
# and the dry run's C10 proves it -- so KEY_VISIBLE_IN_PS now means something
# is wrong that nobody knows about, and the leg goes red for it.
leg_check_key_not_in_ps || KEY_RED=1

echo
echo "== step 6: the source =="
leg_ship_and_run

echo
echo "== step 7: fetch =="
leg_fetch

echo
echo "== step 8: what came home =="
RED=$FETCH_RED
if [ "$PAYLOAD" = "speed" ]; then
    leg_speed_artifacts || RED=1
elif [ "$PAYLOAD" = "mamba" ]; then
    if [ "$KNN_LAYOUT_ONLY" = 1 ]; then
        leg_layout_artifacts "$OUT/remote" || RED=1
    else
        leg_mamba_artifacts || RED=1
    fi
elif [ "$PAYLOAD" = "phase8" ] && [ "$_wants_phase8" = "1" ]; then
    leg_phase8_artifacts || RED=1
elif [ "$PAYLOAD" = "phase8" ]; then
    # The payload is named for phase 8 but the phase list excluded it, so
    # there are no lane cards to check and demanding them would fail a leg
    # for not producing what it was told not to produce. Step 1 above already
    # skipped the Apple-column guard on the same test.
    leg_phase9_artifacts || RED=1
elif [ -z "$WHEEL_VERSION" ]; then
    REMOTE_CARD="$OUT/remote/$VENDOR.card"
    leg_require_file "$REMOTE_CARD" "the remote never produced a card; read $OUT/remote/card_driver.log" || RED=1
    leg_require_identical "$OUT/remote/$VENDOR.card.log" "remote card" || RED=1
    leg_require_identical "$OUT/remote/device_check.log" "remote device check" || RED=1
fi

if [ -f "$OUT/remote/source_sha256.txt" ]; then
    _rs=$(cat "$OUT/remote/source_sha256.txt")
    _ls=$(cat "$OUT/source_sha256_local.txt")
    if [ "$_rs" = "$_ls" ]; then
        echo "  source sha256 MATCHES on both ends ($(echo "$_ls" | cut -c1-16)...)"
    else
        echo "  SOURCE SHA MISMATCH -- the box did not run what was shipped."
        echo "    here:   $_ls"
        echo "    there:  $_rs"
        echo "    Every comparison below is void: this is not one variable."
        RED=1
    fi
else
    echo "  no source_sha256.txt came home; commit parity is UNVERIFIED"
    RED=1
fi

if [ "$KEY_RED" = "1" ]; then
    echo "  CREDENTIAL EXPOSURE: the key was visible in the pod's process"
    echo "    list. That is not a claim about the cards -- they are as sound"
    echo "    as everything else above says -- but this leg exits non-zero"
    echo "    for it and the key must be ROTATED after this run. Read"
    echo "    $OUT/key_in_ps.txt and find what put it there."
fi
if [ -f "$OUT/remote/gpu.txt" ]; then
    echo "  gpu on the box:"
    sed 's/^/    /' "$OUT/remote/gpu.txt" | head -4
fi
if [ -f "$OUT/remote/leg.txt" ]; then
    sed 's/^/    /' "$OUT/remote/leg.txt"
fi
if [ "$PAYLOAD" = "speed" ] || [ "$PAYLOAD" = "mamba" ]; then
    :
elif [ "$PAYLOAD" = "phase8" ]; then
    if grep -q 'bootstrap_exit=0' "$OUT/remote/leg.txt" 2>/dev/null; then
        echo "  the bootstrap ran to the end on this box"
    elif grep -q 'bootstrap_exit=124' "$OUT/remote/leg.txt" 2>/dev/null; then
        echo "  THE WORK TIMEOUT FIRED (${WORK_TIMEOUT}s). The bootstrap was"
        echo "    stopped so the fetch would still happen, which is why any"
        echo "    card above came home at all. Whatever is missing above is"
        echo "    missing because of the clock, not because of the silicon."
    else
        echo "  the bootstrap exited non-zero. That is not by itself a"
        echo "    finding about this silicon -- e1_bootstrap.sh runs every"
        echo "    phase and reports rather than aborts -- but read"
        echo "    $E1_DEST/bootstrap.log before reading any card."
    fi
else
    if grep -q 'device_check_exit=0' "$OUT/remote/leg.txt" 2>/dev/null; then
        echo "  the device kernel's own gates: GREEN on this silicon"
    else
        echo "  the device kernel's own gates: RED or unrun on this silicon."
        echo "    A machine that fails its own gates teaches nothing when diffed"
        echo "    against another. Read $OUT/remote/device_check.log FIRST; the"
        echo "    card diff below is secondary until that is resolved."
        RED=1
    fi
fi

echo
if [ "$PAYLOAD" = "speed" ]; then
echo "== step 9: the table, which is built HERE =="
echo "  Nothing is diffed. The verdict is a ratio table over the FSPEED"
echo "  lines the box printed:"
echo
echo "    python3 tools/fast_speed_table.py $OUT/remote/logs \\"
echo "        --out bench/results/fast_speed/${STAMP}-${VENDOR}-${SPEED_FAMILY}.md"
echo
echo "  Read its ratio column with the arm name in view. Above 1.0 means WE"
echo "  ARE SLOWER, and for the gemm lane the fair opponent is cublas-tf32"
echo "  rather than cublas-fp32, because our FAST arm took the same"
echo "  precision cut. That is written at length in"
echo "  bench/speed/gemm_speed_main.mojo's docstring."
elif [ "$KNN_LAYOUT_ONLY" = 1 ]; then
echo "== step 9: k-NN layout dispatch gates and prices =="
echo "  Results: $OUT/remote/layout-price"
echo "  Admission requires layout_exit=0 and source parity."
echo "  Mamba and UMAP checks were not requested by this payload."
elif [ "$NVIDIA_CAMPAIGN" = 7 ]; then
if [ "$LEG_QUALIFY" = 1 ]; then
echo '== step 9: one-architecture installed qualification =='
echo "  Retained evidence: $OUT/remote/release-build"
echo '  All three architecture records must still pass final wheel admission.'
else
echo '== step 9: one-architecture release build =='
echo "  Retained sets/proofs: $OUT/remote/release-build/build"
echo '  BUILT_NOT_INSTALLED; no wheel or numerical admission.'
fi
elif [ "$NVIDIA_CAMPAIGN" = 6 ]; then
echo "== step 9: compact $VENDOR resume diagnostic =="
echo "  Raw results: $OUT/remote/byte-lm-resume; final local all-raw comparison mandatory."
elif [ "$NVIDIA_CAMPAIGN" = 5 ]; then
echo "== step 9: bounded $VENDOR byte LM validation =="
echo "  Results: $OUT/remote/byte-lm-validation"
echo "  Admission requires retained root receipts and the independent oracle."
echo "  This is not a cross-vendor identity or performance certificate."
elif [ "$NVIDIA_CAMPAIGN" = 4 ]; then
echo "== step 9: bounded $VENDOR training integration and independent gradients =="
echo "  Results: $OUT/remote/training-validation"
echo "  Admission requires every job and the retained independent gradient oracle."
echo "  This is not a cross-vendor identity or performance certificate."
elif [ "$NVIDIA_CAMPAIGN" = 3 ]; then
echo "== step 9: targeted NVIDIA UMAP comparison and real-data quality =="
echo "  Read $OUT/remote/umap-finish/results.tsv and its retained admission results."
echo "  CPU umap-learn is a quality-only baseline; no CPU/GPU speed ratio."
echo "  This is bounded UMAP coverage, not full feature or cross-vendor certification."
elif [ "$NVIDIA_CAMPAIGN" = 2 ]; then
echo "== step 9: NVIDIA feature qualification and two three-arm comparisons =="
echo "  Read $OUT/remote/feature-finish/results.tsv and each comparison results.json."
echo "  This is source/API fixture coverage, not full feature or cross-vendor certification."
elif [ "$PAYLOAD" = "mamba" ]; then
echo "== step 9: Mamba backward certificate =="
echo "  Strict backward results, manifests, and native gradient bytes:"
echo "    $OUT/remote/mamba-cert"
echo "  This payload ran no training and produced no timing claim."
elif [ "$PAYLOAD" = "phase8" ]; then
echo "== step 9: the judge, which is not this leg =="
echo "  This leg does not diff phase-8 cards and must not:"
echo "  tools/e3_round_judge.sh is what the round is recorded from, it"
echo "  reads the whole column (commits, the tree matrix, E2U, the E1U"
echo "  cards, the gate lines, cross-infer) and section 7 is the lanes."
echo
echo "    bash tools/e3_round_judge.sh \\"
echo "        ${APPLE_DIR:-<apple bootstrap dir>} \\"
echo "        $E1_DEST --write"
echo
echo "  Run BOTH vendors' legs first and judge all three columns in one"
echo "  command; the judge takes <mac> <nv> [<amd>] and one invocation is"
echo "  one round."
else
echo "== step 9: Apple vs $VLABEL =="
if [ "$RED" = "0" ]; then
    leg_diff_cards "$LOCAL_CARD" "$REMOTE_CARD" "$OUT/diff_apple_vs_$VENDOR.txt" || RED=1
else
    echo "  NOT DIFFING. Something above is unsound and a stage name produced"
    echo "  from an unsound pair is worse than no stage name at all."
fi
fi

{
    echo "commit=$COMMIT_LINE"
    echo "vendor=$VENDOR"
    echo "payload=$PAYLOAD"
    echo "knn_layout_only=$KNN_LAYOUT_ONLY"
    echo "pod=$POD_ID"
    echo "gpu_requested=$GPU_ID"
    echo "gpu_count=${MOJOLEARN_GEMM_LEG_GPU_COUNT:-1}"
    echo "red=$RED"
    echo "uplink_fault=$UPLINK_FAULT"
    if [ "$PAYLOAD" = "phase8" ]; then
        echo "e1_dir=$E1_DEST"
        echo "apple_dir=${APPLE_DIR:-<none>}"
    fi
    if [ "$PAYLOAD" = "speed" ]; then
        echo "family=$SPEED_FAMILY"
        echo "lanes=$SPEED_LANES"
        echo "rounds=$SPEED_ROUNDS"
        echo "size=$SPEED_SIZE"
        echo "dataset=$SPEED_DATASET"
        echo "rows_ladder=$SPEED_ROWS"
    fi
    echo "finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> "$OUT/leg.txt"

echo
echo "== step 10: terminate at the end of the WORK =="
leg_lease_report
leg_terminate

echo
echo "artifacts: $OUT"
if [ "$PAYLOAD" = "speed" ]; then
    echo "the arms:    $OUT/remote/logs"
    echo "next: build the table and write the row before this scrollback is"
    echo "the only place the pod's details exist:"
    echo "  python3 tools/fast_speed_table.py $OUT/remote/logs \\"
    echo "      --out bench/results/fast_speed/${STAMP}-${VENDOR}-${SPEED_FAMILY}.md"
elif [ "$KNN_LAYOUT_ONLY" = 1 ]; then
    echo "the layout results: $OUT/remote/layout-price"
    echo "read layout-console.log and layout_exit in remote/leg.txt together."
elif [ "$NVIDIA_CAMPAIGN" = 7 ]; then
    echo "release build evidence: $OUT/remote/release-build"
    echo 'Next: pack and qualify exact final wheel; build success is not publication admission.'
elif [ "$NVIDIA_CAMPAIGN" = 6 ]; then
    echo "compact diagnostic only: $OUT/remote/byte-lm-resume"
    echo "Final local all-raw comparison remains mandatory; no identity admission here."
elif [ "$NVIDIA_CAMPAIGN" = 5 ]; then
    echo "the byte LM validation results: $OUT/remote/byte-lm-validation"
    echo "read byte-lm-validation-console.log and byte_lm_validation_exit together."
elif [ "$NVIDIA_CAMPAIGN" = 4 ]; then
    echo "the training validation results: $OUT/remote/training-validation"
    echo "read training-validation-console.log and training_validation_exit together."
elif [ "$NVIDIA_CAMPAIGN" = 3 ]; then
    echo "the targeted UMAP results: $OUT/remote/umap-finish"
    echo "read umap-finish-console.log and umap_finish_exit in remote/leg.txt together."
elif [ "$NVIDIA_CAMPAIGN" = 2 ]; then
    echo "the feature results: $OUT/remote/feature-finish"
elif [ "$PAYLOAD" = "mamba" ]; then
    echo "the certificate: $OUT/remote/mamba-cert"
    echo "read results.tsv, device.csv, commit.txt, and SHA256SUMS together."
elif [ "$PAYLOAD" = "phase8" ]; then
    echo "the column:  $E1_DEST"
    echo "$E1_DEST" > "$OUT/e1_dir.txt"
    echo "next: archive/evidence/gemm/E1G_RUNBOOK.md, 'the phase8 payload'. The verdict is"
    echo "tools/e3_round_judge.sh and it is recorded in archive/evidence/E3_RESULTS.md, not"
    echo "in E1G_RESULTS.md -- one round per entry, never appended to."
else
    echo "next: archive/evidence/gemm/E1G_RUNBOOK.md, 'reading the result'. Write the row into"
    echo "E1G_RESULTS.md before the pod's details are only in this scrollback."
fi
# The two reds are separate on purpose. RED is about whether the cards can
# be believed; KEY_RED is about a credential. Neither one gets to hide the
# other, and either one makes this leg exit non-zero.
[ "$RED" = "0" ] || exit 1
[ "$KEY_RED" = "0" ] || exit 1
exit 0
