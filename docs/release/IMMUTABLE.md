# Publishing immutable GitHub releases

Start with a fresh release after the current publication has finished. Enable
[release immutability](https://docs.github.com/en/code-security/concepts/supply-chain-security/immutable-releases)
in the GitHub repository before staging. The release tool checks the setting and never changes it.
Existing releases keep their original settings.

1. The candidate step uploads the frozen inputs to a draft, checks GitHub's SHA-256 digest for each file,
   then publishes the prerelease `gate-inputs-<version>-<commit12>`. The GPU machines can fetch those
   files without credentials. Dispatch the [MATLAB workflow](MATLAB.md) on this tag.
2. Once the gates pass, the publish step checks the local files against the staged digests. It uploads
   the same files, the verdict tables, the tested MATLAB toolbox and its checksum to a second draft.
   This costs another upload. It adds no compilation or device verification.
3. The tool publishes that draft as `release-candidate-<version>-<commit12>` and checks that GitHub
   locked the assets and the tag at the frozen commit. TestPyPI and PyPI use that tag. Promotion changes
   only the displayed title and release status. The [Homebrew formula](HOMEBREW.md) keeps its URLs.
   The separate version and Go module tags have their own lifecycle. GitHub locks the tags attached to
   the two releases.

Retry an interrupted upload with the same release step and files. The tool adds missing draft files only.
If any uploaded file is unexpected or differs, inspect the draft before proceeding. For a published
prerelease with incorrect assets, correct the source and freeze a new commit. Never reuse a published
tag or replace files. A correction to an already distributed package needs a new version.
If the final GitHub promotion fails after the tool has recorded both tags as pushed, retry the record
step. It resumes the metadata edit without creating a second evidence commit or pushing tags again.

## Security inbox

The local release command refreshes a private snapshot when starting a freeze and when asked to publish.
The check uses the maintainer's GitHub CLI session. It reads open Dependabot and secret scanning alerts,
draft advisories and incoming reports. A failed feed or disabled private reporting gives a warning.
Check the snapshot before requesting publication. The command prints a reminder and continues.
It does not start an AI service, send reports or wait for review. An agent preparing the release follows
the instructions in `AGENTS.md`. A manual Actions dispatch skips this local check.

Run `python3 tools/ops/security_inbox.py` for a fresh snapshot between releases. Exit status 1 means the
snapshot is incomplete or the refresh failed. Check the timestamp. Only the local account should have
access to `~/mojolearn-security/inbox.json`. Keep it out of Git, Actions and release artifacts.
No mailbox access or email forwarding is needed. GitHub notification preferences remain separate.
