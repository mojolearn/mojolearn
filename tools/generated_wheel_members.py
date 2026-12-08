"""Wheel Python members the builders generate from files outside python/.

bindings/macos/build_release_wheel.sh and bindings/linux/pack_wheel.py copy
these sources into the package under new names (tools/release_rehearsal.py
stages the same layout). None of them is tracked under bindings/mojolearn/
(bindings/.gitignore), so a wheel member is checked against its SOURCE path at
the build commit, never against python/<member>.

Keep this table in step with the copies in those three builders.
"""

#: Fixed member -> source path (repository-relative). The harness copies
#: (mojolearn/_identity_break.py, mojolearn/_identity_lane_<stem>.py) went
#: with the old Python verify (their sources are at 838ad63a2e); the builders
#: no longer copy them in.
FIXED = {
    'mojolearn/_identity_trace_diff.py': 'tools/identity_trace_diff.py',
}


def source_path(member):
    """The repository-relative source of generated wheel member `member`,
    or None when `member` is not a generated Python member."""
    return FIXED.get(member)
