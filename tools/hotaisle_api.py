#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/hotaisle_api.py -- the Hot Aisle API answers read for tools/hotaisle_vm_lib.sh (lane hotaisle-restore-1,
2026-12-01; restored from the Hot Aisle runner removed 2026-11-18 at 7c1aad6561, its inline `ha_py` parser).

    python3 tools/hotaisle_api.py <what> <body.json> [args...]

Reads one saved API body (never the key, never the network) and prints one line. A body that does not parse prints
the "unknown" answer of <what>; the caller decides. Pure functions below are what tools/test_hotaisle_amd.py tests.

THE SHAPE THE RELEASE RENTS: a VIRTUAL MACHINE whose GPUs are all AMD Instinct MI300X (gfx942, the target the
mojolearn-amd wheel is compiled for), ONE or TWO of them, the cheapest first. The hardware class of the AMD column
is the GPU model, not how many the VM carries (2026-12-01: for three days the only AMD machine on any provider was
Hot Aisle's 2x MI300X VM, and the 1x-only rule refused it). Any other offering (another GPU model, a mixed list,
more than two GPUs: priced past what a record needs) is REFUSED and named, never rented.
Bare metal (the removed shared-host mode, 8x MI300X, an 8-hour minimum billed up front) is not offered here.
"""
import json
import sys

#: the only GPU model and count the release rents (rocminfo must then read gfx942 on the box)
WANT_MODEL = "MI300X"
WANT_COUNTS = (1, 2)
WANT_COUNT = 1  # the count named first in messages
#: the billing minimum assumed when an offering does not state MinimumReservationMinutes (Hot Aisle bare metal bills
#: 8 hours up front; a VM offering states its own, 1 minute for the 1x MI300X VM when last seen, 2026-09)
DEFAULT_MIN_MINUTES = 480


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001 - an unreadable body is "unknown", decided by the caller
        return None


def gpus_of(offer):
    """[(model, count)] of one offering's Specs.gpus."""
    specs = (offer or {}).get("Specs") or {}
    return [(str(g.get("model") or "?"), int(g.get("count") or 0)) for g in (specs.get("gpus") or [])]


def describe(offer):
    """'<n>x <models>' of one offering, for refusals and the stock line."""
    g = gpus_of(offer)
    return "%dx %s" % (sum(c for _, c in g), ",".join(m for m, _ in g) or "no-gpu")


def is_wanted(offer):
    g = gpus_of(offer)
    return bool(g) and all(m == WANT_MODEL for m, _ in g) and sum(c for _, c in g) in WANT_COUNTS


def where(offer):
    """The offering's location, when the listing names one."""
    o = offer or {}
    specs = o.get("Specs") or {}
    for k in ("Location", "Region", "Datacenter", "location", "region", "datacenter"):
        v = o.get(k) or specs.get(k)
        if v:
            return str(v).replace(" ", "_")
    return "hotaisle"


def pick(body):
    """(offer, why): the cheapest 1x MI300X VM offering with Quantity > 0, or (None, the reason there is none).
    A null or empty listing is "nothing free"; offerings of another shape are named as refused."""
    if body is None:
        return None, "the listing is empty (null): no VM of any shape is free"
    if not isinstance(body, list):
        return None, "the listing is not a list (%s)" % type(body).__name__
    free = [o for o in body if isinstance(o, dict) and (o.get("Quantity") or 0) > 0]
    wanted = [o for o in free if is_wanted(o)]
    if wanted:
        wanted.sort(key=lambda o: (o.get("OnDemandPrice") or 0, -(o.get("Quantity") or 0)))
        return wanted[0], ""
    if not free:
        return None, "no VM of any shape is free (%d offering(s), all quantity 0)" % len(body)
    refused = sorted({describe(o) for o in free})
    return None, "refused: only %s offered; the release rents a 1x or 2x %s VM (gfx942) only" % (
        "; ".join(refused), WANT_MODEL)


def min_minutes(offer):
    v = (offer or {}).get("MinimumReservationMinutes")
    try:
        v = int(v)
    except (TypeError, ValueError):
        return DEFAULT_MIN_MINUTES
    return v if v > 0 else DEFAULT_MIN_MINUTES


def stock_line(body):
    """(rc, line): 0 and `STOCK amd <size> <where> $<price>/h min-billed=<m>min`, or 3 and `NO-STOCK amd: ...`."""
    offer, why = pick(body)
    if offer is None:
        return 3, "NO-STOCK amd: hotaisle: " + why
    cents = int(offer.get("OnDemandPrice") or 0)
    if cents <= 0:
        return 3, "NO-STOCK amd: hotaisle: the 1x MI300X offering shows no OnDemandPrice, so a lease cannot be priced"
    return 0, "STOCK amd %dx-MI300X-VM %s $%d.%02d/h min-billed=%dmin cores=%s quantity=%s" % (
        sum(c for _, c in gpus_of(offer)), where(offer), cents // 100, cents % 100, min_minutes(offer),
        (offer.get("Specs") or {}).get("cpu_cores"), offer.get("Quantity"))


def main(argv):
    what, path, args = argv[0], argv[1], argv[2:]
    d = load(path)
    if what == "teams":            # <team>: "<operator yes|no> <max VMs>"
        for t in d or []:
            if isinstance(t, dict) and t.get("handle") == args[0]:
                print("yes" if "operator" in (t.get("effective_roles") or []) else "no",
                      t.get("maximum_virtual_machines", 0))
                break
        else:
            print("absent 0")
    elif what == "balance":
        print(d.get("available_balance", -1) if isinstance(d, dict) else -1)
    elif what == "sshkey":         # <fingerprint>
        print("yes" if isinstance(d, list) and any(k.get("fingerprint") == args[0] for k in d) else "no")
    elif what == "stock":
        rc, line = stock_line(d)
        print(line)
        return rc
    elif what == "pick":           # <specs out>: "found <cents/h> <min minutes> <cores> <where>" or "none <why>"
        offer, why = pick(d)
        if offer is None:
            print("none " + why)
        else:
            with open(args[0], "w") as fh:
                json.dump(offer["Specs"], fh)
            print("found %d %d %s %s" % (int(offer.get("OnDemandPrice") or 0), min_minutes(offer),
                                         (offer.get("Specs") or {}).get("cpu_cores") or 0, where(offer)))
    elif what == "vm":             # "<name>\t<deployment_id>\t<ip>\t<port>"
        v = d if isinstance(d, dict) else {}
        sa = v.get("ssh_access") or {}
        print("\t".join(str(x) for x in [v.get("name") or "-", v.get("deployment_id") or "-",
                                         sa.get("ip_address") or v.get("ip_address") or "-", sa.get("port") or 22]))
    elif what == "desc":
        print((d.get("description") or "") if isinstance(d, dict) else "")
    elif what == "state":
        print(d.get("state", "unknown") if isinstance(d, dict) else "unknown")
    elif what == "count":
        print(len(d) if isinstance(d, list) else -1)
    elif what == "inlist":         # <ref> [<name>]
        if not isinstance(d, list):
            print("unknown")
        else:
            refs = {x for x in args if x}
            print("yes" if any(v.get("name") in refs or v.get("deployment_id") in refs for v in d) else "no")
    elif what == "ids":
        for v in d if isinstance(d, list) else []:
            print(v.get("deployment_id", ""), v.get("name", ""))
    else:
        print("hotaisle_api: unknown query %r" % what, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
