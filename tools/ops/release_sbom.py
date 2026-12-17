# SPDX-License-Identifier: Apache-2.0
"""CycloneDX inventory of the exact release assets, using hashes already paid for.

Read independent wheel manifests in parallel. The existing release audit checks
RECORD and columns.json against the shipped bytes. Do not decompress or hash
the large GPU libraries again. Assembly is ordered for byte-stable retries.
"""
import base64
import concurrent.futures
import csv
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import zipfile


def component(name, digest, kind="file"):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid SHA-256 for " + name)
    return {"type": kind, "name": name, "hashes": [{"alg": "SHA-256", "content": digest}]}


def read_wheel(path):
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        metadata, = [n for n in names if n.endswith(".dist-info/METADATA")]
        meta = BytesParser().parsebytes(wheel.read(metadata), headersonly=True)
        record = metadata.removesuffix("METADATA") + "RECORD"
        files = {}
        packs = []
        for name, checksum, size in csv.reader(io.StringIO(wheel.read(record).decode())):
            if name == record:
                continue
            if name in files or not checksum.startswith("sha256="):
                raise ValueError("invalid RECORD entry in " + path.name)
            digest = base64.b64decode(checksum[7:] + "=", altchars=b"-_", validate=True).hex()
            files[name] = component(name, digest)
            if name == "mojolearn/lib/columns.json":
                packs = json.loads(wheel.read(name)).get("packs", [])
        if set(files) != set(names) - {record}:
            raise ValueError("incomplete RECORD in " + path.name)
        files[record] = component(record, hashlib.sha256(wheel.read(record)).hexdigest())
    return meta, files, packs


def inventory(version, commit, hashes):
    """The release tool supplies its frozen commit. A local preview has no commit claim."""
    paths = sorted(hashes, key=lambda p: p.name)
    wheels = [p for p in paths if p.suffix == ".whl"]
    if not wheels or len({p.name for p in paths}) != len(paths):
        raise ValueError("expected wheels and unique asset names")
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(wheels), os.cpu_count() or 1)) as pool:
        contents = dict(zip(wheels, pool.map(read_wheel, wheels)))
    # The core wheel's index can describe a pack carried by another wheel.
    packs = {row["sha256"]: row["members"] for _, _, rows in contents.values() for row in rows}
    components = []
    for path in paths:
        if path in contents:
            meta, files, _ = contents[path]
            name = meta["Name"]
            if not name or meta["Version"] != version:
                raise ValueError("wrong wheel name or version in " + path.name)
            entry = component(name, hashes[path], "library")
            entry["purl"] = f"pkg:pypi/{name}@{version}"
            entry["properties"] = [{"name": "mojolearn:Requires-Dist", "value": str(r)}
                                   for r in meta.get_all("Requires-Dist", [])]
            if meta["License"] == "Apache-2.0":
                entry["licenses"] = [{"license": {"id": "Apache-2.0"}}]
            for item in files.values():
                members = packs.get(item["hashes"][0]["content"])
                if members:
                    item["components"] = [component(m["file"], m["sha256"]) for m in members]
            entry["components"] = [files[n] for n in sorted(files)]
        elif (path.name.startswith("mojolearn") and path.name.endswith((".tar.gz", ".mltbx", ".rb"))):
            entry = component(path.name, hashes[path])
        else:
            continue  # verifier inputs, verdicts and checksum manifests are release evidence
        entry.update({"bom-ref": path.name, "version": version})
        components.append(entry)
    root = {"type": "library", "name": "Mojolearn", "version": version}
    if commit:
        if not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError("expected a full frozen commit")
        root["externalReferences"] = [{"type": "vcs", "url": "https://github.com/mojolearn/mojolearn/commit/" + commit}]
    else:
        root["description"] = "Partial local wheel inventory. No release or source attestation."
    return {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
            "metadata": {"component": root}, "components": components}


def write(path: Path, version, commit, hashes):
    data = inventory(version, commit, hashes)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
