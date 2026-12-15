#!/usr/bin/env python3
"""Fetch only the four required files for the two cBioPortal contrast cohorts.

The cBioPortal DataHub repository stores study files in Git LFS.  This script
resolves the public LFS pointers, streams the corresponding objects, verifies
their advertised SHA-256 values, and records a compact provenance manifest.
"""

from __future__ import annotations

import csv
import argparse
import hashlib
import json
import os
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


STUDIES = ("skcm_tcga_pan_can_atlas_2018", "luad_tcga_pan_can_atlas_2018")
FILES = (
    "data_mutations.txt",
    "data_cna.txt",
    "data_clinical_patient.txt",
    "data_clinical_sample.txt",
)
RAW_ROOT = "https://raw.githubusercontent.com/cBioPortal/datahub/master/public"
LFS_BATCH = "https://github.com/cBioPortal/datahub.git/info/lfs/objects/batch"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def request_bytes(url: str, *, body: bytes | None = None, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers or {})
    with urllib.request.urlopen(req, timeout=180) as response:
        return response.read()


def resolve_lfs(study: str, name: str) -> tuple[str, str, int, str]:
    source = f"{RAW_ROOT}/{study}/{name}"
    pointer = request_bytes(source).decode("utf-8")
    oid_match = re.search(r"oid sha256:([0-9a-f]{64})", pointer)
    size_match = re.search(r"size (\d+)", pointer)
    if not (oid_match and size_match):
        raise RuntimeError(f"DataHub response was not a Git LFS pointer: {source}")
    oid, size = oid_match.group(1), int(size_match.group(1))
    payload = json.dumps(
        {"operation": "download", "transfers": ["basic"], "objects": [{"oid": oid, "size": size}]}
    ).encode("utf-8")
    response = json.loads(
        request_bytes(
            LFS_BATCH,
            body=payload,
            headers={
                "Accept": "application/vnd.git-lfs+json",
                "Content-Type": "application/vnd.git-lfs+json",
                "User-Agent": "TP53-GBM-research/1.0",
            },
        )
    )
    try:
        href = response["objects"][0]["actions"]["download"]["href"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(
            f"Git LFS did not provide a download action for {source}: "
            f"{json.dumps(response, sort_keys=True)}"
        ) from exc
    return oid, href, size, source


def stream_verified(href: str, destination: Path, expected_sha: str, expected_size: int) -> None:
    temp = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    total = 0
    request = urllib.request.Request(href, headers={"User-Agent": "TP53-GBM-research/1.0"})
    with urllib.request.urlopen(request, timeout=900) as response, temp.open("wb") as output:
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            digest.update(chunk)
            total += len(chunk)
    if total != expected_size or digest.hexdigest() != expected_sha:
        temp.unlink(missing_ok=True)
        raise RuntimeError(
            f"LFS verification failed for {destination}: size={total}/{expected_size}, "
            f"sha256={digest.hexdigest()}/{expected_sha}"
        )
    os.replace(temp, destination)


def table_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        return sum(1 for line in stream if line.strip() and not line.startswith("#")) - 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def patient_id(row: dict[str, str]) -> str:
    for key in ("PATIENT_ID", "Patient Identifier", "Tumor_Sample_Barcode", "SAMPLE_ID"):
        value = (row.get(key) or "").strip()
        if value:
            return value[:12] if value.startswith("TCGA-") else value
    return ""


def table_inventory(path: Path) -> tuple[int, set[str], set[str]]:
    count = 0
    patients: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        reader = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        if path.name == "data_cna.txt":
            for heading in reader.fieldnames or []:
                if heading.startswith("TCGA-"):
                    patients.add(heading[:12])
            for _ in reader:
                count += 1
        else:
            for row in reader:
                count += 1
                if value := patient_id(row):
                    patients.add(value)
    sites = {tss(value) for value in patients if tss(value)}
    return count, patients, sites


def tss(value: str) -> str:
    parts = value.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 and parts[0] == "TCGA" else ""


def build_provenance(study: str, directory: Path, sources: dict[str, str], fetched: str) -> dict:
    entries: dict[str, dict] = {}
    all_patients: set[str] = set()
    all_tss: set[str] = set()
    for name in FILES:
        path = directory / name
        digest = file_sha256(path)
        row_count, patients, sites = table_inventory(path)
        all_patients.update(patients)
        all_tss.update(sites)
        entries[name] = {
            "source_url": sources[name],
            "sha256": digest,
            "bytes": path.stat().st_size,
            "row_count": row_count,
            "distinct_patient_count": len(patients),
            "distinct_tissue_source_site_count": len(sites),
        }
    return {
        "study_id": study,
        "source": "cBioPortal DataHub public study (Git LFS object)",
        "downloaded_utc": fetched,
        "files": entries,
        "distinct_patient_count_across_files": len(all_patients),
        "distinct_tissue_source_site_count_across_files": len(all_tss),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provenance-only", action="store_true")
    args = parser.parse_args()
    root = Path("data/external/cbioportal")
    for study in STUDIES:
        directory = root / study
        directory.mkdir(parents=True, exist_ok=True)
        fetched = utc_now()
        archive_url = f"https://datahub.assets.cbioportal.org/{study}.tar.gz"
        sources: dict[str, str] = {name: f"{archive_url}#{study}/{name}" for name in FILES}
        for name in FILES:
            if args.provenance_only:
                if not (directory / name).is_file():
                    raise FileNotFoundError(directory / name)
                continue
            oid, href, size, source = resolve_lfs(study, name)
            sources[name] = source
            destination = directory / name
            if destination.exists() and destination.stat().st_size == size:
                actual = file_sha256(destination)
                if actual == oid:
                    print(f"{study}/{name}: already verified ({size} bytes)", flush=True)
                    continue
            print(f"{study}/{name}: downloading {size} bytes", flush=True)
            stream_verified(href, destination, oid, size)
            print(f"{study}/{name}: verified sha256:{oid}", flush=True)
        provenance = build_provenance(study, directory, sources, fetched)
        (directory / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(provenance, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
