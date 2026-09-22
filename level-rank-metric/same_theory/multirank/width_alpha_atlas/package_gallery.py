"""Package the self-contained gallery and compact reproduction materials.

Bulk evaluated map arrays and the full rendered collection remain in their
separate data/figure ZIPs. This command never reads browser profiles or secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from direct_wzw_progress import progress_run

REPRESENTATIVES = (
    "N4_k2_EF_config1",
    "N3_k4_HEF_config1",
    "N2_k5_EFEF_config1",
    "N5_k2_connected_HHHH_7_config1",
    "N4_k3_TT_config1",
    "N2_k4_TEF_config1",
)
TOP_SUFFIXES = {".html", ".md", ".py", ".json", ".xml", ".css", ".js"}
REPORT_SUFFIXES = {".json", ".md", ".xml", ".txt"}
EXCLUDED_WORDS = ("smoke", "benchmark", "profile", "__pycache__")
REQUIRED = (
    "index.html", "README.md", "COVERAGE.md", "coverage.json",
    "COLLABORATOR_SUMMARY.md", "styles.json", "data/manifest.json",
    "rendered/plots.json", "coefficients/metadata.json",
    "precision_checks/results.json", "supporting/results.json",
    "bundles/catalogue_data.json", "bundles/catalogue_figures.json",
)


def excluded(relative):
    value = relative.as_posix().lower()
    return any(word in value for word in EXCLUDED_WORDS) or value.endswith(".zip")


def selection(root):
    """Explicit allow-list; never traverse bulk collections or browser state."""
    root = root.resolve()
    selected = set()

    def add(path):
        if not path.is_file() or path.is_symlink():
            return
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"Asset escapes the atlas directory: {path.name}")
        relative = resolved.relative_to(root)
        if not excluded(relative):
            selected.add(resolved)

    def add_reports(folder):
        # Prune before descent so profile files are not even inspected.
        for current, directories, filenames in os.walk(folder, followlinks=False):
            current = Path(current)
            directories[:] = [name for name in directories
                              if not excluded((current / name).relative_to(root))
                              and not (current / name).is_symlink()]
            for name in filenames:
                path = current / name
                if path.suffix.lower() in REPORT_SUFFIXES:
                    add(path)
                elif path.suffix.lower() == ".png" and path.stat().st_size <= 2_000_000:
                    add(path)

    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in TOP_SUFFIXES:
            if not path.name.startswith(("publication_", "gallery_package_plan")):
                add(path)
    for directory in ("coefficients", "supporting", "legacy_figures", "precision_checks"):
        folder = root / directory
        if folder.is_dir():
            for path in folder.rglob("*"):
                if path.is_file():
                    add(path)
    for folder in root.glob("verification_*"):
        if folder.is_dir() and not excluded(folder.relative_to(root)):
            add_reports(folder)
    for folder in [root / "visual_checks", *root.glob("browser_check*"), *root.glob("browser_verification*")]:
        if folder.is_dir() and not excluded(folder.relative_to(root)):
            add_reports(folder)
    for relative in ("data/manifest.json", "rendered/plots.json",
                     "bundles/catalogue_data.json", "bundles/catalogue_figures.json"):
        add(root / relative)
    for identifier in REPRESENTATIVES:
        for extension in ("png", "pdf"):
            add(root / "rendered" / "figures" / f"{identifier}_comparison.{extension}")
    return sorted(selected, key=lambda path: path.relative_to(root).as_posix())


def readiness(root):
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    missing += [f"rendered/figures/{identifier}_comparison.{extension}"
                for identifier in REPRESENTATIVES for extension in ("png", "pdf")
                if not (root / "rendered" / "figures" / f"{identifier}_comparison.{extension}").is_file()]
    issues = []
    if not missing:
        coverage = json.loads((root / "coverage.json").read_text(encoding="utf-8"))
        plots = json.loads((root / "rendered/plots.json").read_text(encoding="utf-8"))
        if len(coverage.get("maps", [])) != 797:
            issues.append("Coverage does not contain all 797 comparisons")
        if len(plots.get("maps", [])) != 797 or plots.get("running", True):
            issues.append("The 797-map render is not marked complete")
        if "data:image/webp;base64," not in (root / "index.html").read_text(encoding="utf-8"):
            issues.append("The gallery does not contain embedded previews")
    return {"ready": not missing and not issues, "missing": missing, "issues": issues}


def fingerprints(path):
    digest, crc = hashlib.sha256(), 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            crc = zlib.crc32(block, crc)
    return digest.hexdigest(), f"{crc & 0xffffffff:08x}"


def package(root, destination, files, run, archive_name="gallery_and_reproduction.zip"):
    archive_path = destination / archive_name
    if archive_path.exists():
        raise FileExistsError("Refuse to replace an existing gallery archive")
    records = []
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        with run.task("Gallery assets", total=len(files), unit="files") as task:
            for path in files:
                name = path.relative_to(root).as_posix()
                before = path.stat()
                digest, crc, size = hashlib.sha256(), 0, 0
                info = zipfile.ZipInfo.from_file(path, arcname=name)
                info.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as source, archive.open(info, "w") as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(block)
                        digest.update(block)
                        crc = zlib.crc32(block, crc)
                        size += len(block)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f"Source changed while being packaged: {name}")
                records.append({"file": name, "bytes": size, "sha256": digest.hexdigest(),
                                "crc32": f"{crc & 0xffffffff:08x}"})
                task.advance()
        guide = (
            "WZW 301 x 301 width/alpha atlas: gallery and reproduction materials\n\n"
            "VIEWING: Open index.html directly in a browser. All 797 comparison\n"
            "previews are embedded, so gallery viewing requires no Python or repo\n"
            "checkout. The six featured comparison PNG/PDF pairs, supporting\n"
            "figures, and historical figures are included in this package.\n\n"
            "FULL DOWNLOADS: Other full-resolution figures and evaluated map arrays\n"
            "are in the separately published figure/data ZIPs linked by the gallery.\n"
            "Extract those beside index.html while preserving relative paths.\n\n"
            "REPRODUCTION: The scripts import the upstream exact WZW machinery and\n"
            "the project's Progress Relay wrapper. They require a matching repository\n"
            "checkout and its existing CPU virtual environment; this ZIP alone is\n"
            "not a standalone Python installation. Put its contents at\n"
            "level-rank-metric/same_theory/multirank/width_alpha_atlas within that\n"
            "checkout. Follow README.md for commands and the user's local Progress\n"
            "Relay guide for private environment-based configuration.\n\n"
            "INTEGRITY: GALLERY_CONTENTS.json records SHA256 and CRC32 of each source\n"
            "asset. The external catalogue_gallery.json records the ZIP SHA256 and\n"
            "CRC32 and confirms a complete ZIP CRC check. No bulk arrays, browser\n"
            "profiles, temporary smoke results, credentials, or nested ZIPs are included.\n"
        ).encode("utf-8")
        archive.writestr("GALLERY_README.txt", guide)
        archive.writestr("GALLERY_CONTENTS.json", json.dumps({"files": records,
                            "generated_files": ["GALLERY_README.txt", "GALLERY_CONTENTS.json"]}, indent=2) + "\n")
    with run.task("Archive integrity", total=1, unit="archives") as task:
        with zipfile.ZipFile(archive_path) as check:
            bad = check.testzip()
            if bad is not None:
                raise RuntimeError(f"ZIP CRC verification failed: {bad}")
            zip_entries = [{"file": row.filename, "bytes": row.file_size,
                            "compressed_bytes": row.compress_size, "crc32": f"{row.CRC:08x}"}
                           for row in check.infolist()]
        digest, crc = fingerprints(archive_path)
        task.advance()
    return {"file": archive_path.name, "bytes": archive_path.stat().st_size,
            "sha256": digest, "crc32": crc, "crc_verified": True,
            "contents": [row["file"] for row in zip_entries], "entries": zip_entries,
            "source_files": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=HERE / "bundles")
    parser.add_argument("--archive-name", default="gallery_and_reproduction.zip")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan-file", type=Path)
    parser.add_argument("--max-mb", type=float, default=100.0)
    args = parser.parse_args()
    if Path(args.archive_name).name != args.archive_name or not args.archive_name.endswith(".zip"):
        raise ValueError("Archive name must be a plain ZIP filename")
    root = args.atlas.resolve()
    files = selection(root)
    state = readiness(root)
    source_bytes = sum(path.stat().st_size for path in files)
    result = {"kind": "gallery", "status": "selection_only" if args.dry_run else "pending",
              "source_file_count": len(files), "uncompressed_source_bytes": source_bytes,
              "readiness": state, "archives": [],
              "format": "Independent standard ZIP; extract at the atlas directory alongside separate bulk archives",
              "viewing": "Standalone HTML with embedded previews; no Python required",
              "reproduction": "Requires the matching repository checkout, upstream exact machinery and project CPU virtual environment"}
    started = time.perf_counter()
    with progress_run("WZW gallery package", "Compact offline gallery and reproducible coefficient materials; bulk data and figures remain separate") as run:
        result["connected"] = run.wait_connected(timeout=10)
        if args.dry_run:
            with run.task("Asset selection", total=1, unit="plans") as task:
                result["selected_files"] = [path.relative_to(root).as_posix() for path in files]
                task.advance()
        else:
            if not state["ready"]:
                raise RuntimeError("Gallery is not complete: " + json.dumps(state))
            args.output.mkdir(parents=True, exist_ok=True)
            catalogue = args.output / "catalogue_gallery.json"
            if catalogue.exists():
                raise FileExistsError("Refuse to replace a completed gallery catalogue")
            record = package(root, args.output, files, run, args.archive_name)
            result["archives"].append(record)
            if record["bytes"] > args.max_mb * 1_000_000:
                raise RuntimeError("Gallery ZIP exceeds the requested size cap; preserved for inspection without a completed catalogue")
            result["status"] = "complete"
    result["flush"] = run.flush_ok
    result["seconds"] = time.perf_counter() - started
    if args.dry_run and args.plan_file:
        with args.plan_file.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    elif not args.dry_run:
        with (args.output / "catalogue_gallery.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"status": result["status"], "source_files": len(files),
                      "uncompressed_source_bytes": source_bytes,
                      "ready": state["ready"], "missing": state["missing"],
                      "archives": [{key: row[key] for key in ("file", "bytes", "sha256", "crc_verified")} for row in result["archives"]],
                      "connected": result["connected"], "flush": result["flush"],
                      "seconds": result["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
