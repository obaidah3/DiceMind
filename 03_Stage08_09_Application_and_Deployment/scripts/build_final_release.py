from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release_manifest.json"
OUTPUT = ROOT.parent / "DiceMind_Stage08_09_Release_Candidate.zip"
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".git", ".venv"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def included_files() -> list[Path]:
    paths = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if path.suffix in EXCLUDE_SUFFIXES:
            continue
        if path == MANIFEST:
            continue
        paths.append(path)
    return sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())


def main() -> None:
    files = included_files()
    rows = [
        {
            "path": p.relative_to(ROOT).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": sha256(p),
        }
        for p in files
    ]
    manifest = {
        "release": "DiceMind Stage 08-09 Release Candidate",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "manifest_excludes_itself": True,
        "file_count_excluding_manifest": len(rows),
        "files": rows,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if OUTPUT.exists():
        OUTPUT.unlink()
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
        zf.write(MANIFEST, MANIFEST.relative_to(ROOT).as_posix())

    with zipfile.ZipFile(OUTPUT, "r") as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
        names = set(zf.namelist())
        assert "app.py" in names
        assert "DiceMind_Final_Project_Report.docx" in names
        assert "DiceMind_Final_Presentation.pptx" in names
        assert "notebooks/08_09_Quickstart.ipynb" in names
        assert "release_manifest.json" in names
        for row in rows:
            data = zf.read(row["path"])
            assert len(data) == row["size_bytes"], row["path"]
            assert hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]

    print(json.dumps({
        "status": "PASS",
        "zip": str(OUTPUT),
        "zip_size_bytes": OUTPUT.stat().st_size,
        "manifest_files": len(rows),
        "zip_entries": len(rows) + 1,
        "model_files": len(list((ROOT / "models").glob("*.zip"))),
        "crc": "PASS",
        "manifest_sha256": sha256(MANIFEST),
    }, indent=2))


if __name__ == "__main__":
    main()
