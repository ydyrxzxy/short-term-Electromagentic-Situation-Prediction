"""Small dependency-free readers and safe writers."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def read_table(path: str | Path) -> list[dict[str, Any]]:
    """Read CSV/TSV/JSON/JSONL into a list of dictionaries.

    Encoding is tried in a pragmatic order: UTF-8 with BOM, UTF-8, then
    GB18030 (common for Windows-produced Chinese CSVs).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_exc = None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                with path.open("r", encoding=enc, newline="") as f:
                    reader = csv.DictReader(f)
                    if not reader.fieldnames:
                        raise ValueError(f"CSV has no header: {path}")
                    return [dict(row) for row in reader]
            except UnicodeDecodeError as exc:
                last_exc = exc
                continue
        raise last_exc  # type: ignore[misc]
    if suffix == ".json":
        obj = read_json(path)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ("records", "rows", "data", "items"):
                value = obj.get(key)
                if isinstance(value, list):
                    return [x for x in value if isinstance(x, dict)]
            raise ValueError(f"JSON object does not contain a record list: {path}")
        raise ValueError(f"unsupported JSON root: {path}")
    if suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        rows.append(item)
        return rows
    raise ValueError(f"unsupported table format: {path.suffix} (supported: .csv/.json/.jsonl)")


def write_csv(path: str | Path, header: list[str], rows: Iterable[list[Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def input_fingerprint(paths: Iterable[Path]) -> dict[str, Any]:
    """Cheap, non-invasive fingerprint for the manifest.

    For files smaller than 128 MB the content hash is included.  For very
    large raw files we record path/size/mtime instead of reading everything.
    """
    items = []
    for path in sorted(Path(p) for p in paths):
        if not path.exists() or not path.is_file():
            continue
        st = path.stat()
        item = {"path": str(path), "size": st.st_size}
        if st.st_size <= 128 * 1024 * 1024:
            item["sha256"] = sha256_file(path)
        else:
            item["mtime_ns"] = st.st_mtime_ns
        items.append(item)
    combined = json.dumps(items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {"files": items, "hash": hashlib.sha256(combined).hexdigest()}


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

