"""Input adapters: legacy history CSVs and official/handover packages."""
from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..schema import CanonicalDataset, TargetCell
from .legacy_csv import LegacyCsvAdapter
from .official import OfficialAdapter
from .official_json import OfficialJsonAdapter, looks_like_official_json


def load_dataset(root: str | Path, config: Config) -> CanonicalDataset:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"history path not found: {root}")
    if root.is_file():
        raise ValueError("history input must be a directory")
    if (root / "manifest.json").exists():
        ds = OfficialAdapter(root, config).load()
    elif looks_like_official_json(root):
        ds = OfficialJsonAdapter(root, config).load()
    else:
        ds = LegacyCsvAdapter(root, config).load()
    ds.target_cells = ds.target_cells or target_cells_from_config(config)
    if ds.target_cells and not ds.grid_spec.target_cells:
        ds.grid_spec.target_cells = list(ds.target_cells)
    ds.validate()
    return ds


def target_cells_from_config(config: Config) -> list[TargetCell]:
    raw = config.get("service.target_cells", []) or []
    out: list[TargetCell] = []
    for index, item in enumerate(raw):
        if isinstance(item, TargetCell):
            out.append(item)
            continue
        if isinstance(item, dict):
            cid = str(item.get("cell_id") or item.get("id") or f"T{index + 1}")
            out.append(TargetCell(
                cell_id=cid,
                east_m=float(item["east_m"]),
                north_m=float(item["north_m"]),
                up_m=(float(item["up_m"]) if item.get("up_m") is not None else None),
            ))
            continue
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            out.append(TargetCell(str(item[0]), float(item[1]), float(item[2])))
            continue
        raise ValueError(f"invalid service.target_cells entry: {item!r}")
    return out

