import json
import tempfile
import unittest
from pathlib import Path

from ctp3.adapters import load_dataset
from ctp3.config import Config


class OfficialAdapterTests(unittest.TestCase):
    def test_manifest_package_is_read_with_explicit_targets_and_unit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "manifest.json").write_text(json.dumps({
                "prediction_origin_utc": "2026-08-28T12:00:00Z",
                "field_unit": "dBV/m",
                "target_cells": [
                    {"cell_id": f"T{i}", "east_m": i * 100, "north_m": i * 80}
                    for i in range(1, 6)
                ],
                "grid_spec": {
                    "origin_east_m": 0,
                    "origin_north_m": 0,
                    "step_m": 10,
                    "width_m": 1000,
                    "height_m": 1000,
                    "altitude_m": 0,
                },
                "files": {
                    "field": ["field.csv"],
                    "occupancy": ["occupancy.csv"],
                    "track": ["track.csv"],
                },
            }), encoding="utf-8")

            field_lines = ["snapshot_utc,east_m,north_m,value_dbv_m,cell_id,round_id"]
            for minute in range(3):
                for i in range(1, 6):
                    field_lines.append(
                        f"2026-08-28T11:5{minute}:00Z,{i * 100},{i * 80},{40 + i},{i},round1"
                    )
            (root / "field.csv").write_text("\n".join(field_lines) + "\n", encoding="utf-8")

            occ_lines = ["t_utc,source,channel_id,center_hz,bandwidth_hz,pct,window_s"]
            for minute in range(3):
                for source, channel in (("S1", "CH1"), ("S2", "CH2")):
                    occ_lines.append(
                        f"2026-08-28T11:5{minute}:00Z,{source},{channel},100000000,25000,12.5,60"
                    )
            (root / "occupancy.csv").write_text("\n".join(occ_lines) + "\n", encoding="utf-8")

            track_lines = ["trajectory_id,t_utc,east_m,north_m,source_id,round_id"]
            for minute in range(3):
                for track in ("A", "B"):
                    track_lines.append(
                        f"{track},2026-08-28T11:5{minute}:00Z,{minute * 10},{minute * 5},S1,round1"
                    )
            (root / "track.csv").write_text("\n".join(track_lines) + "\n", encoding="utf-8")

            ds = load_dataset(root, Config())

            self.assertEqual(ds.target_cells[0].cell_id, "T1")
            self.assertEqual(len(ds.target_cells), 5)
            self.assertEqual(ds.field[0].unit, "dBV/m")
            self.assertEqual(ds.field_unit, "dBV/m")
            self.assertEqual(len(ds.field), 15)
            self.assertEqual(len(ds.occupancy), 6)
            self.assertEqual(len(ds.tracks), 6)
            self.assertEqual(ds.field[0].round_id, "round1")
            self.assertEqual(ds.occupancy[0].channel_id, "CH1")


if __name__ == "__main__":
    unittest.main()
