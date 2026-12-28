"""Round safety, time axes and model routing in the V1.0.1 portable build."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import json
import shutil

import numpy as np

from ctp3 import matchday
from ctp3.config import Config,load_config
from ctp3.engines.match import validated_level
from ctp3.io import read_json,write_json
from ctp3.timeutil import to_iso,parse_time

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT/"configs"


class RoundTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/"输出目录"
        self.h = self.root/"输入 案例"
        self.h.mkdir()
        write_json(self.h/"field.json",dict(grids=[
            dict(grid_id=f"G{i}",values=[-90.+i]*10) for i in range(5)]))
        write_json(self.h/"occupancy.json",dict(channel=[dict(source_id="A",occupancy=55.)]))
        self.history([0,60,180,300,599])

    def history(self,times):
        write_json(self.h/"track.json",dict(tracks=[dict(points=[
            dict(t=t,x=13,y=36,z=3.) for t in times])]))

    def run_case(self,**kw):
        kw.setdefault("requested","robust")
        return matchday.run_round(self.h,self.out,CONFIGS,**kw)

    def test_same_second_runs_do_not_reuse_results(self):
        write_json(self.h/"pred_track.json",{"invalid":True})
        a,b = self.run_case(),self.run_case()
        self.assertNotEqual(a["output"],b["output"])
        self.assertEqual((a["start"],a["end"]),(600.,900.))
        self.assertNotIn("pred_track.json",a["input_sha256"])
        self.assertEqual(list(a["files"]),["task3.zip"])
        with ZipFile(Path(a["output"])/"task3.zip") as archive:
            self.assertEqual(set(archive.namelist()),set(matchday.PREDICTIONS))
            row = json.loads(archive.read("pred_track.json"))["tracks"][0]
            self.assertNotIn("source_id",row)
            self.assertEqual([p["t"] for p in row["points"]],list(range(600,901,5)))

    def test_cutoff_and_fractional_time_preserved(self):
        base = datetime(2026,2,1,5,0,0,500000,tzinfo=timezone(timedelta(hours=8)))
        self.history([(base+timedelta(seconds=i)).isoformat() for i in (12,20,300,400,500)])
        stamp = (base+timedelta(seconds=600)).isoformat()
        r = self.run_case(origin=stamp)
        self.assertEqual(parse_time(r["start"]),parse_time(stamp))
        self.assertEqual(parse_time(r["end"]),parse_time(stamp)+timedelta(minutes=5))
        self.assertEqual(to_iso(base),to_iso(parse_time(stamp)-timedelta(seconds=600)))
        with self.assertRaisesRegex(ValueError,"起报后"):
            self.run_case(origin=base.isoformat())
        self.assertEqual(len(list(self.out.iterdir())),1)

    def test_no_round_on_missing_or_changed_input(self):
        dest = self.h/"field.json"
        real_run = matchday.run_predict
        def change(*args,**kwargs):
            result = real_run(*args,**kwargs)
            dest.write_text("{}",encoding="utf-8")
            return result
        with patch.object(matchday,"run_predict",side_effect=change):
            with self.assertRaisesRegex(ValueError,"发生变化"):
                self.run_case()
        self.assertEqual(list(self.out.iterdir()),[])
        dest.unlink()
        with self.assertRaisesRegex(ValueError,"field.json"):
            self.run_case()
        self.assertEqual(list(self.out.iterdir()),[])

    def test_invalid_types_duplicate_keys_future_data(self):
        p = self.h/"occupancy.json"
        p.write_text('{"channel":[],"channel":[]}',encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"字段重复"):
            self.run_case()
        for v in (False,101.):
            write_json(p,dict(channel=[dict(source_id="A",occupancy=v)]))
            with self.assertRaises(ValueError):
                self.run_case()
        write_json(p,dict(channel=[dict(source_id="A",occupancy=59.)]))
        self.history([0,601])
        with self.assertRaisesRegex(ValueError,"超过十分钟"):
            self.run_case()
        self.assertEqual(list(self.out.iterdir()),[])

    def test_explicit_uncalibrated_unit_refused(self):
        path = self.h/"field.json"
        grids = read_json(path)
        grids["grids"][0]["unit"] = "dBμV"
        write_json(path,grids)
        with self.assertRaisesRegex(ValueError,"标定"):
            self.run_case()

    def test_auxiliary_failure_can_be_bypassed_explicitly(self):
        write_json(self.h/"occupancy_minutes.json",dict(sources={"wrong":[0.,0.]}))
        write_json(self.h/"signals.json",dict(signals=[]))
        with self.assertRaisesRegex(ValueError,"源编号"):
            self.run_case()
        basic = self.run_case(basic=True)
        self.assertEqual(set(basic["input_sha256"]),set(matchday.CORE))
        write_json(self.h/"occupancy_minutes.json",dict(sources={"A":[None,54.,55.,None,58.]}))
        report = self.run_case()
        self.assertIn("combined.zip",report["files"])
        with ZipFile(Path(report["output"])/"combined.zip") as z:
            self.assertEqual(len(z.namelist()),7)
            self.assertNotIn("occupancy_minutes.json",z.namelist())
            self.assertEqual(z.read("occupancy.json"),(self.h/"occupancy.json").read_bytes())

    def test_archive_with_wrong_boundary_not_published(self):
        real_run = matchday.run_predict
        def corrupt(*args,**kwargs):
            result = real_run(*args,**kwargs)
            root = Path(args[1])
            path = root/"official/pred_track.json"
            tr = read_json(path)
            for p in tr["tracks"][0]["points"]:
                p["t"] += 1
            write_json(path,tr)
            with ZipFile(root/"task3.zip","w") as archive:
                for name in matchday.PREDICTIONS:
                    archive.write(root/"official"/name,name)
            return result
        with patch.object(matchday,"run_predict",side_effect=corrupt):
            with self.assertRaisesRegex(ValueError,"起报边界"):
                self.run_case()
        self.assertEqual(list(self.out.iterdir()),[])

    def test_complete_chain_or_known_backup(self):
        d = self.root/"cfg"
        d.mkdir()
        for name in ("competition_v101.json","official_pipeline.json","robust_v1.json","v1_selectors.json"):
            shutil.copyfile(CONFIGS/name,d/name)
        report = matchday.run_round(self.h,self.out,d)
        self.assertEqual(report["profile"],"default")
        self.assertTrue(report["fallback_used"])
        self.assertEqual(set(report["model_hashes"]),{"selectors"})
        (d/"v1_selectors.json").write_bytes(b"{}")
        robust = matchday.run_round(self.h,self.out,d)
        self.assertEqual(robust["profile"],"robust")
        self.assertTrue(robust["fallback_used"])
        self.assertFalse(robust["model_hashes"])

    def test_level_guard_uses_only_prefixes(self):
        h = np.arange(10.)+45.
        t = np.arange(-10.,0.)
        prior = np.full(5,42.),1.,"robust_level"
        seen = []
        def candidate(x,t,*args,**kw):
            seen.append((len(x),t[-1],kw["end"]))
            return np.full(5,53.),1.,"new"
        with patch("ctp3.engines.match.field_forecast",return_value=prior), \
             patch("ctp3.engines.match.guarded",side_effect=candidate):
            p = validated_level(h,t,prior,True,"a",[],[],end=-1)
            self.assertEqual(p[2],"validated_new")
            self.assertEqual(seen,[(10,-1,-1),(7,-4,-4),(8,-3,-3)])
            y = np.full(10,42.)
            self.assertIs(validated_level(y,t,prior,True,"a",[],[],end=-1),prior)
        self.assertIs(validated_level(h,t,prior,True,"a",[],[]),prior)

    def test_load_model_isolation(self):
        params = dict(field=dict(targets=[{"x":0.}]))
        cfg = Config(params)
        cfg.get("field.targets")[0]["x"] = 2.
        self.assertEqual(params["field"]["targets"][0]["x"],0.)
        a = load_config(CONFIGS/"official_pipeline.json")
        a.get("track.gain_model")["trees"].clear()
        b = load_config(CONFIGS/"official_pipeline.json")
        self.assertTrue(b.get("track.gain_model")["trees"])
