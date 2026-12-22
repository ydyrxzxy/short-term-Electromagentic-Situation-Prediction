"""Create a source distribution using an allowlist. Never include raw data or weights."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import argparse

ROOT = Path(__file__).resolve().parents[1]


def bundle(output, sample=None, metrics=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = ["engine/launch.py", "run_task3.cmd", "requirements.txt",
             "configs/official_pipeline.json", "configs/real_pipeline.json",
             "configs/real_neural.json", "baseline/source4.py",
             "scripts/suizhou_samples.py", "scripts/replay_trials.py",
             "scripts/bundle_task3.py", "scripts/make_synthetic.py",
             "scripts/smoke_pipeline.py", "scripts/rolling_check.py", "scripts/track_replay.py"]
    for folder in ["src/ctp3", "tests"]:
        paths += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob("*.py"))
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name in paths:
            z.write(ROOT/name, name)
        guide = ROOT/"docs/13_task3_verification.md"
        z.write(guide if guide.is_file() else ROOT/"README.md", "README.md")
        if metrics:
            z.write(metrics, "verification/metrics.json")
        if sample:
            for name in ("field.json","track.json","occupancy.json","signals.json"):
                if (sample/name).is_file():
                    z.write(sample/name, "data/demo_input/"+name)
    with ZipFile(output) as z:
        if z.testzip() is not None:
            raise ValueError("corrupt archive")
        print(output, len(z.namelist()), output.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    bundle(args.output, args.sample, args.metrics)
