"""Bundle the competition runner, published selectors and optional format sample."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import argparse

ROOT = Path(__file__).resolve().parents[1]


def bundle(output, sample=None, metrics=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = ["engine/launch.py", "run_task3.cmd", "requirements.txt",
             "configs/official_pipeline.json", "configs/real_pipeline.json",
             "configs/robust_v1.json", "configs/performance_v1.json",
             "configs/baseline_081.json", "configs/v1_selectors.json",
             "configs/challenger_v11.json", "configs/v11_motion.json",
             "configs/challenger_rc2.json", "configs/rc2_near.json",
             "configs/challenger_rc3.json", "configs/rc3_recovery.json",
             "configs/challenger_rc31.json", "configs/rc31_models.json",
             "configs/challenger_rc32.json", "configs/rc32_models.json",
             "configs/challenger_rc33.json", "configs/rc33_models.json",
             "configs/challenger_rc34.json", "configs/rc34_models.json",
             "configs/competition_v101.json", "engine/matchday.py",
             "scripts/windows_match.py", "scripts/measure_match.py", "scripts/verify_match_rounds.py",
             "scripts/check_match_archive.py",
             "scripts/report_match.py", "docs/windows_match.txt", "docs/25_match.md", "docs/v101_metrics.json",
             "scripts/iq_fluctuations.py", "scripts/sweep_fluctuations.py",
             "scripts/ablate_utility.py",
             "scripts/train_periodic.py", "scripts/train_utility.py", "scripts/assemble_rc34.py",
             "scripts/verify_periodic.py", "scripts/verify_utility.py", "scripts/report_rc34.py",
             "docs/24_rc34.md", "docs/rc34_metrics.json",
             "scripts/prepare_ambiguity.py", "scripts/train_ambiguity.py",
             "scripts/train_resolution.py", "scripts/assemble_rc33.py",
             "scripts/verify_resolution.py", "scripts/stress_resolution.py", "scripts/report_rc33.py",
             "docs/23_rc33.md", "docs/rc33_metrics.json",
             "scripts/receiver_windows.py", "scripts/prepare_receiver.py",
             "scripts/train_receiver.py", "scripts/verify_receiver.py",
             "scripts/check_receiver_replay.py", "scripts/train_departure.py",
             "scripts/assemble_rc32.py", "docs/22_rc32.md", "docs/rc32_metrics.json",
             "scripts/prepare_rc31.py", "scripts/train_rc31.py",
             "scripts/fit_levels.py", "scripts/train_calibration.py",
             "docs/21_rc31.md", "docs/rc31_metrics.json",
             "scripts/prepare_rc3.py", "scripts/train_rc3.py", "scripts/band_windows.py",
             "scripts/fit_snapshot.py", "docs/20_rc3.md", "docs/rc3_metrics.json",
             "scripts/train_rc2.py", "scripts/fit_robust_summary.py", "scripts/stress_rc2.py",
             "docs/19_rc2.md", "docs/rc2_metrics.json",
             "docs/18_v11_candidate.md", "docs/v11_metrics.json",
             "scripts/train_v11.py", "scripts/verify_v11.py",
             "docs/13_task3_verification.md", "docs/16_selector_training.md",
             "docs/17_v1_release.md", "docs/v1_metrics.json", "docs/v1_integration_metrics.json",
             "requirements-training.txt",
             "scripts/train_selectors.py", "scripts/validate_selectors.py",
             "scripts/train_motion.py", "scripts/check_motion_guard.py",
             "scripts/train_v1.py", "scripts/train_radio.py", "scripts/radio_windows.py",
             "scripts/assemble_v1.py", "scripts/verify_v1.py", "scripts/measure_release.py",
             "scripts/rehearse_v1.py", "scripts/stress_v1.py", "scripts/fit_summary.py",
             "configs/real_neural.json", "baseline/source4.py",
             "scripts/suizhou_samples.py", "scripts/replay_trials.py",
             "scripts/bundle_task3.py", "scripts/make_synthetic.py",
             "scripts/smoke_pipeline.py", "scripts/rolling_check.py", "scripts/track_replay.py"]
    for folder in ["src/ctp3", "tests"]:
        paths += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob("*.py"))
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name in paths:
            z.write(ROOT/name, name)
        guide = ROOT/"docs/17_v1_release.md"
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
