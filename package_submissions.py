"""Package ready-to-submit Persevere LMS zip archives (Team6_M1.zip, Team6_M2.zip, Team6_DemoDay.zip).

Excludes datasets (data/), model weights (*.pt), .venv/, and __pycache__/ per course rules.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUB_DIR = ROOT / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def make_zip(zip_name: str, files: list[str]):
    out = SUB_DIR / zip_name
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, arcname=rel)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and "__pycache__" not in child.parts:
                        zf.write(child, arcname=str(child.relative_to(ROOT)))
    print(f"Created {out.name} ({out.stat().st_size / 1024:.1f} KB)")


def main():
    make_zip("Team6_M1.zip", [
        "make_gt.py",
        "gt_tuning.csv",
        "gt_test.csv",
        "hard_list.txt",
        "gt_hard.csv",
        "analyze_failures.py",
        "docs/M1_Summary.md",
        "docs/figures/cameras_picture.jpg",
        "docs/figures/failure_gallery",
    ])

    make_zip("Team6_M2.zip", [
        "make_gt.py",
        "run_system.py",
        "train_classical.py",
        "src/parking_system.py",
        "models/classical_slot_clf.joblib",
        "experiment_log.csv",
        "hard_list.txt",
        "requirements.txt",
        "README.md",
        "tests/test_occupancy.py",
    ])

    make_zip("Team6_DemoDay.zip", [
        "README.md",
        "requirements.txt",
        "make_gt.py",
        "run_baseline.py",
        "score.py",
        "run_system.py",
        "train_classical.py",
        "analyze_failures.py",
        "app.py",
        "src/parking_system.py",
        "src/app.py",
        "models/classical_slot_clf.joblib",
        "experiment_log.csv",
        "tuning_list.txt",
        "test_list.txt",
        "hard_list.txt",
        "gt_tuning.csv",
        "gt_test.csv",
        "gt_hard.csv",
        "tests/test_occupancy.py",
        "docs/Final_Report_Team6.md",
        "docs/Final_Report_Team6.pdf",
        "docs/M1_Summary.md",
        "docs/Oral_Defense_Guide.md",
        "docs/figures",
    ])


if __name__ == "__main__":
    main()
