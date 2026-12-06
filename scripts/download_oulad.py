"""
Helper script to download and extract the Open University Learning Analytics Dataset (OULAD)
into Datasets/Datasets/ when cloning the repository cleanly without raw CSVs.
"""

import argparse
import io
import os
import urllib.request
import zipfile

OULAD_ZIP_URL = "https://analyse.kmi.open.ac.uk/open-dataset/download"


def download_oulad(target_dir: str = os.path.join("Datasets", "Datasets")) -> None:
    os.makedirs(target_dir, exist_ok=True)
    expected = [
        "assessments.csv",
        "courses.csv",
        "studentAssessment.csv",
        "studentInfo.csv",
        "studentRegistration.csv",
        "studentVle.csv",
        "vle.csv",
    ]
    if all(os.path.exists(os.path.join(target_dir, f)) for f in expected):
        print(f"All OULAD files already present in {target_dir}")
        return

    print(f"Downloading OULAD archive from {OULAD_ZIP_URL} ...")
    req = urllib.request.Request(OULAD_ZIP_URL, headers={"User-Agent": "LearnLift-OULAD-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(target_dir)

    print(f"Extracted OULAD CSV files into {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and extract OULAD dataset")
    parser.add_argument("--target", default=os.path.join("Datasets", "Datasets"))
    args = parser.parse_args()
    download_oulad(args.target)
