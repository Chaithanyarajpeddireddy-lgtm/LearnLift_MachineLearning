"""Synthetic mini-OULAD test fixtures so pytest and CI run without raw 454 MB datasets."""

import os

import pandas as pd
import pytest


@pytest.fixture()
def mini_oulad_dir(tmp_path):
    """Create a synthetic OULAD directory with repeat-student cross-module rows and Day-60 splits."""
    data_dir = tmp_path / "Datasets"
    data_dir.mkdir(parents=True, exist_ok=True)

    results = ["Pass", "Distinction", "Fail", "Withdrawn"]
    rows_info = []

    # 24 students enrolled in AAA/2013J
    for idx in range(24):
        sid = 100 + idx
        rows_info.append({
            "code_module": "AAA",
            "code_presentation": "2013J",
            "id_student": sid,
            "gender": "M" if idx % 2 == 0 else "F",
            "region": "London Region",
            "highest_education": "A Level or Equivalent" if idx % 3 else "HE Qualification",
            "imd_band": "50-60%" if idx % 5 else "?",
            "age_band": "0-35" if idx % 2 else "35-55",
            "num_of_prev_attempts": idx % 3,
            "studied_credits": 60 if idx % 2 else 120,
            "disability": "N",
            "final_result": results[idx % 4],
        })

    # Students 100..105 also enrolled in BBB/2014B (tests composite key & GroupShuffleSplit)
    for idx in range(6):
        sid = 100 + idx
        rows_info.append({
            "code_module": "BBB",
            "code_presentation": "2014B",
            "id_student": sid,
            "gender": "M" if idx % 2 == 0 else "F",
            "region": "London Region",
            "highest_education": "HE Qualification",
            "imd_band": "50-60%",
            "age_band": "35-55",
            "num_of_prev_attempts": 1,
            "studied_credits": 60,
            "disability": "N",
            "final_result": "Pass" if idx % 2 else "Fail",
        })

    pd.DataFrame(rows_info).to_csv(data_dir / "studentInfo.csv", index=False)

    # Assessments: two per module-presentation (one <= Day 60, one > Day 60) with distinct weights
    assess_rows = [
        {"code_module": "AAA", "code_presentation": "2013J", "id_assessment": 1, "assessment_type": "TMA", "date": 30, "weight": 25},
        {"code_module": "AAA", "code_presentation": "2013J", "id_assessment": 2, "assessment_type": "Exam", "date": 150, "weight": 75},
        {"code_module": "BBB", "code_presentation": "2014B", "id_assessment": 3, "assessment_type": "TMA", "date": 40, "weight": 20},
        {"code_module": "BBB", "code_presentation": "2014B", "id_assessment": 4, "assessment_type": "Exam", "date": 160, "weight": 80},
    ]
    pd.DataFrame(assess_rows).to_csv(data_dir / "assessments.csv", index=False)

    # Student assessments: leave sid % 6 == 0 (102, 108, 114, 120) with NO submissions
    sa_rows = []
    for row in rows_info:
        sid = row["id_student"]
        mod = row["code_module"]
        if sid % 6 == 0:
            continue
        is_pass = row["final_result"] in ["Pass", "Distinction"]
        if mod == "AAA":
            sa_rows.append({"id_assessment": 1, "id_student": sid, "date_submitted": 28, "is_banked": 0, "score": 80 if is_pass else 40})
            sa_rows.append({"id_assessment": 2, "id_student": sid, "date_submitted": 145, "is_banked": 0, "score": 60 if is_pass else 20})
        else:
            sa_rows.append({"id_assessment": 3, "id_student": sid, "date_submitted": 35, "is_banked": 0, "score": 90 if is_pass else 50})
            sa_rows.append({"id_assessment": 4, "id_student": sid, "date_submitted": 155, "is_banked": 0, "score": 70 if is_pass else 30})
    pd.DataFrame(sa_rows).to_csv(data_dir / "studentAssessment.csv", index=False)

    reg_rows = [
        {
            "code_module": r["code_module"],
            "code_presentation": r["code_presentation"],
            "id_student": r["id_student"],
            "date_registration": -25 - (idx % 15),
            "date_unregistration": "" if r["final_result"] != "Withdrawn" else 50,
        }
        for idx, r in enumerate(rows_info)
    ]
    pd.DataFrame(reg_rows).to_csv(data_dir / "studentRegistration.csv", index=False)

    vle_rows = [
        {
            "code_module": r["code_module"],
            "code_presentation": r["code_presentation"],
            "id_student": r["id_student"],
            "vle_total_clicks": 500 if r["final_result"] in ["Pass", "Distinction"] else 80,
            "vle_active_days": 30 if r["final_result"] in ["Pass", "Distinction"] else 6,
            "vle_unique_resources": 20 if r["final_result"] in ["Pass", "Distinction"] else 5,
            "vle_clicks_d60": 210 if r["final_result"] in ["Pass", "Distinction"] else 40,
            "vle_active_days_d60": 14 if r["final_result"] in ["Pass", "Distinction"] else 3,
            "vle_resources_d60": 10 if r["final_result"] in ["Pass", "Distinction"] else 2,
        }
        for r in rows_info
    ]
    pd.DataFrame(vle_rows).to_csv(os.path.join(data_dir, "vle_summary.csv.gz"), index=False, compression="gzip")

    return str(data_dir)
