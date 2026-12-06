"""
learnlift/demo_data.py — Deterministic compact OULAD-schema demo dataset generator.
Ensures Docker containers, cloud demos (HF Spaces / Render), and fresh GitHub clones
run out-of-the-box without downloading the 454 MB raw OULAD archive.
"""

import os

import numpy as np
import pandas as pd


def ensure_demo_dataset(demo_dir: str, n_enrollments: int = 1200, seed: int = 42) -> str:
    """Create a realistic OULAD-compatible demo dataset if not already present."""
    info_path = os.path.join(demo_dir, "studentInfo.csv")
    if os.path.exists(info_path):
        return demo_dir

    os.makedirs(demo_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    modules = [
        ("AAA", "2013J"),
        ("BBB", "2014B"),
        ("CCC", "2014J"),
        ("DDD", "2013J"),
        ("EEE", "2014B"),
        ("FFF", "2014J"),
        ("GGG", "2014B"),
    ]
    educations = [
        "Post Graduate Qualification",
        "HE Qualification",
        "A Level or Equivalent",
        "Lower Than A Level",
        "No Formal quals",
    ]
    edu_probs = [0.03, 0.16, 0.43, 0.35, 0.03]
    imd_bands = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    ages = ["0-35", "35-55", "55<="]
    age_probs = [0.70, 0.28, 0.02]

    info_rows = []
    reg_rows = []
    sa_rows = []
    vle_rows = []
    assess_rows = []

    for m_idx, (mod, pres) in enumerate(modules):
        base_id = (m_idx + 1) * 100
        assess_rows.extend([
            {"code_module": mod, "code_presentation": pres, "id_assessment": base_id + 1, "assessment_type": "TMA", "date": 25, "weight": 20},
            {"code_module": mod, "code_presentation": pres, "id_assessment": base_id + 2, "assessment_type": "TMA", "date": 55, "weight": 30},
            {"code_module": mod, "code_presentation": pres, "id_assessment": base_id + 3, "assessment_type": "Exam", "date": 180, "weight": 50},
        ])

    used_keys = set()
    for i in range(n_enrollments):
        sid = 10000 + (i % 1050)
        mod, pres = modules[i % len(modules)]
        while (mod, pres, sid) in used_keys:
            sid += 1050
        used_keys.add((mod, pres, sid))

        edu = str(rng.choice(educations, p=edu_probs))
        imd = str(rng.choice(imd_bands))
        age = str(rng.choice(ages, p=age_probs))
        gender = "M" if rng.random() < 0.54 else "F"
        disability = "Y" if rng.random() < 0.10 else "N"
        credits = int(rng.choice([30, 60, 90, 120, 150], p=[0.08, 0.58, 0.14, 0.16, 0.04]))
        prev_attempts = int(rng.choice([0, 1, 2], p=[0.84, 0.13, 0.03]))
        lead_time = int(np.clip(rng.normal(55, 35), 2, 220))

        # Latent academic engagement signal
        edu_bonus = {"Post Graduate Qualification": 0.9, "HE Qualification": 0.5, "A Level or Equivalent": 0.2, "Lower Than A Level": -0.4, "No Formal quals": -0.8}[edu]
        latent = rng.normal(0.0, 1.0) + edu_bonus - 0.35 * prev_attempts - (0.3 if credits > 90 else 0.0)
        pass_prob = 1.0 / (1.0 + np.exp(-1.15 * latent))
        passed = rng.random() < pass_prob

        if passed:
            final_result = "Distinction" if latent > 1.35 else "Pass"
        else:
            final_result = "Withdrawn" if rng.random() < 0.58 else "Fail"

        vle_clicks = int(np.clip(rng.normal(1400 if passed else 260, 480), 5, 6500))
        vle_days = int(np.clip(vle_clicks / rng.uniform(14, 26), 1, 140))
        vle_res = int(np.clip(vle_days * rng.uniform(0.5, 1.1), 1, 85))
        d60_ratio = float(rng.uniform(0.28, 0.52))
        vle_clicks_d60 = int(max(1, vle_clicks * d60_ratio))
        vle_days_d60 = int(max(1, min(60, vle_days * d60_ratio)))
        vle_res_d60 = int(max(1, vle_res * rng.uniform(0.35, 0.65)))

        info_rows.append({
            "code_module": mod,
            "code_presentation": pres,
            "id_student": sid,
            "gender": gender,
            "region": "South East Region",
            "highest_education": edu,
            "imd_band": imd,
            "age_band": age,
            "num_of_prev_attempts": prev_attempts,
            "studied_credits": credits,
            "disability": disability,
            "final_result": final_result,
        })
        reg_rows.append({
            "code_module": mod,
            "code_presentation": pres,
            "id_student": sid,
            "date_registration": -lead_time,
            "date_unregistration": "" if final_result != "Withdrawn" else int(rng.integers(15, 140)),
        })
        vle_rows.append({
            "code_module": mod,
            "code_presentation": pres,
            "id_student": sid,
            "vle_total_clicks": vle_clicks,
            "vle_active_days": vle_days,
            "vle_unique_resources": vle_res,
            "vle_clicks_d60": vle_clicks_d60,
            "vle_active_days_d60": vle_days_d60,
            "vle_resources_d60": vle_res_d60,
        })

        m_idx = modules.index((mod, pres))
        base_aid = (m_idx + 1) * 100
        if final_result != "Withdrawn" or rng.random() < 0.35:
            base_score = 78.0 + 7.5 * latent if passed else 52.0 + 6.5 * latent
            sa_rows.append({"id_assessment": base_aid + 1, "id_student": sid, "date_submitted": int(rng.integers(15, 32)), "is_banked": 0, "score": round(float(np.clip(base_score + rng.normal(0, 6), 5, 100)), 1)})
            if passed or rng.random() < 0.55:
                sa_rows.append({"id_assessment": base_aid + 2, "id_student": sid, "date_submitted": int(rng.integers(45, 60)), "is_banked": 0, "score": round(float(np.clip(base_score + rng.normal(0, 7), 5, 100)), 1)})
            if final_result in ("Pass", "Distinction") or rng.random() < 0.45:
                sa_rows.append({"id_assessment": base_aid + 3, "id_student": sid, "date_submitted": int(rng.integers(165, 190)), "is_banked": 0, "score": round(float(np.clip(base_score + rng.normal(0, 8), 5, 100)), 1)})

    pd.DataFrame(info_rows).to_csv(info_path, index=False)
    pd.DataFrame(assess_rows).to_csv(os.path.join(demo_dir, "assessments.csv"), index=False)
    pd.DataFrame(sa_rows).to_csv(os.path.join(demo_dir, "studentAssessment.csv"), index=False)
    pd.DataFrame(reg_rows).to_csv(os.path.join(demo_dir, "studentRegistration.csv"), index=False)
    pd.DataFrame(vle_rows).to_csv(os.path.join(demo_dir, "vle_summary.csv.gz"), index=False, compression="gzip")

    return demo_dir
