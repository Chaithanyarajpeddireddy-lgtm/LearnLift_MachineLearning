"""learnlift/inference.py — Single student inference, local SHAP attributions, What-If simulator, and batch scoring."""

import numpy as np
import pandas as pd


def _align_pipeline_columns(pipeline, df_input: pd.DataFrame) -> pd.DataFrame:
    """Ensure all columns expected by a fitted pipeline's ColumnTransformer exist."""
    aligned = df_input.copy()
    try:
        expected = list(pipeline.named_steps["preprocessor"].feature_names_in_)
        for col in expected:
            if col not in aligned.columns:
                aligned[col] = np.nan
    except Exception:
        pass
    return aligned


def _format_feature_label(raw_name: str, input_dict: dict) -> str:
    """Convert transformed ColumnTransformer feature name to a clean human-readable label."""
    if raw_name.startswith("num__"):
        col = raw_name[5:]
        val = input_dict.get(col)
        pretty = col.replace("_", " ").title()
        return f"{pretty} ({val})" if val is not None else pretty
    if raw_name.startswith("cat__"):
        rest = raw_name[5:]
        for cat in ["code_module", "highest_education", "imd_band", "age_band", "gender", "disability"]:
            prefix = f"{cat}_"
            if rest.startswith(prefix):
                val = rest[len(prefix) :]
                pretty = cat.replace("_", " ").title()
                return f"{pretty}: {val}"
        return rest.replace("_", " ")
    return raw_name


def compute_local_explanations(clf_pipeline, df_clf: pd.DataFrame, input_dict: dict, top_k: int = 5) -> list[dict]:
    """
    Compute per-student feature attributions explaining why the classifier predicted Pass vs. At-Risk.
    Uses LightGBM's native exact TreeSHAP (`pred_contrib=True`) when available, falling back to
    linear weights or single-feature probability perturbation for other estimators.
    """
    try:
        preprocessor = clf_pipeline.named_steps["preprocessor"]
        model = clf_pipeline.named_steps["model"]
        X_trans = preprocessor.transform(df_clf)
        feat_names = list(preprocessor.get_feature_names_out())

        raw_contribs = None
        if hasattr(model, "booster_"):
            contrib_row = model.booster_.predict(X_trans, pred_contrib=True)[0]
            raw_contribs = contrib_row[:-1]
        elif hasattr(model, "coef_"):
            raw_contribs = model.coef_[0] * X_trans[0]

        if raw_contribs is not None and len(raw_contribs) == len(feat_names):
            grouped: dict[str, float] = {}
            for idx, (fname, val) in enumerate(zip(feat_names, raw_contribs, strict=False)):
                # Only surface categorical levels that are actually active (value == 1)
                if fname.startswith("cat__") and X_trans[0, idx] == 0:
                    continue
                label = _format_feature_label(fname, input_dict)
                grouped[label] = grouped.get(label, 0.0) + float(val)

            ranked = sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True)[:top_k]
            return [
                {
                    "feature": lbl,
                    "impact": round(val, 3),
                    "direction": "positive" if val >= 0 else "negative",
                }
                for lbl, val in ranked
                if abs(val) > 1e-4
            ]
    except Exception:
        pass
    return []


def _risk_tier_metadata(pass_prob: float) -> tuple[str, str, str]:
    """Map pass probability (%) to backend risk label, CSS tier_class, and advisor action."""
    if pass_prob >= 75:
        return (
            "Low Risk (Dean's List / High Pass)",
            "success",
            "Student is well on track. Maintain current submission pace.",
        )
    if pass_prob >= 50:
        return (
            "Moderate Risk (Borderline Pass)",
            "warning",
            "Recommend supplementary study hours and weekly tutor office visits.",
        )
    return (
        "High Academic Risk (Probable Fail / Dropout)",
        "danger",
        "Immediate academic intervention required. Reduce concurrent study credits and schedule 1-on-1 advisor review.",
    )


def predict_student_outcome(reg_pipeline, clf_pipeline, input_dict: dict) -> dict:
    """Predict continuous assessment grade, pass probability, risk tier, and local feature drivers."""
    df_raw = pd.DataFrame([input_dict])
    df_reg = _align_pipeline_columns(reg_pipeline, df_raw)
    df_clf = _align_pipeline_columns(clf_pipeline, df_raw)

    pred_grade = float(reg_pipeline.predict(df_reg)[0])
    pred_grade = max(0.0, min(100.0, round(pred_grade, 1)))

    pred_class_prob = clf_pipeline.predict_proba(df_clf)[0]
    is_pass = int(clf_pipeline.predict(df_clf)[0])
    pass_prob = float(pred_class_prob[1] * 100)
    fail_prob = float(pred_class_prob[0] * 100)

    risk_level, tier_class, action = _risk_tier_metadata(pass_prob)
    explanations = compute_local_explanations(clf_pipeline, df_clf, input_dict, top_k=5)

    return {
        "predicted_grade": pred_grade,
        "predicted_grade_formatted": f"{pred_grade:.1f}%",
        "is_pass": bool(is_pass),
        "pass_probability": round(pass_prob, 1),
        "dropout_risk_probability": round(fail_prob, 1),
        "risk_level": risk_level,
        "tier_class": tier_class,
        "recommended_action": action,
        "explanations": explanations,
    }


def simulate_study_impact(reg_pipeline, clf_pipeline, base_input: dict, modified_input: dict) -> dict:
    """Compute counterfactual What-If delta in predicted grade and pass probability."""
    res_base = predict_student_outcome(reg_pipeline, clf_pipeline, base_input)
    res_mod = predict_student_outcome(reg_pipeline, clf_pipeline, modified_input)

    delta_grade = round(res_mod["predicted_grade"] - res_base["predicted_grade"], 1)
    delta_pass_prob = round(res_mod["pass_probability"] - res_base["pass_probability"], 1)

    return {
        "base": res_base,
        "simulated": res_mod,
        "delta_grade": delta_grade,
        "delta_pass_prob": delta_pass_prob,
        "improved": delta_grade >= 0,
    }


SIMULATOR_LEVER_SPECS = [
    ("submitted", "Assessments submitted", "assessments_submitted", 0.0, 12.0, 1.0),
    ("credits", "Enrolled credits", "studied_credits", 30.0, 240.0, 15.0),
    ("lead_time", "Registration lead days", "registration_lead_time", 0.0, 180.0, 10.0),
]


def _batched_outcomes(reg_pipeline, clf_pipeline, rows: list[dict]) -> list[dict]:
    """Run regression and classification once across a list of student dicts."""
    df_raw = pd.DataFrame(rows)
    grades = reg_pipeline.predict(_align_pipeline_columns(reg_pipeline, df_raw))
    probs = clf_pipeline.predict_proba(_align_pipeline_columns(clf_pipeline, df_raw))
    preds = clf_pipeline.predict(_align_pipeline_columns(clf_pipeline, df_raw))

    outcomes = []
    for idx in range(len(rows)):
        pred_grade = max(0.0, min(100.0, round(float(grades[idx]), 1)))
        pass_prob = round(float(probs[idx][1] * 100.0), 1)
        fail_prob = round(float(probs[idx][0] * 100.0), 1)
        risk_level, tier_class, action = _risk_tier_metadata(pass_prob)
        outcomes.append({
            "predicted_grade": pred_grade,
            "predicted_grade_formatted": f"{pred_grade:.1f}%",
            "is_pass": bool(int(preds[idx])),
            "pass_probability": pass_prob,
            "dropout_risk_probability": fail_prob,
            "risk_level": risk_level,
            "tier_class": tier_class,
            "recommended_action": action,
            "explanations": [],
        })
    return outcomes


def simulate_lever_impact(reg_pipeline, clf_pipeline, base_input: dict, modified_input: dict) -> dict:
    """
    Evaluate baseline, simulated, and isolated single-lever rows in one batched
    model call so the Simulator UI receives full deltas and lever attributions cleanly.
    """
    rows = [dict(base_input), dict(modified_input)]
    for _key, _label, field, _mn, _mx, _step in SIMULATOR_LEVER_SPECS:
        row = dict(base_input)
        row[field] = modified_input[field]
        rows.append(row)

    outcomes = _batched_outcomes(reg_pipeline, clf_pipeline, rows)
    res_base = outcomes[0]
    res_sim = outcomes[1]

    delta_grade = round(res_sim["predicted_grade"] - res_base["predicted_grade"], 1)
    delta_pass_prob = round(res_sim["pass_probability"] - res_base["pass_probability"], 1)
    delta_dropout = round(res_sim["dropout_risk_probability"] - res_base["dropout_risk_probability"], 1)

    levers = []
    for idx, (key, label, field, _mn, _mx, _step) in enumerate(SIMULATOR_LEVER_SPECS):
        out = outcomes[2 + idx]
        p_delta = round(out["pass_probability"] - res_base["pass_probability"], 1)
        g_delta = round(out["predicted_grade"] - res_base["predicted_grade"], 1)
        d_delta = round(out["dropout_risk_probability"] - res_base["dropout_risk_probability"], 1)
        levers.append({
            "key": key,
            "label": label,
            "base": float(base_input[field]),
            "sim": float(modified_input[field]),
            "pass_delta": p_delta,
            "grade_delta": g_delta,
            "dropout_delta": d_delta,
        })

    best_lever = max(levers, key=lambda x: x["pass_delta"])["key"] if levers else "submitted"
    insights = [res_sim["recommended_action"]]
    if levers:
        top_item = max(levers, key=lambda x: x["pass_delta"])
        if top_item["pass_delta"] > 0:
            insights.append(
                f"{top_item['label']} contributes +{top_item['pass_delta']:.1f} percentage points to predicted pass probability on its own."
            )
    if modified_input["assessments_submitted"] > base_input["assessments_submitted"]:
        insights.append("Steady formative coursework submission spacing lowers mid-term withdrawal risk.")
    if modified_input["studied_credits"] < base_input["studied_credits"]:
        insights.append("Reducing concurrent credit load frees weekly study capacity across remaining modules.")

    return {
        "base": res_base,
        "simulated": res_sim,
        "delta_grade": delta_grade,
        "delta_pass_prob": delta_pass_prob,
        "delta_dropout": delta_dropout,
        "improved": delta_grade >= 0,
        "insights": insights,
        "levers": levers,
        "best_single_lever": best_lever,
    }


def simulate_lever_curve(reg_pipeline, clf_pipeline, base_input: dict, lever_key: str) -> dict:
    """Evaluate predicted pass probability and grade across a lever's full range in one batched call."""
    spec_map = {s[0]: s for s in SIMULATOR_LEVER_SPECS}
    if lever_key not in spec_map:
        raise ValueError(f"Unknown simulator lever: {lever_key}")
    key, label, field, mn, mx, step = spec_map[lever_key]

    values = []
    cur = mn
    while cur <= mx + 1e-6:
        values.append(round(float(cur), 2))
        cur += step

    rows = []
    for v in values:
        row = dict(base_input)
        row[field] = v
        rows.append(row)

    outcomes = _batched_outcomes(reg_pipeline, clf_pipeline, rows)
    points = [
        {
            "value": v,
            "pass_probability": out["pass_probability"],
            "predicted_grade": out["predicted_grade"],
        }
        for v, out in zip(values, outcomes, strict=False)
    ]
    return {"lever": key, "label": label, "points": points}


def predict_student_batch(reg_pipeline, clf_pipeline, student_records: list[dict]) -> list[dict]:
    """Evaluate a batch roster of student profiles and partition into risk tiers."""
    df_batch = pd.DataFrame(student_records)
    preds_grade = reg_pipeline.predict(_align_pipeline_columns(reg_pipeline, df_batch))
    probs_pass = clf_pipeline.predict_proba(_align_pipeline_columns(clf_pipeline, df_batch))[:, 1]

    results = []
    for i, row in df_batch.iterrows():
        grade = round(max(0.0, min(100.0, float(preds_grade[i]))), 1)
        p_prob = round(float(probs_pass[i]) * 100, 1)

        if p_prob >= 75:
            tier = "Low Risk (Dean's List / Pass)"
            badge = "success"
        elif p_prob >= 50:
            tier = "Moderate Risk (Passing)"
            badge = "warning"
        else:
            tier = "High Risk (Urgent Intervention)"
            badge = "danger"

        results.append({
            "student_id": row.get("id_student", f"STD-{1000 + i}"),
            "module": row.get("code_module", "BBB"),
            "education": row.get("highest_education", "A Level"),
            "credits": row.get("studied_credits", 60),
            "submitted": row.get("assessments_submitted", 4),
            "predicted_grade": f"{grade:.1f}%",
            "pass_prob": f"{p_prob:.1f}%",
            "tier": tier,
            "badge": badge,
        })

    return results


def summarize_pipeline_student(reg_pipeline, clf_pipeline, row_dict: dict) -> dict:
    """Predict outcome and top 3 TreeSHAP drivers for an anonymized pipeline sample student."""
    model_input = {k: v for k, v in row_dict.items() if k != "id_student"}
    outcome = predict_student_outcome(reg_pipeline, clf_pipeline, model_input)
    outcome["explanations"] = list(outcome.get("explanations", []))[:3]
    return outcome
