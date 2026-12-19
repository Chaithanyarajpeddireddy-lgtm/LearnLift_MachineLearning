"""
learnlift/models.py — Supervised Classification (12), Regression (12),
GroupShuffleSplit / GroupKFold validation, and Hyperparameter Tuning Playground.
"""

import time
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

warnings.filterwarnings("ignore")

BASE_NUM_FEATURES = ["studied_credits", "num_of_prev_attempts", "assessments_submitted", "registration_lead_time"]
VLE_FULL_FEATURES = ["vle_total_clicks", "vle_active_days", "vle_unique_resources"]
EARLY_NUM_FEATURES = ["studied_credits", "num_of_prev_attempts", "registration_lead_time", "assessments_submitted_d60", "avg_score_d60"]
VLE_D60_FEATURES = ["vle_clicks_d60", "vle_active_days_d60", "vle_resources_d60"]
CAT_FEATURES = ["code_module", "gender", "highest_education", "imd_band", "age_band", "disability"]

MODEL_CACHE = {}

MODEL_KEY_ALIASES = {
    "id3": "entropy_full",
    "c45": "entropy_d10",
}


def prepare_features(df, task: str = "classification", early_warning: bool = False, include_vle: bool = True):
    """
    Extract leak-free feature matrix X, target y, and student groups for GroupShuffleSplit.
    - For classification: keeps all rows with valid target_pass.
    - For regression: drops rows missing avg_assessment_score (no leaked target imputation).
    """
    if early_warning:
        cand_num = list(EARLY_NUM_FEATURES)
        if include_vle:
            cand_num += VLE_D60_FEATURES
    else:
        cand_num = list(BASE_NUM_FEATURES)
        if include_vle:
            cand_num += VLE_FULL_FEATURES

    num_features = [c for c in cand_num if c in df.columns]
    cat_features = [c for c in CAT_FEATURES if c in df.columns]
    all_features = num_features + cat_features

    target_col = "target_pass" if task == "classification" else "avg_assessment_score"
    clean_df = df.dropna(subset=[target_col]).copy()

    X = clean_df[all_features]
    if task == "classification":
        y = clean_df["target_pass"].values.astype(int)
    else:
        y = clean_df["avg_assessment_score"].values.astype(float)

    if "id_student" in clean_df.columns:
        groups = clean_df["id_student"].values
    else:
        groups = np.arange(len(clean_df))

    return X, y, groups, num_features, cat_features


def build_pipeline(num_features, cat_features, estimator):
    """Construct leak-free pipeline with median/mode imputation, scaling, and one-hot encoding."""
    transformers = []
    if num_features:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipe, num_features))

    if cat_features:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def group_train_test_split(X, y, groups, test_size: float = 0.2, random_state: int = 42):
    """Split dataset using GroupShuffleSplit so no student ID spans train and test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx], groups[train_idx], groups[test_idx]


CLASSIFICATION_REGISTRY = {
    "lr": {
        "name": "Logistic Regression",
        "desc": "Linear classification model optimizing log-loss with L2 regularization.",
        "type": "Linear Classifier",
        "constructor": lambda: LogisticRegression(max_iter=1000, random_state=42),
    },
    "entropy_full": {
        "name": "Entropy Decision Tree (Full Depth)",
        "desc": "Binary CART Decision Tree utilizing Shannon Entropy (Information Gain) without depth limits.",
        "type": "Tree-based",
        "constructor": lambda: DecisionTreeClassifier(criterion="entropy", random_state=42),
    },
    "entropy_d10": {
        "name": "Entropy Decision Tree (Max Depth=10)",
        "desc": "Binary CART Decision Tree using Shannon Entropy with depth pruning (max_depth=10).",
        "type": "Tree-based",
        "constructor": lambda: DecisionTreeClassifier(criterion="entropy", max_depth=10, random_state=42),
    },
    "cart": {
        "name": "CART Decision Tree (Gini Impurity, Depth=10)",
        "desc": "Classification and Regression Trees algorithm using Gini Impurity split metric.",
        "type": "Tree-based",
        "constructor": lambda: DecisionTreeClassifier(criterion="gini", max_depth=10, random_state=42),
    },
    "rf": {
        "name": "Random Forest Classifier (Bagging)",
        "desc": "Ensemble of 100 decorrelated decision trees built on bootstrap samples to reduce variance.",
        "type": "Ensemble (Bagging)",
        "constructor": lambda: RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=1),
    },
    "extra_trees": {
        "name": "Extra Trees Classifier (Extremely Randomized)",
        "desc": "Randomized decision trees testing random thresholds for faster training and smoother boundaries.",
        "type": "Ensemble (Bagging)",
        "constructor": lambda: ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=1),
    },
    "adaboost": {
        "name": "AdaBoost Classifier (50 Stumps)",
        "desc": "Adaptive Boosting sequentially focusing on hard-to-classify students using decision stumps.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: AdaBoostClassifier(n_estimators=50, random_state=42),
    },
    "gradboost": {
        "name": "Gradient Boosting Classifier (100 Trees)",
        "desc": "Gradient-boosted decision trees minimizing deviance loss with learning_rate=0.1.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    },
    "xgboost": {
        "name": "XGBoost Classifier",
        "desc": "Extreme Gradient Boosting with histogram binning and second-order loss optimization.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: (
            XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, eval_metric="logloss", n_jobs=1)
            if HAS_XGB else HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=42)
        ),
    },
    "lightgbm": {
        "name": "LightGBM Classifier",
        "desc": "Light Gradient Boosting Machine utilizing Gradient-based One-Side Sampling (GOSS).",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: (
            LGBMClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, verbose=-1, n_jobs=1)
            if HAS_LGBM else HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=42)
        ),
    },
    "knn": {
        "name": "K-Nearest Neighbors (KNN, k=7)",
        "desc": "Instance-based non-parametric classifier predicting outcome from 7 closest student profiles.",
        "type": "Instance-Based",
        "constructor": lambda: KNeighborsClassifier(n_neighbors=7),
    },
    "mlp": {
        "name": "Multi-Layer Perceptron (MLP Neural Network)",
        "desc": "Feed-forward artificial neural network with hidden layers (64, 32) and ReLU activations.",
        "type": "Neural Network",
        "constructor": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
    },
}

REGRESSION_REGISTRY = {
    "slr": {
        "name": "Simple Linear Regression",
        "desc": "Univariate regression mapping the primary engagement feature directly to assessment grade.",
        "type": "Linear Model",
        "constructor": lambda: LinearRegression(),
    },
    "mlr": {
        "name": "Multiple Linear Regression",
        "desc": "Multivariate Ordinary Least Squares (OLS) regression utilizing all student demographic & study features.",
        "type": "Linear Model",
        "constructor": lambda: LinearRegression(),
    },
    "ridge": {
        "name": "Ridge Regression (L2 Regularization)",
        "desc": "Tikhonov L2 penalty regression (alpha=1.0) preventing feature coefficient inflation.",
        "type": "Regularized Linear",
        "constructor": lambda: Ridge(alpha=1.0, random_state=42),
    },
    "lasso": {
        "name": "Lasso Regression (L1 Regularization)",
        "desc": "Least Absolute Shrinkage Operator with L1 penalty (alpha=0.01) encouraging sparse weights.",
        "type": "Regularized Linear",
        "constructor": lambda: Lasso(alpha=0.01, random_state=42, max_iter=2000),
    },
    "elasticnet": {
        "name": "ElasticNet Regression (L1 + L2)",
        "desc": "Hybrid regularization combining L1 sparsity with L2 coefficient shrinkage (l1_ratio=0.5).",
        "type": "Regularized Linear",
        "constructor": lambda: ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=42),
    },
    "dtr": {
        "name": "Decision Tree Regressor (Depth=6)",
        "desc": "Non-linear tree regression segmenting student feature space via squared error reduction.",
        "type": "Tree-based",
        "constructor": lambda: DecisionTreeRegressor(criterion="squared_error", max_depth=6, random_state=42),
    },
    "rf_reg": {
        "name": "Random Forest Regressor (Bagging)",
        "desc": "Ensemble of 100 regression trees voting on continuous student assessment grades.",
        "type": "Ensemble (Bagging)",
        "constructor": lambda: RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=1),
    },
    "extra_trees_reg": {
        "name": "Extra Trees Regressor",
        "desc": "Extremely randomized regression ensemble with high variance reduction.",
        "type": "Ensemble (Bagging)",
        "constructor": lambda: ExtraTreesRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=1),
    },
    "ada_reg": {
        "name": "AdaBoost Regressor (50 Estimators)",
        "desc": "Sequential adaptive boosting for continuous assessment score estimation.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: AdaBoostRegressor(n_estimators=50, random_state=42),
    },
    "gb_reg": {
        "name": "Gradient Boosting Regressor (100 Trees)",
        "desc": "Additive forward stage-wise gradient boosting minimizing mean squared error loss.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    },
    "xgb_reg": {
        "name": "XGBoost Regressor",
        "desc": "High-performance gradient boosted decision trees for continuous grade regression.",
        "type": "Ensemble (Boosting)",
        "constructor": lambda: (
            XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42, n_jobs=1)
            if HAS_XGB else HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=42)
        ),
    },
    "knn_reg": {
        "name": "K-Nearest Neighbors Regressor (k=7)",
        "desc": "Non-parametric regression averaging grades of 7 most similar historical students.",
        "type": "Instance-Based",
        "constructor": lambda: KNeighborsRegressor(n_neighbors=7),
    },
}


def resolve_classification_key(model_key: str) -> str:
    key = MODEL_KEY_ALIASES.get(model_key, model_key)
    return key if key in CLASSIFICATION_REGISTRY else "lr"


def run_single_classification_model(
    df,
    model_key: str = "lr",
    test_size: float = 0.2,
    force_retrain: bool = False,
    early_warning: bool = False,
    include_vle: bool = True,
):
    """Train and evaluate a single classification model using student-grouped splitting."""
    model_key = resolve_classification_key(model_key)
    cache_key = ("cls", len(df), model_key, round(float(test_size), 2), bool(early_warning), bool(include_vle))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    info = CLASSIFICATION_REGISTRY[model_key]
    X, y_cls, groups, num_feats, cat_feats = prepare_features(
        df, task="classification", early_warning=early_warning, include_vle=include_vle
    )
    Xc_tr, Xc_te, yc_tr, yc_te, _, _ = group_train_test_split(X, y_cls, groups, test_size=test_size, random_state=42)

    estimator = info["constructor"]()
    pipeline = build_pipeline(num_feats, cat_feats, estimator)

    t0 = time.time()
    pipeline.fit(Xc_tr, yc_tr)
    fit_time = round((time.time() - t0) * 1000, 2)

    y_pred = pipeline.predict(Xc_te)
    try:
        y_prob = pipeline.predict_proba(Xc_te)[:, 1]
    except Exception:
        y_prob = None

    acc = accuracy_score(yc_te, y_pred) * 100
    prec = precision_score(yc_te, y_pred, zero_division=0) * 100
    rec = recall_score(yc_te, y_pred, zero_division=0) * 100
    f1 = f1_score(yc_te, y_pred, zero_division=0) * 100
    try:
        auc = roc_auc_score(yc_te, y_prob) * 100 if y_prob is not None else float("nan")
    except Exception:
        auc = float("nan")

    cm = confusion_matrix(yc_te, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    spec = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0.0

    tree_rules = None
    if model_key in ["entropy_full", "entropy_d10", "cart"]:
        try:
            preprocessor = pipeline.named_steps["preprocessor"]
            model_step = pipeline.named_steps["model"]
            feature_names = list(num_feats)
            if cat_feats:
                cat_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_feats)
                feature_names.extend(list(cat_names))
            tree_rules = export_text(model_step, feature_names=feature_names, max_depth=3)
        except Exception:
            tree_rules = None

    res = {
        "key": model_key,
        "name": info["name"],
        "desc": info["desc"],
        "type": info["type"],
        "early_warning": bool(early_warning),
        "features_count": len(num_feats) + len(cat_feats),
        "fit_time_ms": fit_time,
        "train_samples": len(Xc_tr),
        "test_samples": len(Xc_te),
        "acc": round(acc, 2),
        "prec": round(prec, 2),
        "rec": round(rec, 2),
        "f1": round(f1, 2),
        "spec": round(spec, 2),
        "auc": round(auc, 2) if not np.isnan(auc) else "--",
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "tree_rules": tree_rules,
        "pipeline": pipeline,
    }
    MODEL_CACHE[cache_key] = res
    return res


def run_single_regression_model(
    df,
    model_key: str = "mlr",
    test_size: float = 0.2,
    force_retrain: bool = False,
    early_warning: bool = False,
    include_vle: bool = True,
):
    """Train and evaluate a single regression model using student-grouped splitting."""
    if model_key not in REGRESSION_REGISTRY:
        model_key = "mlr"

    cache_key = ("reg", len(df), model_key, round(float(test_size), 2), bool(early_warning), bool(include_vle))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    info = REGRESSION_REGISTRY[model_key]
    X, y_reg, groups, num_feats, cat_feats = prepare_features(
        df, task="regression", early_warning=early_warning, include_vle=include_vle
    )
    Xr_tr, Xr_te, yr_tr, yr_te, _, _ = group_train_test_split(X, y_reg, groups, test_size=test_size, random_state=42)

    estimator = info["constructor"]()
    if model_key == "slr":
        primary_col = "assessments_submitted_d60" if early_warning and "assessments_submitted_d60" in num_feats else (
            "assessments_submitted" if "assessments_submitted" in num_feats else num_feats[0]
        )
        top_f = [primary_col]
        pipeline = build_pipeline(top_f, [], estimator)
        t0 = time.time()
        pipeline.fit(Xr_tr[top_f], yr_tr)
        fit_time = round((time.time() - t0) * 1000, 2)
        y_pred = pipeline.predict(Xr_te[top_f])
    else:
        pipeline = build_pipeline(num_feats, cat_feats, estimator)
        t0 = time.time()
        pipeline.fit(Xr_tr, yr_tr)
        fit_time = round((time.time() - t0) * 1000, 2)
        y_pred = pipeline.predict(Xr_te)

    r2 = r2_score(yr_te, y_pred)
    mse = mean_squared_error(yr_te, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(yr_te, y_pred)

    top_coefficients = []
    if model_key in ["mlr", "ridge", "lasso", "elasticnet"]:
        try:
            preprocessor = pipeline.named_steps["preprocessor"]
            model_step = pipeline.named_steps["model"]
            feature_names = list(num_feats)
            if cat_feats:
                cat_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_feats)
                feature_names.extend(list(cat_names))

            for fn, coef in zip(feature_names, model_step.coef_, strict=False):
                clean_name = (
                    fn.replace("highest_education_", "Edu: ")
                    .replace("imd_band_", "IMD: ")
                    .replace("code_module_", "Module: ")
                    .replace("age_band_", "Age: ")
                )
                top_coefficients.append({"feature": clean_name, "impact": float(coef)})
            top_coefficients = sorted(top_coefficients, key=lambda x: abs(x["impact"]), reverse=True)[:8]
        except Exception:
            top_coefficients = []

    res = {
        "key": model_key,
        "name": info["name"],
        "desc": info["desc"],
        "type": info["type"],
        "early_warning": bool(early_warning),
        "features_count": len(num_feats) + len(cat_feats),
        "fit_time_ms": fit_time,
        "train_samples": len(Xr_tr),
        "test_samples": len(Xr_te),
        "r2": round(float(r2), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(rmse), 2),
        "mae": round(float(mae), 2),
        "top_coefficients": top_coefficients,
        "pipeline": pipeline,
    }
    MODEL_CACHE[cache_key] = res
    return res


def evaluate_group_cv(
    df,
    task: str = "classification",
    model_key: str = "lightgbm",
    n_splits: int = 5,
    early_warning: bool = False,
    include_vle: bool = True,
) -> dict:
    """Run GroupKFold cross-validation partitioned strictly by id_student."""
    X, y, groups, num_feats, cat_feats = prepare_features(
        df, task=task, early_warning=early_warning, include_vle=include_vle
    )
    gkf = GroupKFold(n_splits=n_splits)

    if task == "classification":
        mkey = resolve_classification_key(model_key)
        ctor = CLASSIFICATION_REGISTRY[mkey]["constructor"]
        accs, f1s, aucs = [], [], []
        for tr_idx, te_idx in gkf.split(X, y, groups):
            pipe = build_pipeline(num_feats, cat_feats, ctor())
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            pred = pipe.predict(X.iloc[te_idx])
            accs.append(accuracy_score(y[te_idx], pred) * 100)
            f1s.append(f1_score(y[te_idx], pred, zero_division=0) * 100)
            try:
                prob = pipe.predict_proba(X.iloc[te_idx])[:, 1]
                aucs.append(roc_auc_score(y[te_idx], prob) * 100)
            except Exception:
                pass
        return {
            "task": "classification",
            "model_key": mkey,
            "n_splits": n_splits,
            "cv_acc_mean": round(float(np.mean(accs)), 2),
            "cv_acc_std": round(float(np.std(accs)), 2),
            "cv_f1_mean": round(float(np.mean(f1s)), 2),
            "cv_auc_mean": round(float(np.mean(aucs)), 2) if aucs else None,
        }

    if model_key not in REGRESSION_REGISTRY:
        model_key = "gb_reg"
    ctor = REGRESSION_REGISTRY[model_key]["constructor"]
    r2s, rmses, maes = [], [], []
    for tr_idx, te_idx in gkf.split(X, y, groups):
        pipe = build_pipeline(num_feats, cat_feats, ctor())
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        pred = pipe.predict(X.iloc[te_idx])
        r2s.append(r2_score(y[te_idx], pred))
        rmses.append(float(np.sqrt(mean_squared_error(y[te_idx], pred))))
        maes.append(mean_absolute_error(y[te_idx], pred))
    return {
        "task": "regression",
        "model_key": model_key,
        "n_splits": n_splits,
        "cv_r2_mean": round(float(np.mean(r2s)), 4),
        "cv_r2_std": round(float(np.std(r2s)), 4),
        "cv_rmse_mean": round(float(np.mean(rmses)), 2),
        "cv_mae_mean": round(float(np.mean(maes)), 2),
    }


def run_all_models_summary(df, early_warning: bool = False, include_vle: bool = True, force_retrain: bool = False):
    """Run evaluation across all 12 classification and 12 regression models."""
    cache_key = ("all_models_summary", len(df), bool(early_warning), bool(include_vle))
    if not force_retrain and cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]

    cls_summary = [
        run_single_classification_model(df, k, force_retrain=force_retrain, early_warning=early_warning, include_vle=include_vle)
        for k in CLASSIFICATION_REGISTRY
    ]
    reg_summary = [
        run_single_regression_model(df, k, force_retrain=force_retrain, early_warning=early_warning, include_vle=include_vle)
        for k in REGRESSION_REGISTRY
    ]

    result = (cls_summary, reg_summary)
    MODEL_CACHE[cache_key] = result
    return result


def train_custom_model(df, model_family: str, params: dict, early_warning: bool = False, include_vle: bool = True):
    """Train custom model in Playground using student-grouped splitting and diagnose overfitting."""
    X, y_cls, groups, num_feats, cat_feats = prepare_features(
        df, task="classification", early_warning=early_warning, include_vle=include_vle
    )
    Xc_tr, Xc_te, yc_tr, yc_te, _, _ = group_train_test_split(X, y_cls, groups, test_size=0.2, random_state=42)

    if model_family == "dt":
        max_depth = int(params.get("max_depth", 5))
        criterion = str(params.get("criterion", "gini"))
        estimator = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
    elif model_family == "rf":
        n_est = int(params.get("n_estimators", 50))
        max_depth = int(params.get("max_depth", 8))
        estimator = RandomForestClassifier(n_estimators=n_est, max_depth=max_depth, random_state=42, n_jobs=1)
    elif model_family == "knn":
        n_neighbors = int(params.get("n_neighbors", 5))
        estimator = KNeighborsClassifier(n_neighbors=n_neighbors)
    elif model_family == "gb":
        n_est = int(params.get("n_estimators", 50))
        lr = float(params.get("learning_rate", 0.1))
        estimator = GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr, random_state=42)
    else:
        c_val = float(params.get("c_val", 1.0))
        estimator = LogisticRegression(C=c_val, max_iter=1000, random_state=42)

    pipeline = build_pipeline(num_feats, cat_feats, estimator)
    t0 = time.time()
    pipeline.fit(Xc_tr, yc_tr)
    fit_time = round((time.time() - t0) * 1000, 2)

    train_acc = accuracy_score(yc_tr, pipeline.predict(Xc_tr)) * 100
    test_acc = accuracy_score(yc_te, pipeline.predict(Xc_te)) * 100
    test_f1 = f1_score(yc_te, pipeline.predict(Xc_te), zero_division=0) * 100

    gap = train_acc - test_acc
    if gap > 12:
        diagnosis = "Overfitting Alert: Model memorizing training data. Increase regularization or reduce tree depth."
        diag_class = "danger"
    elif train_acc < 60:
        diagnosis = "Underfitting Alert: Model too simple to capture patterns. Increase estimators or tree depth."
        diag_class = "warning"
    else:
        diagnosis = "Optimal Generalization: Healthy balance between training and test performance."
        diag_class = "success"

    cm = confusion_matrix(yc_te, pipeline.predict(Xc_te), labels=[0, 1])

    return {
        "train_acc": round(train_acc, 2),
        "test_acc": round(test_acc, 2),
        "test_f1": round(test_f1, 2),
        "gap": round(gap, 2),
        "fit_time_ms": fit_time,
        "diagnosis": diagnosis,
        "diag_class": diag_class,
        "confusion_matrix": {
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1]),
        },
        "train_samples": len(Xc_tr),
        "test_samples": len(Xc_te),
    }


def evaluate_param_sweep(df, model_family: str, params: dict | None = None, early_warning: bool = False, include_vle: bool = True) -> dict:
    """Compute a compact validation curve (train vs. test accuracy) across one key hyperparameter."""
    params = params or {}
    X, y_cls, groups, num_feats, cat_feats = prepare_features(
        df, task="classification", early_warning=early_warning, include_vle=include_vle
    )
    Xc_tr, Xc_te, yc_tr, yc_te, _, _ = group_train_test_split(X, y_cls, groups, test_size=0.2, random_state=42)

    if model_family == "dt":
        param_name = "max_depth"
        values = [1, 2, 4, 6, 8, 12, 16, 20]
        criterion = str(params.get("criterion", "gini"))
        ctors = [DecisionTreeClassifier(max_depth=v, criterion=criterion, random_state=42) for v in values]
    elif model_family == "rf":
        param_name = "max_depth"
        values = [2, 4, 6, 8, 12, 16, 20]
        n_est = int(params.get("n_estimators", 50))
        ctors = [RandomForestClassifier(n_estimators=n_est, max_depth=v, random_state=42, n_jobs=1) for v in values]
    elif model_family == "gb":
        param_name = "n_estimators"
        values = [10, 25, 50, 75, 100, 125, 150]
        lr = float(params.get("learning_rate", 0.1))
        ctors = [GradientBoostingClassifier(n_estimators=v, learning_rate=lr, random_state=42) for v in values]
    elif model_family == "knn":
        param_name = "n_neighbors"
        values = [1, 3, 5, 7, 11, 15, 21, 25]
        ctors = [KNeighborsClassifier(n_neighbors=v) for v in values]
    else:
        param_name = "C"
        values = [0.02, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
        ctors = [LogisticRegression(C=v, max_iter=1000, random_state=42) for v in values]

    points = []
    for val, est in zip(values, ctors, strict=False):
        pipe = build_pipeline(num_feats, cat_feats, est)
        pipe.fit(Xc_tr, yc_tr)
        tr_acc = round(float(accuracy_score(yc_tr, pipe.predict(Xc_tr)) * 100), 2)
        te_acc = round(float(accuracy_score(yc_te, pipe.predict(Xc_te)) * 100), 2)
        points.append({"param": val, "train_acc": tr_acc, "test_acc": te_acc})

    return {
        "param_name": param_name,
        "points": points,
        "train_samples": len(Xc_tr),
        "test_samples": len(Xc_te),
    }


def inspect_row_split_role(df, row_pos: int, test_size: float = 0.2, random_state: int = 42) -> dict:
    """
    Read-only lookup determining which side of the default student-grouped
    GroupShuffleSplit a dataset row lands on, without altering split logic.
    """
    X, y_cls, groups, _num_feats, _cat_feats = prepare_features(
        df, task="classification", early_warning=False, include_vle=True
    )
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y_cls, groups=groups))
    pos = max(0, min(len(X) - 1, int(row_pos)))
    in_test = bool(pos in set(test_idx.tolist()))
    return {
        "split_role": "Held-out test fold (20%)" if in_test else "Training fold (80%)",
        "in_test_fold": in_test,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "test_size": test_size,
        "random_state": random_state,
    }
