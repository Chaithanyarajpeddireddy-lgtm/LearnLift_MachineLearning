"""LearnLift OULAD Analytics & Predictive ML Package."""

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

from learnlift.data import (
    get_available_modules,
    get_dataset_info,
    get_eda_info,
    get_preprocessed_dataframe,
    get_preprocessing_info,
    is_demo_mode,
    load_and_merge_oulad,
)
from learnlift.inference import (
    predict_student_batch,
    predict_student_outcome,
    simulate_study_impact,
)
from learnlift.models import (
    CLASSIFICATION_REGISTRY,
    MODEL_CACHE,
    REGRESSION_REGISTRY,
    build_pipeline,
    evaluate_group_cv,
    evaluate_param_sweep,
    group_train_test_split,
    prepare_features,
    run_all_models_summary,
    run_single_classification_model,
    run_single_regression_model,
    train_custom_model,
)
from learnlift.plots import generate_all_plots, generate_chart_data, plot_to_base64
from learnlift.unsupervised import (
    run_unsupervised_dbscan,
    run_unsupervised_hierarchical,
    run_unsupervised_kmeans,
    run_unsupervised_pca,
    run_unsupervised_tsne,
    run_unsupervised_umap,
)

__all__ = [
    "CLASSIFICATION_REGISTRY",
    "MODEL_CACHE",
    "REGRESSION_REGISTRY",
    "build_pipeline",
    "evaluate_group_cv",
    "evaluate_param_sweep",
    "generate_all_plots",
    "generate_chart_data",
    "get_available_modules",
    "get_dataset_info",
    "get_eda_info",
    "get_preprocessed_dataframe",
    "get_preprocessing_info",
    "group_train_test_split",
    "is_demo_mode",
    "load_and_merge_oulad",
    "plot_to_base64",
    "predict_student_batch",
    "predict_student_outcome",
    "prepare_features",
    "run_all_models_summary",
    "run_single_classification_model",
    "run_single_regression_model",
    "run_unsupervised_dbscan",
    "run_unsupervised_hierarchical",
    "run_unsupervised_kmeans",
    "run_unsupervised_pca",
    "run_unsupervised_tsne",
    "run_unsupervised_umap",
    "simulate_study_impact",
    "train_custom_model",
]
