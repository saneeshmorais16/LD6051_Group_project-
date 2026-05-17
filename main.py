# ============================================================
# LD6051 - MACHINE LEARNING ON CLOUD
# VS CODE / LOCAL MACHINE VERSION
# DATASET: ./data/data.csv
# ============================================================
#
# How to run:
#   1. Download the UCI dataset:
#      Predict Students' Dropout and Academic Success
#   2. Put the CSV file inside the data folder.
#   3. Rename it to: data.csv
#   4. Install requirements:
#      pip install -r requirements.txt
#   5. Run:
#      python main.py
#
# Dataset target:
#   Target = Dropout / Enrolled / Graduate
#
# Assignment interpretation:
#   Dropout  -> Low / At-Risk
#   Enrolled -> Medium
#   Graduate -> High / Successful
#
# Output folder:
#   ./student_performance_outputs
# ============================================================

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# GLOBAL SETTINGS
# ============================================================
RANDOM_STATE = 42
CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
OUTPUT_ROOT = BASE_DIR / "student_performance_outputs"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# Coded categorical fields in this dataset
CATEGORICAL_CODED_COLS = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

# Strong progression variables used in the reduced-feature experiment
REDUCED_FEATURE_DROP_COLS = [
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]


# ============================================================
# RESULT CONTAINER
# ============================================================
@dataclass
class ExperimentResult:
    name: str
    best_estimator: object
    best_params: Dict
    cv_f1_weighted: float
    test_accuracy: float
    test_precision_weighted: float
    test_recall_weighted: float
    test_f1_weighted: float
    test_roc_auc_ovr_weighted: float
    classification_rep: str
    confusion_mat: np.ndarray
    y_test: pd.Series
    y_pred: np.ndarray
    y_prob: np.ndarray
    X_test: pd.DataFrame
    fit_time_seconds: float
    predict_time_seconds: float
    avg_prediction_confidence: float
    predicted_class_distribution: Dict[str, int]


# ============================================================
# PROJECT FOLDER SETUP
# ============================================================
def make_output_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "eda": root / "task2_eda",
        "tables": root / "tables_for_report",
        "figures": root / "figures_for_report",
        "full_features": root / "task4_5_full_feature_set",
        "reduced_features": root / "task4_5_reduced_feature_set",
    }

    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    return dirs


# ============================================================
# TASK 1 - LOAD DATASET
# ============================================================
def load_data(file_path: Path = DATA_PATH) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"\nCould not find the dataset at: {file_path}\n\n"
            "Fix:\n"
            "1. Create a folder called data if it does not exist.\n"
            "2. Put the UCI dataset CSV inside that folder.\n"
            "3. Rename the file to data.csv.\n"
            "Expected path: ./data/data.csv\n"
        )

    df = pd.read_csv(path, sep=";")

    # Fix awkward column name if needed
    if "Daytime/evening attendance\t" in df.columns:
        df = df.rename(columns={"Daytime/evening attendance\t": "Daytime/evening attendance"})

    required_cols = {"Target"}
    missing_required = required_cols.difference(df.columns)
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    return df


def add_performance_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds wording closer to the assessment brief.
    This does not replace the real target.
    """
    df = df.copy()
    mapping = {
        "Dropout": "Low",
        "Enrolled": "Medium",
        "Graduate": "High",
    }
    df["Performance_Proxy"] = df["Target"].map(mapping)
    return df


def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Age at enrollment" in df.columns:
        df["Age_Band"] = pd.cut(
            df["Age at enrollment"],
            bins=[15, 20, 25, 35, 80],
            labels=["16-20", "21-25", "26-35", "36+"],
        )
    return df


# ============================================================
# TASK 2 - DATA ANALYSIS & OPPORTUNITY IDENTIFICATION
# ============================================================
def save_dataset_summary(df: pd.DataFrame, out_dir: Path) -> None:
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isnull().sum().sum()),
        "target_distribution": df["Target"].value_counts().to_dict(),
        "performance_proxy_distribution": df["Performance_Proxy"].value_counts().to_dict(),
    }

    with open(out_dir / "dataset_overview.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    df.describe(include="all").to_csv(out_dir / "dataset_describe.csv")

    missing_df = df.isnull().sum().reset_index()
    missing_df.columns = ["column", "missing_count"]
    missing_df.to_csv(out_dir / "missing_values.csv", index=False)

    class_share = (
        df["Target"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .rename_axis("Target")
        .reset_index(name="Percent")
    )
    class_share.to_csv(out_dir / "target_class_percentages.csv", index=False)


def save_eda(df: pd.DataFrame, out_dir: Path) -> None:
    # Target class distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Target", order=CLASS_ORDER)
    plt.title("Target Class Distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "target_class_distribution.png", dpi=300)
    plt.close()

    # Admission grade
    if "Admission grade" in df.columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(df["Admission grade"], bins=20, kde=True)
        plt.title("Distribution of Admission Grade")
        plt.tight_layout()
        plt.savefig(out_dir / "admission_grade_distribution.png", dpi=300)
        plt.close()

    # Age at enrollment
    if "Age at enrollment" in df.columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(df["Age at enrollment"], bins=20, kde=True)
        plt.title("Distribution of Age at Enrollment")
        plt.tight_layout()
        plt.savefig(out_dir / "age_at_enrollment_distribution.png", dpi=300)
        plt.close()

    # Boxplots
    boxplot_items = [
        ("Admission grade", "Admission Grade by Target"),
        ("Curricular units 1st sem (approved)", "1st Semester Approved Units by Target"),
        ("Curricular units 2nd sem (approved)", "2nd Semester Approved Units by Target"),
        ("Curricular units 1st sem (grade)", "1st Semester Grade by Target"),
        ("Curricular units 2nd sem (grade)", "2nd Semester Grade by Target"),
    ]

    for col, title in boxplot_items:
        if col in df.columns:
            plt.figure(figsize=(7, 4))
            sns.boxplot(data=df, x="Target", y=col, order=CLASS_ORDER)
            plt.title(title)
            plt.tight_layout()
            safe_name = col.replace("/", "_").replace(" ", "_")
            plt.savefig(out_dir / f"{safe_name}_by_target.png", dpi=300)
            plt.close()

    # Grouped plots
    countplot_items = [
        "Gender",
        "Scholarship holder",
        "Debtor",
        "Tuition fees up to date",
        "International",
    ]

    for col in countplot_items:
        if col in df.columns:
            plt.figure(figsize=(7, 4))
            sns.countplot(data=df, x=col, hue="Target", hue_order=CLASS_ORDER)
            plt.title(f"{col} by Target")
            plt.tight_layout()
            plt.savefig(out_dir / f"{col.replace(' ', '_')}_by_target.png", dpi=300)
            plt.close()

    # Correlation heatmap
    numeric_cols = df.select_dtypes(include=np.number).columns
    plt.figure(figsize=(13, 10))
    corr = df[numeric_cols].corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=300)
    plt.close()

    # Helpful extra correlation table
    if "Curricular units 2nd sem (grade)" in corr.columns:
        top_corr = (
            corr["Curricular units 2nd sem (grade)"]
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        top_corr.columns = ["Feature", "Correlation"]
        top_corr.to_csv(out_dir / "top_correlations_with_2nd_sem_grade.csv", index=False)


# ============================================================
# TASK 3 - DATA PRE-PROCESSING
# ============================================================
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds features that are useful and still easy to explain.
    In reduced_feature_mode, the strongest direct progression
    variables are removed.
    """

    def __init__(self, reduced_feature_mode: bool = False):
        self.reduced_feature_mode = reduced_feature_mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if {
            "Curricular units 1st sem (approved)",
            "Curricular units 2nd sem (approved)"
        }.issubset(X.columns):
            X["approved_progression_delta"] = (
                X["Curricular units 2nd sem (approved)"] -
                X["Curricular units 1st sem (approved)"]
            )

        if {
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (grade)"
        }.issubset(X.columns):
            X["grade_progression_delta"] = (
                X["Curricular units 2nd sem (grade)"] -
                X["Curricular units 1st sem (grade)"]
            )
            X["mean_semester_grade"] = (
                X["Curricular units 1st sem (grade)"] +
                X["Curricular units 2nd sem (grade)"]
            ) / 2

        if {
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (enrolled)"
        }.issubset(X.columns):
            X["approval_ratio_1st_sem"] = (
                X["Curricular units 1st sem (approved)"] /
                (X["Curricular units 1st sem (enrolled)"] + 1)
            )

        if {
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (enrolled)"
        }.issubset(X.columns):
            X["approval_ratio_2nd_sem"] = (
                X["Curricular units 2nd sem (approved)"] /
                (X["Curricular units 2nd sem (enrolled)"] + 1)
            )

        if {
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (evaluations)"
        }.issubset(X.columns):
            X["evaluation_efficiency_1st"] = (
                X["Curricular units 1st sem (approved)"] /
                (X["Curricular units 1st sem (evaluations)"] + 1)
            )

        if {
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (evaluations)"
        }.issubset(X.columns):
            X["evaluation_efficiency_2nd"] = (
                X["Curricular units 2nd sem (approved)"] /
                (X["Curricular units 2nd sem (evaluations)"] + 1)
            )

        if {"Debtor", "Tuition fees up to date", "Scholarship holder"}.issubset(X.columns):
            X["financial_risk_score"] = (
                X["Debtor"].astype(float)
                + (1 - X["Tuition fees up to date"].astype(float))
                + (1 - X["Scholarship holder"].astype(float))
            )

        if self.reduced_feature_mode:
            X = X.drop(columns=[c for c in REDUCED_FEATURE_DROP_COLS if c in X.columns], errors="ignore")

        return X


def build_preprocessor(X_sample: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = [c for c in CATEGORICAL_CODED_COLS if c in X_sample.columns]
    numeric_cols = [c for c in X_sample.columns if c not in categorical_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def save_preprocessing_summary(df: pd.DataFrame, out_path: Path) -> None:
    categorical_cols = [c for c in CATEGORICAL_CODED_COLS if c in df.columns]
    numeric_cols = [c for c in df.columns if c not in categorical_cols + ["Target", "Performance_Proxy", "Age_Band"]]

    summary = pd.DataFrame([
        {"Item": "Total rows", "Value": df.shape[0]},
        {"Item": "Total columns", "Value": df.shape[1]},
        {"Item": "Missing values", "Value": int(df.isnull().sum().sum())},
        {"Item": "Categorical coded columns", "Value": len(categorical_cols)},
        {"Item": "Numeric columns", "Value": len(numeric_cols)},
        {"Item": "Target classes", "Value": df["Target"].nunique()},
        {"Item": "Uses SMOTE", "Value": "Yes"},
        {"Item": "Uses scaling", "Value": "Yes"},
        {"Item": "Uses one-hot encoding", "Value": "Yes"},
    ])
    summary.to_csv(out_path, index=False)


def save_feature_engineering_summary(out_path: Path) -> None:
    summary = pd.DataFrame([
        {"Feature": "approved_progression_delta", "Meaning": "Change in approved units from 1st to 2nd semester"},
        {"Feature": "grade_progression_delta", "Meaning": "Change in grade from 1st to 2nd semester"},
        {"Feature": "mean_semester_grade", "Meaning": "Average of 1st and 2nd semester grades"},
        {"Feature": "approval_ratio_1st_sem", "Meaning": "Approved units relative to enrolled units in 1st semester"},
        {"Feature": "approval_ratio_2nd_sem", "Meaning": "Approved units relative to enrolled units in 2nd semester"},
        {"Feature": "evaluation_efficiency_1st", "Meaning": "Approved units relative to evaluations in 1st semester"},
        {"Feature": "evaluation_efficiency_2nd", "Meaning": "Approved units relative to evaluations in 2nd semester"},
        {"Feature": "financial_risk_score", "Meaning": "Simple pressure score using debtor, fees, scholarship"},
    ])
    summary.to_csv(out_path, index=False)


# ============================================================
# TASK 4 - MODEL SELECTION & TRAINING
# Colab and VS-Code safe grids: smaller but still strong
# ============================================================
MODEL_CONFIGS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE),
        {
            "model__C": [0.5, 1, 5],
            "model__solver": ["lbfgs"],
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {
            "model__max_depth": [5, 8, None],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {
            "model__n_estimators": [150, 250],
            "model__max_depth": [8, None],
            "model__min_samples_leaf": [1, 2],
        },
    ),
    "SVM": (
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        {
            "model__C": [1, 3],
            "model__kernel": ["rbf"],
        },
    ),
    "Neural Network": (
        MLPClassifier(max_iter=800, random_state=RANDOM_STATE),
        {
            "model__hidden_layer_sizes": [(64,), (128,)],
            "model__alpha": [0.0001, 0.001],
        },
    ),
}


def save_model_rationale_table(out_path: Path) -> None:
    rationale = pd.DataFrame([
        {"Model": "Logistic Regression", "Why included": "Interpretable baseline", "Strength": "Simple and explainable", "Weakness": "May miss non-linear patterns"},
        {"Model": "Decision Tree", "Why included": "Readable rule-based model", "Strength": "Easy to interpret", "Weakness": "Can overfit"},
        {"Model": "Random Forest", "Why included": "Strong tabular-data benchmark", "Strength": "Handles non-linearity well", "Weakness": "Less transparent than a single tree"},
        {"Model": "SVM", "Why included": "Margin-based classifier", "Strength": "Can perform well on complex boundaries", "Weakness": "Less interpretable"},
        {"Model": "Neural Network", "Why included": "Flexible non-linear learner", "Strength": "Can capture complex interactions", "Weakness": "Harder to explain"},
    ])
    rationale.to_csv(out_path, index=False)


def evaluate_model(
    model_name: str,
    estimator,
    param_grid: Dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    reduced_feature_mode: bool,
) -> ExperimentResult:
    fe = FeatureEngineer(reduced_feature_mode=reduced_feature_mode)
    X_train_fe = fe.fit_transform(X_train)
    preprocessor = build_preprocessor(X_train_fe)

    pipeline = ImbPipeline(
        steps=[
            ("features", FeatureEngineer(reduced_feature_mode=reduced_feature_mode)),
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
            ("model", estimator),
        ]
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=1,
        refit=True,
    )

    fit_start = time.perf_counter()
    search.fit(X_train, y_train)
    fit_time = time.perf_counter() - fit_start

    pred_start = time.perf_counter()
    y_pred = search.predict(X_test)
    y_prob = search.predict_proba(X_test)
    predict_time = time.perf_counter() - pred_start

    test_accuracy = accuracy_score(y_test, y_pred)
    test_precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    test_recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    test_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    y_test_bin = label_binarize(y_test, classes=CLASS_ORDER)
    test_auc = roc_auc_score(y_test_bin, y_prob, multi_class="ovr", average="weighted")

    pred_confidence = float(np.mean(np.max(y_prob, axis=1)))
    pred_dist = pd.Series(y_pred).value_counts().to_dict()

    return ExperimentResult(
        name=model_name,
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_f1_weighted=search.best_score_,
        test_accuracy=test_accuracy,
        test_precision_weighted=test_precision,
        test_recall_weighted=test_recall,
        test_f1_weighted=test_f1,
        test_roc_auc_ovr_weighted=test_auc,
        classification_rep=classification_report(y_test, y_pred, digits=4),
        confusion_mat=confusion_matrix(y_test, y_pred, labels=CLASS_ORDER),
        y_test=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        X_test=X_test,
        fit_time_seconds=fit_time,
        predict_time_seconds=predict_time,
        avg_prediction_confidence=pred_confidence,
        predicted_class_distribution=pred_dist,
    )


# ============================================================
# TASK 5 - MODEL EVALUATION & VISUALISATION
# ============================================================
def plot_confusion_matrix_file(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_multiclass_roc(best_estimator, X_test: pd.DataFrame, y_test: pd.Series, out_path: Path) -> None:
    y_score = best_estimator.predict_proba(X_test)
    y_test_bin = label_binarize(y_test, classes=CLASS_ORDER)

    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_ORDER):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        plt.plot(fpr, tpr, label=class_name)

    plt.plot([0, 1], [0, 1], linestyle="--", color="red")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_precision_recall(best_estimator, X_test: pd.DataFrame, y_test: pd.Series, out_path: Path) -> None:
    y_score = best_estimator.predict_proba(X_test)
    y_test_bin = label_binarize(y_test, classes=CLASS_ORDER)

    plt.figure(figsize=(8, 6))
    for i, class_name in enumerate(CLASS_ORDER):
        precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_score[:, i])
        plt.plot(recall, precision, label=class_name)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("One-vs-Rest Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_predicted_class_distribution(pred_dist: Dict[str, int], out_path: Path) -> None:
    dist_df = pd.DataFrame({
        "Class": list(pred_dist.keys()),
        "Count": list(pred_dist.values())
    })

    plt.figure(figsize=(6, 4))
    sns.barplot(data=dist_df, x="Class", y="Count")
    plt.title("Predicted Class Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_feature_importance(best_estimator, out_path: Path) -> None:
    model = best_estimator.named_steps["model"]
    preprocessor = best_estimator.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.mean(np.abs(model.coef_), axis=0)
    else:
        return

    fi = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    fi = fi.sort_values("Importance", ascending=False).head(20)

    plt.figure(figsize=(11, 7))
    sns.barplot(data=fi, x="Importance", y="Feature")
    plt.title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    fi.to_csv(out_path.with_suffix(".csv"), index=False)


def save_hyperparameter_table(results: List[ExperimentResult], out_path: Path) -> None:
    hp_df = pd.DataFrame([
        {"Model": r.name, "Best_Params": json.dumps(r.best_params)}
        for r in results
    ])
    hp_df.to_csv(out_path, index=False)


def save_efficiency_table(results: List[ExperimentResult], out_path: Path) -> None:
    eff_df = pd.DataFrame([
        {
            "Model": r.name,
            "Fit_Time_Seconds": r.fit_time_seconds,
            "Predict_Time_Seconds": r.predict_time_seconds,
            "Avg_Prediction_Confidence": r.avg_prediction_confidence,
        }
        for r in results
    ])
    eff_df.to_csv(out_path, index=False)


def save_best_model_summary(best: ExperimentResult, out_path: Path, experiment_name: str) -> None:
    lines = [
        f"Best model summary - {experiment_name}",
        "=" * (22 + len(experiment_name)),
        f"Best model: {best.name}",
        f"CV weighted F1: {best.cv_f1_weighted:.4f}",
        f"Test accuracy: {best.test_accuracy:.4f}",
        f"Test precision: {best.test_precision_weighted:.4f}",
        f"Test recall: {best.test_recall_weighted:.4f}",
        f"Test F1: {best.test_f1_weighted:.4f}",
        f"Test AUC: {best.test_roc_auc_ovr_weighted:.4f}",
        f"Average prediction confidence: {best.avg_prediction_confidence:.4f}",
        "",
        "Predicted class distribution:",
        json.dumps(best.predicted_class_distribution, indent=2),
        "",
        "Best parameters:",
        json.dumps(best.best_params, indent=2),
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_classwise_metrics(y_test: pd.Series, y_pred: np.ndarray, out_path: Path) -> None:
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_path)


def save_misclassification_summary(cm: np.ndarray, out_path: Path) -> None:
    rows = []
    for i, actual_class in enumerate(CLASS_ORDER):
        for j, predicted_class in enumerate(CLASS_ORDER):
            if i != j:
                rows.append({
                    "Actual": actual_class,
                    "Predicted": predicted_class,
                    "Count": int(cm[i, j]),
                })
    pd.DataFrame(rows).sort_values("Count", ascending=False).to_csv(out_path, index=False)


# ============================================================
# TASK 6 - PROFESSIONALISM & ETHICS
# ============================================================
def ethical_data_audit(df: pd.DataFrame, out_path: Path) -> None:
    sensitive_cols = [
        "Gender",
        "Age at enrollment",
        "Age_Band",
        "Scholarship holder",
        "Debtor",
        "Tuition fees up to date",
        "International",
        "Nacionality",
        "Displaced",
    ]
    present = [c for c in sensitive_cols if c in df.columns]

    lines = [
        "ETHICAL DATA AUDIT - STUDENT OUTCOME DATASET",
        "===========================================",
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        "",
        "Missing values per column:",
        df.isnull().sum().to_string(),
        "",
        "Sensitive / contextual columns found:",
    ]

    if present:
        lines.extend([f"- {c}" for c in present])
    else:
        lines.append("- None")

    lines.extend([
        "",
        "Why this matters:",
        "These fields can help explain student risk, but they can also create fairness concerns",
        "if the model reflects structural differences rather than only learning need.",
        "",
        "Use in practice:",
        "The model should support student intervention and human review, not automatic decisions.",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def class_recall_for_target(actual: pd.Series, pred: np.ndarray, target_label: str) -> float:
    actual_bin = (actual == target_label).astype(int)
    pred_bin = (pd.Series(pred, index=actual.index) == target_label).astype(int)

    if actual_bin.sum() == 0:
        return np.nan

    return recall_score(actual_bin, pred_bin, zero_division=0)


def fairness_audit_by_group(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    original_df: pd.DataFrame,
    group_column: str,
    out_path: Path,
) -> pd.DataFrame:
    if group_column not in original_df.columns:
        return pd.DataFrame()

    audit_df = X_test.copy()
    audit_df[group_column] = original_df.loc[X_test.index, group_column]
    audit_df["actual"] = y_test.values
    audit_df["pred"] = model.predict(X_test)

    rows = []
    for group in audit_df[group_column].dropna().unique():
        subset = audit_df[audit_df[group_column] == group]
        if subset.empty:
            continue

        rows.append({
            "group_column": group_column,
            "group": str(group),
            "count": len(subset),
            "accuracy": accuracy_score(subset["actual"], subset["pred"]),
            "precision_weighted": precision_score(
                subset["actual"], subset["pred"], average="weighted", zero_division=0
            ),
            "recall_weighted": recall_score(
                subset["actual"], subset["pred"], average="weighted", zero_division=0
            ),
            "f1_weighted": f1_score(
                subset["actual"], subset["pred"], average="weighted", zero_division=0
            ),
            "recall_dropout_class": class_recall_for_target(
                subset["actual"], subset["pred"].values, "Dropout"
            ),
        })

    result_df = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)
    if not result_df.empty:
        result_df.to_csv(out_path, index=False)

    return result_df


def save_fairness_gap_summary(group_results: List[pd.DataFrame], out_path: Path) -> None:
    rows = []

    for df in group_results:
        if df.empty:
            continue

        group_col = df["group_column"].iloc[0]

        rows.append({
            "group_column": group_col,
            "max_f1": df["f1_weighted"].max(),
            "min_f1": df["f1_weighted"].min(),
            "f1_gap": df["f1_weighted"].max() - df["f1_weighted"].min(),
            "max_recall_dropout": df["recall_dropout_class"].max(skipna=True),
            "min_recall_dropout": df["recall_dropout_class"].min(skipna=True),
            "recall_dropout_gap": df["recall_dropout_class"].max(skipna=True) - df["recall_dropout_class"].min(skipna=True),
        })

    if rows:
        pd.DataFrame(rows).to_csv(out_path, index=False)


# ============================================================
# RUN ONE EXPERIMENT
# ============================================================
def run_experiment(df: pd.DataFrame, out_dir: Path, reduced_feature_mode: bool, experiment_name: str) -> Tuple[pd.DataFrame, ExperimentResult]:
    X = df.drop(columns=["Target", "Performance_Proxy"])
    y = df["Target"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    results: List[ExperimentResult] = []

    for model_name, (estimator, param_grid) in MODEL_CONFIGS.items():
        print(f"Running {model_name} | reduced_feature_mode={reduced_feature_mode}")
        result = evaluate_model(
            model_name=model_name,
            estimator=estimator,
            param_grid=param_grid,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            reduced_feature_mode=reduced_feature_mode,
        )
        results.append(result)

    summary_df = pd.DataFrame([
        {
            "Model": r.name,
            "CV_F1_Weighted": r.cv_f1_weighted,
            "Test_Accuracy": r.test_accuracy,
            "Test_Precision_Weighted": r.test_precision_weighted,
            "Test_Recall_Weighted": r.test_recall_weighted,
            "Test_F1_Weighted": r.test_f1_weighted,
            "Test_ROC_AUC_OVR_Weighted": r.test_roc_auc_ovr_weighted,
            "Fit_Time_Seconds": r.fit_time_seconds,
            "Predict_Time_Seconds": r.predict_time_seconds,
            "Avg_Prediction_Confidence": r.avg_prediction_confidence,
            "Best_Params": json.dumps(r.best_params),
        }
        for r in results
    ]).sort_values("Test_F1_Weighted", ascending=False)

    summary_df.to_csv(out_dir / "model_comparison.csv", index=False)
    save_hyperparameter_table(results, out_dir / "hyperparameter_table.csv")
    save_efficiency_table(results, out_dir / "efficiency_table.csv")

    best = max(results, key=lambda r: r.test_f1_weighted)

    with open(out_dir / "best_model_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best model: {best.name}\n\n")
        f.write("Best parameters:\n")
        f.write(json.dumps(best.best_params, indent=2))
        f.write("\n\nClassification report:\n")
        f.write(best.classification_rep)

    save_best_model_summary(best, out_dir / "best_model_summary.txt", experiment_name)
    save_classwise_metrics(best.y_test, best.y_pred, out_dir / "best_model_classwise_metrics.csv")
    save_misclassification_summary(best.confusion_mat, out_dir / "misclassification_summary.csv")

    plot_confusion_matrix_file(best.confusion_mat, best.name, out_dir / "best_confusion_matrix.png")
    plot_multiclass_roc(best.best_estimator, best.X_test, best.y_test, out_dir / "best_roc_curves.png")
    plot_precision_recall(best.best_estimator, best.X_test, best.y_test, out_dir / "best_precision_recall_curves.png")
    plot_predicted_class_distribution(best.predicted_class_distribution, out_dir / "predicted_class_distribution.png")
    save_feature_importance(best.best_estimator, out_dir / "best_feature_importance.png")

    # Ethics outputs
    df_audit = add_age_band(df.copy())
    ethics_dir = out_dir / "ethics_audit"
    ethics_dir.mkdir(parents=True, exist_ok=True)

    ethical_data_audit(df_audit, ethics_dir / "ethical_data_audit.txt")

    fairness_tables = []
    for group_col in [
        "Gender",
        "Age_Band",
        "Scholarship holder",
        "Debtor",
        "Tuition fees up to date",
        "International",
    ]:
        fairness_df = fairness_audit_by_group(
            model=best.best_estimator,
            X_test=best.X_test,
            y_test=best.y_test,
            original_df=df_audit,
            group_column=group_col,
            out_path=ethics_dir / f"fairness_by_{group_col}.csv",
        )
        fairness_tables.append(fairness_df)

    save_fairness_gap_summary(fairness_tables, ethics_dir / "fairness_gap_summary.csv")

    return summary_df, best


# ============================================================
# COMPARE FULL VS REDUCED FEATURE SET
# ============================================================
def merge_experiment_comparison(
    full_df: pd.DataFrame,
    reduced_df: pd.DataFrame,
    out_path: Path
) -> None:
    left = full_df[["Model", "Test_Accuracy", "Test_F1_Weighted", "Test_ROC_AUC_OVR_Weighted"]].copy()
    right = reduced_df[["Model", "Test_Accuracy", "Test_F1_Weighted", "Test_ROC_AUC_OVR_Weighted"]].copy()

    left.columns = ["Model", "Accuracy_Full", "F1_Full", "AUC_Full"]
    right.columns = ["Model", "Accuracy_Reduced", "F1_Reduced", "AUC_Reduced"]

    merged = left.merge(right, on="Model", how="inner")
    merged["Delta_Accuracy"] = merged["Accuracy_Full"] - merged["Accuracy_Reduced"]
    merged["Delta_F1"] = merged["F1_Full"] - merged["F1_Reduced"]
    merged["Delta_AUC"] = merged["AUC_Full"] - merged["AUC_Reduced"]

    merged.sort_values("F1_Full", ascending=False).to_csv(out_path, index=False)


# ============================================================
# REPORT-READY FILE COLLECTION
# ============================================================
def copy_key_report_files(dirs: Dict[str, Path]) -> None:
    report_figs = [
        dirs["eda"] / "target_class_distribution.png",
        dirs["eda"] / "admission_grade_distribution.png",
        dirs["eda"] / "age_at_enrollment_distribution.png",
        dirs["eda"] / "correlation_heatmap.png",
        dirs["full_features"] / "best_confusion_matrix.png",
        dirs["full_features"] / "best_roc_curves.png",
        dirs["full_features"] / "best_precision_recall_curves.png",
        dirs["full_features"] / "best_feature_importance.png",
        dirs["reduced_features"] / "best_confusion_matrix.png",
        dirs["reduced_features"] / "best_roc_curves.png",
    ]

    for path in report_figs:
        if path.exists():
            target = dirs["figures"] / path.name
            target.write_bytes(path.read_bytes())

    report_tables = [
        dirs["root"] / "dataset_describe.csv",
        dirs["root"] / "missing_values.csv",
        dirs["root"] / "target_class_percentages.csv",
        dirs["root"] / "preprocessing_summary.csv",
        dirs["root"] / "feature_engineering_summary.csv",
        dirs["root"] / "model_rationale_table.csv",
        dirs["full_features"] / "model_comparison.csv",
        dirs["full_features"] / "hyperparameter_table.csv",
        dirs["full_features"] / "efficiency_table.csv",
        dirs["full_features"] / "best_model_classwise_metrics.csv",
        dirs["full_features"] / "misclassification_summary.csv",
        dirs["reduced_features"] / "model_comparison.csv",
        dirs["reduced_features"] / "hyperparameter_table.csv",
        dirs["reduced_features"] / "efficiency_table.csv",
        dirs["tables"] / "full_vs_reduced_comparison.csv",
    ]

    for path in report_tables:
        if path.exists():
            target = dirs["tables"] / path.name
            target.write_bytes(path.read_bytes())


# ============================================================
# FINAL RECOMMENDATION
# ============================================================
def save_final_recommendation(
    best_full: ExperimentResult,
    best_reduced: ExperimentResult,
    out_path: Path
) -> None:
    lines = [
        "FINAL MODEL RECOMMENDATION",
        "==========================",
        "",
        f"Best model with full feature set: {best_full.name}",
        f"  Accuracy: {best_full.test_accuracy:.4f}",
        f"  F1: {best_full.test_f1_weighted:.4f}",
        f"  AUC: {best_full.test_roc_auc_ovr_weighted:.4f}",
        "",
        f"Best model with reduced feature set: {best_reduced.name}",
        f"  Accuracy: {best_reduced.test_accuracy:.4f}",
        f"  F1: {best_reduced.test_f1_weighted:.4f}",
        f"  AUC: {best_reduced.test_roc_auc_ovr_weighted:.4f}",
        "",
        "How to use this in the report:",
        "- The full feature set shows the strongest overall predictive performance.",
        "- The reduced feature set shows how much the system depends on progression-related academic indicators.",
        "- Both experiments should be discussed as part of critical evaluation.",
        "",
        "Professional note:",
        "This model should support human review and student intervention, not automatic decision-making.",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# MAIN
# ============================================================
def main():
    print("LD6051 Student Performance Prediction Project")
    print("============================================")
    print(f"Looking for dataset at: {DATA_PATH}")

    dirs = make_output_dirs(OUTPUT_ROOT)

    # Load dataset
    df = load_data(DATA_PATH)
    df = add_performance_proxy(df)

    # Project-wide outputs
    save_dataset_summary(df, dirs["root"])
    save_eda(df, dirs["eda"])
    save_preprocessing_summary(df, dirs["root"] / "preprocessing_summary.csv")
    save_feature_engineering_summary(dirs["root"] / "feature_engineering_summary.csv")
    save_model_rationale_table(dirs["root"] / "model_rationale_table.csv")

    # Full feature experiment
    full_df, best_full = run_experiment(
        df=df,
        out_dir=dirs["full_features"],
        reduced_feature_mode=False,
        experiment_name="full feature set",
    )

    # Reduced feature experiment
    reduced_df, best_reduced = run_experiment(
        df=df,
        out_dir=dirs["reduced_features"],
        reduced_feature_mode=True,
        experiment_name="reduced feature set",
    )

    # Compare experiments
    merge_experiment_comparison(
        full_df=full_df,
        reduced_df=reduced_df,
        out_path=dirs["tables"] / "full_vs_reduced_comparison.csv",
    )

    # Final recommendation
    save_final_recommendation(
        best_full=best_full,
        best_reduced=best_reduced,
        out_path=dirs["root"] / "final_model_recommendation.txt",
    )

    # Copy useful files into report-ready folders
    copy_key_report_files(dirs)

    print("\n=== FULL FEATURE SET ===")
    print(full_df.to_string(index=False))

    print("\n=== REDUCED FEATURE SET ===")
    print(reduced_df.to_string(index=False))

    print(f"\nSaved outputs to: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()
