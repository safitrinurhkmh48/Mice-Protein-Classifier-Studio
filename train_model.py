"""Training pipeline Mice Protein Classifier berdasarkan proposal Kelompok 4.

Model: Random Forest dan SVM (RBF)
Validasi: 5-fold StratifiedGroupKFold, grouping berdasarkan ID individu yang diturunkan dari prefiks MouseID
Input model: 77 fitur protein; metadata eksperimen tidak digunakan sebagai prediktor.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mice_protein.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "hasil"
SEED = 42

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
}


def metric_pack(y_true, y_pred, probabilities, classes):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc_ovr": float(roc_auc_score(y_true, probabilities, labels=classes, multi_class="ovr", average="macro")),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    features = [c for c in df.columns if c.endswith("_N")]
    required = {"MouseID", "Genotype", "Treatment", "Behavior", "class"}
    missing_required = sorted(required - set(df.columns))
    if missing_required:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_required}")
    if len(df) != 1080 or len(features) != 77:
        raise ValueError(f"Dataset tidak sesuai rancangan: ditemukan {len(df)} baris dan {len(features)} fitur.")

    # ID pengukuran, misalnya 309_1 s.d. 309_15, dipetakan ke ID individu 309.
    # Raw MouseID bersifat unik per pengukuran; prefiks sebelum underscore adalah group ID.
    group_id = df["MouseID"].astype(str).str.rsplit("_", n=1).str[0]
    mouse_table = pd.DataFrame({"mouse": group_id, "label": df["class"].astype(str)}).drop_duplicates()
    if mouse_table["mouse"].nunique() != 72 or mouse_table.groupby("mouse")["label"].nunique().max() != 1:
        raise ValueError("Struktur MouseID/kelas tidak sesuai: diharapkan 72 individu dan satu kelas per individu.")

    # Holdout test dibagi pada tingkat individu, bukan baris pengukuran.
    train_mice, test_mice = train_test_split(
        mouse_table["mouse"], test_size=0.25, random_state=SEED,
        stratify=mouse_table["label"],
    )
    train_mask = group_id.isin(set(train_mice)).to_numpy()
    test_mask = group_id.isin(set(test_mice)).to_numpy()
    X_all = df.loc[:, features].apply(pd.to_numeric, errors="coerce")
    y_all = df["class"].astype(str)
    X_train, X_test = X_all.loc[train_mask].reset_index(drop=True), X_all.loc[test_mask].reset_index(drop=True)
    y_train, y_test = y_all.loc[train_mask].reset_index(drop=True), y_all.loc[test_mask].reset_index(drop=True)
    groups_train = group_id.loc[train_mask].reset_index(drop=True)
    groups_test = group_id.loc[test_mask].reset_index(drop=True)
    if set(groups_train) & set(groups_test):
        raise RuntimeError("Kebocoran individu ditemukan antara data latih dan data uji.")
    split_audit = mouse_table.copy()
    split_audit["partisi"] = split_audit["mouse"].map(
        lambda mouse: "train" if mouse in set(train_mice) else "holdout_test"
    )
    split_audit.rename(columns={"mouse": "MouseGroup", "label": "class"}).to_csv(
        RESULT_DIR / "pemisahan_holdout_per_mencit.csv", index=False
    )

    classes = sorted(y_all.unique().tolist())
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(cv.split(X_train, y_train, groups_train))
    fold_assignment = []
    for fold_no, (_, valid_idx) in enumerate(cv_splits, start=1):
        for mouse in groups_train.iloc[valid_idx].unique():
            fold_assignment.append({"MouseGroup": mouse, "FoldValidasi": fold_no})
    pd.DataFrame(fold_assignment).to_csv(RESULT_DIR / "fold_assignment_mencit.csv", index=False)

    # Pipeline imputasi median berada di dalam setiap fold.
    # Scaling hanya dipakai untuk SVM, sesuai rancangan proposal.
    pipelines = {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", RandomForestClassifier(random_state=SEED, n_estimators=300, n_jobs=1)),
        ]),
        "SVM (RBF)": Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=False, decision_function_shape="ovr", random_state=SEED)),
        ]),
    }
    parameter_grids = {
        "Random Forest": {
            "model__max_depth": [None, 18],
            "model__min_samples_leaf": [1, 2],
            "model__max_features": ["sqrt"],
        },
        "SVM (RBF)": {
            "model__C": [0.5, 1, 10],
            "model__gamma": ["scale", "auto"],
        },
    }

    models = {}
    evaluation = {
        "classes": classes,
        "features": features,
        "models": {},
        "train_test": {
            "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
            "train_mice": int(groups_train.nunique()), "test_mice": int(groups_test.nunique()),
            "mouse_overlap": 0,
        },
    }
    summary_metrics = []

    for model_name, pipeline in pipelines.items():
        print(f"\n=== Tuning {model_name} ===", flush=True)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grids[model_name],
            scoring=SCORING,
            refit="f1_macro",
            cv=cv_splits,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train, groups=groups_train)
        fitted = search.best_estimator_
        # SVM memerlukan estimasi probabilitas untuk keluaran aplikasi/ROC.
        # Kalibrasi dilakukan dengan fold yang sama-sama group-aware agar pengukuran
        # satu mencit tidak tersebar antara bagian kalibrasi dan pelatihan.
        if model_name == "SVM (RBF)":
            fitted = CalibratedClassifierCV(
                estimator=fitted, method="sigmoid", cv=cv_splits, ensemble=False,
                n_jobs=1,
            )
            fitted.fit(X_train, y_train)
        models[model_name] = fitted

        y_pred = fitted.predict(X_test)
        y_prob = fitted.predict_proba(X_test)
        test_metrics = metric_pack(y_test, y_pred, y_prob, classes)
        best_idx = int(search.best_index_)
        cv_metrics = {}
        fold_rows = []
        for metric_key in SCORING:
            mean_value = float(search.cv_results_[f"mean_test_{metric_key}"][best_idx])
            std_value = float(search.cv_results_[f"std_test_{metric_key}"][best_idx])
            cv_metrics[metric_key] = {"mean": mean_value, "std": std_value}
        for fold_index in range(5):
            row = {"fold": fold_index + 1, "model": model_name}
            for metric_key in SCORING:
                row[metric_key] = float(search.cv_results_[f"split{fold_index}_test_{metric_key}"][best_idx])
            fold_rows.append(row)

        # Agregasi probabilitas 15 pengukuran per individu sebagai analisis tambahan.
        row_eval = pd.DataFrame({"mouse": groups_test, "actual": y_test})
        for i, label in enumerate(fitted.classes_):
            row_eval[f"prob_{label}"] = y_prob[:, i]
        prob_cols = [f"prob_{label}" for label in fitted.classes_]
        mouse_probability = row_eval.groupby("mouse")[prob_cols].mean()
        mouse_prediction = pd.Series(fitted.classes_[np.argmax(mouse_probability.to_numpy(), axis=1)], index=mouse_probability.index)
        mouse_actual = row_eval.groupby("mouse")["actual"].first().reindex(mouse_probability.index)
        cm_row = confusion_matrix(y_test, y_pred, labels=classes)
        cm_mouse = confusion_matrix(mouse_actual, mouse_prediction, labels=classes)

        class_report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
        mouse_report = classification_report(mouse_actual, mouse_prediction, labels=classes, output_dict=True, zero_division=0)

        # Permutation importance pada holdout, bukan impurity importance.
        print(f"Menghitung permutation importance {model_name}...", flush=True)
        perm = permutation_importance(
            fitted, X_test, y_test, scoring="f1_macro", n_repeats=3,
            random_state=SEED, n_jobs=1,
        )
        importance_rows = [
            {"feature": feature, "importance_mean": float(mean), "importance_std": float(std)}
            for feature, mean, std in zip(features, perm.importances_mean, perm.importances_std)
        ]
        importance_rows.sort(key=lambda item: item["importance_mean"], reverse=True)

        cv_best = cv_metrics["f1_macro"]["mean"]
        record = {
            "model": model_name,
            "best_params": search.best_params_,
            "cv": cv_metrics,
            "test": test_metrics,
            "test_per_mouse": {
                "accuracy": float(accuracy_score(mouse_actual, mouse_prediction)),
                "balanced_accuracy": float(balanced_accuracy_score(mouse_actual, mouse_prediction)),
                "f1_macro": float(f1_score(mouse_actual, mouse_prediction, average="macro", zero_division=0)),
            },
            "confusion_matrix_rows": cm_row.tolist(),
            "confusion_matrix_mice": cm_mouse.tolist(),
            "classification_report_rows": class_report,
            "classification_report_mice": mouse_report,
            "y_true": y_test.tolist(),
            "y_pred": y_pred.tolist(),
            "y_prob": y_prob.tolist(),
            "mouse_ids_test": groups_test.tolist(),
            "mouse_y_true": mouse_actual.tolist(),
            "mouse_y_pred": mouse_prediction.tolist(),
            "mouse_y_prob": mouse_probability.to_numpy().tolist(),
            "folds": fold_rows,
            "permutation_importance": importance_rows,
        }
        evaluation["models"][model_name] = record
        summary_metrics.append({
            "model": model_name,
            "cv_f1_macro_mean": cv_best,
            "cv_f1_macro_std": cv_metrics["f1_macro"]["std"],
            **{f"test_{k}": v for k, v in test_metrics.items()},
            "test_accuracy_per_mouse": record["test_per_mouse"]["accuracy"],
            "best_params": search.best_params_,
        })
        print(f"{model_name}: CV F1-macro={cv_best:.4f} ± {cv_metrics['f1_macro']['std']:.4f}; test F1={test_metrics['f1_macro']:.4f}", flush=True)

    selected_model = max(summary_metrics, key=lambda item: item["cv_f1_macro_mean"])["model"]
    bundle = {
        "models": models,
        "default_model": selected_model,
        "features": features,
        "classes": classes,
        "dataset_name": "Mice Protein Expression",
        "training_seed": SEED,
        "schema_version": 3,
        "model_names": list(models.keys()),
    }
    joblib.dump(bundle, MODEL_DIR / "model_bundle.joblib", compress=3)
    joblib.dump(evaluation, RESULT_DIR / "evaluation.joblib", compress=3)

    # CSV/JSON untuk inspeksi transparan dan dokumentasi.
    pd.DataFrame(summary_metrics).drop(columns=["best_params"]).to_csv(RESULT_DIR / "perbandingan_model.csv", index=False)
    all_folds = [fold for result in evaluation["models"].values() for fold in result["folds"]]
    pd.DataFrame(all_folds).to_csv(RESULT_DIR / "hasil_5fold_group_cv.csv", index=False)
    for model_name, result in evaluation["models"].items():
        pd.DataFrame(result["permutation_importance"]).to_csv(
            RESULT_DIR / f"permutation_importance_{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.csv",
            index=False,
        )

    summary = {
        "dataset": "Mice Protein Expression (UCI ID 342)",
        "rows": int(len(df)), "mice": int(group_id.nunique()), "protein_features": int(len(features)),
        "classes": classes, "class_counts_rows": df["class"].value_counts().sort_index().to_dict(),
        "class_counts_mice": mouse_table["label"].value_counts().sort_index().to_dict(),
        "missing_values": int(X_all.isna().sum().sum()),
        "negative_values": int((X_all < 0).sum().sum()),
        "train_test": evaluation["train_test"], "default_model": selected_model,
        "model_metrics": summary_metrics,
        "validation": "5-fold StratifiedGroupKFold on derived mouse-individual groups (MouseID prefix before final underscore); model selection by mean CV macro-F1",
        "seed": SEED,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Satu contoh berlabel dari setiap kelas, masing-masing dari individu holdout yang berbeda.
    # Metadata dipertahankan untuk demo/penilaian, tetapi predict_frame hanya memilih 77 fitur.
    holdout_source = df.loc[test_mask].copy()
    holdout_source["ID Mencit"] = group_id.loc[test_mask].to_numpy()
    demo_rows = []
    used_mouse_ids = set()
    for label in classes:
        candidates = holdout_source[holdout_source["class"].astype(str) == label].sort_values("MouseID")
        chosen = None
        for _, candidate in candidates.iterrows():
            if str(candidate["ID Mencit"]) not in used_mouse_ids:
                chosen = candidate
                break
        if chosen is None:
            raise RuntimeError(f"Tidak ditemukan contoh holdout dari individu berbeda untuk kelas {label}.")
        used_mouse_ids.add(str(chosen["ID Mencit"]))
        demo_rows.append(chosen)
    demo = pd.DataFrame(demo_rows).reset_index(drop=True)
    demo.insert(0, "Nama Sampel", [f"Contoh holdout {i + 1}" for i in range(len(demo))])
    demo[["Nama Sampel", "MouseID", "ID Mencit", "class"] + features].to_csv(ROOT / "contoh_input.csv", index=False)
    pd.DataFrame(columns=features).to_csv(ROOT / "template_input.csv", index=False)
    print("\nTraining selesai.")
    print("Model default:", selected_model)
    print(pd.DataFrame(summary_metrics)[["model", "cv_f1_macro_mean", "cv_f1_macro_std", "test_accuracy", "test_f1_macro"]].to_string(index=False))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
