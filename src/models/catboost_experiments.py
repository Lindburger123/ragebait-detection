# Train and evaluate CatBoost classifiers for perceived ragebait.
# Compare native text processing (CB1), 13 human-annotated components (CB2),
# and four umbrella variables (CB3), using the Logistic Regression CV design.
# CatBoost processes text internally, without an external TF-IDF vectorizer.
# Held-out test evaluation requires --evaluate-test.

import argparse  # Allows experiment settings to be provided in the terminal
import json  # Saves model settings and detailed evaluation results
from pathlib import Path  # Handles file and folder paths

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# -----------------------------
# 1. Columns and experiments used in the project
# -----------------------------

target_column = "PERCEIVED RAGEBAIT (0-3)"

binary_columns = [
    "AUDIENCE ADDRESS (0/1)",
    "CALL TO ACTION (0/1)",
    "INSULTS (0/1)",
    "MOCKERY/HUMILIATION (0/1)",
    "INFLAMMATORY LANGUAGE (0/1)",
    "DENIGRATION OF VALUED TARGET (0/1)",
    "EXAGGERATION (0/1)",
    "DELIBERATE ERROR (0/1)",
    "HARM/GOAL OBSTRUCTION (0/1)",
    "BLAME (0/1)",
    "UNFAIRNESS/NORM VIOLATION (0/1)",
    "EXPRESSION OF ANGER (0/1)",
    "CONTENTIOUS TOPIC (0/1)",
]

umbrella_columns = [
    "engagement",
    "provocation",
    "anger_outrage",
    "contentiousness",
]

# Keep the experimental design identical to Logistic Regression:
# CB1: one text column; CB2: thirteen numerical inputs; CB3: four inputs.
experiments = {
    "text": "CB1_text",
    "components": "CB2_components",
    "umbrellas": "CB3_umbrellas",
}

task_labels = {
    "binary": [0, 1],
    "multiclass": [0, 1, 2, 3],
}


# -----------------------------
# 2. Project paths
# -----------------------------

# Works when saved in src/models/ or the project root.
project_root = Path(__file__).resolve().parent
while not (project_root / "data").is_dir() and project_root != project_root.parent:
    project_root = project_root.parent


def resolve_path(file_path):
    file_path = Path(file_path).expanduser()
    return file_path if file_path.is_absolute() else project_root / file_path


# -----------------------------
# 3. Load and validate the dataset
# -----------------------------

def load_data(file_path):
    path = resolve_path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find dataset: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_data(dataframe, file_name, text_column):
    required = [
        target_column, "text_hash", text_column,
        *binary_columns, *umbrella_columns,
    ]
    missing = [column for column in required if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{file_name}: Missing columns: {missing}")

    if dataframe[required].isna().any().any():
        raise ValueError(f"{file_name}: Missing model inputs or annotations.")
    if dataframe[text_column].astype(str).str.strip().eq("").any():
        raise ValueError(f"{file_name}: Empty text values in {text_column}.")
    if not dataframe[target_column].isin([0, 1, 2, 3]).all():
        raise ValueError(f"{file_name}: Rage-bait ratings must be 0, 1, 2 or 3.")

    for column in binary_columns + umbrella_columns:
        if not dataframe[column].isin([0, 1]).all():
            raise ValueError(f"{file_name}: Expected only 0/1 values in {column}.")

    if dataframe["text_hash"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{file_name}: Missing text_hash values.")

    return dataframe


# -----------------------------
# 4. Select target labels and model inputs
# -----------------------------

def select_targets(dataframe, task_name):
    original_scores = dataframe[target_column].astype(int)
    if task_name == "binary":
        return (original_scores >= 1).astype(int)
    return original_scores


def select_inputs(dataframe, experiment_name, text_column):
    # CB1 supplies text strings directly to CatBoost's built-in text processing.
    # CB2 and CB3 supply numerical 0/1 columns; no human annotations enter CB1.
    if experiment_name == "text":
        return dataframe[[text_column]].astype(str).copy()
    if experiment_name == "components":
        return dataframe[binary_columns].astype(float).copy()
    return dataframe[umbrella_columns].astype(float).copy()


def make_pool(dataframe, targets, experiment_name, text_column):
    features = select_inputs(dataframe, experiment_name, text_column)
    text_features = [text_column] if experiment_name == "text" else None
    return Pool(data=features, label=targets, text_features=text_features)


# -----------------------------
# 5. Create the CatBoost classifier
# -----------------------------

def create_model(task_name, settings):
    # Use the same class-balancing principle as the Logistic Regression models.
    # CatBoost calculates the weights from the training part of each CV fold.
    parameters = {
        "iterations": settings["iterations"],
        "learning_rate": settings["learning_rate"],
        "depth": settings["depth"],
        "loss_function": "Logloss" if task_name == "binary" else "MultiClass",
        "random_seed": settings["seed"],
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": -1,
    }
    if settings["balance_classes"]:
        parameters["auto_class_weights"] = "Balanced"
    return CatBoostClassifier(**parameters)


# -----------------------------
# 6. Calculate evaluation metrics
# -----------------------------

def calculate_metrics(true_labels, predicted_labels, task_name):
    labels = task_labels[task_name]
    return {
        "accuracy": accuracy_score(true_labels, predicted_labels),
        "macro_f1": f1_score(
            true_labels, predicted_labels, labels=labels,
            average="macro", zero_division=0),
        "macro_precision": precision_score(
            true_labels, predicted_labels, labels=labels,
            average="macro", zero_division=0),
        "macro_recall": recall_score(
            true_labels, predicted_labels, labels=labels,
            average="macro", zero_division=0),
    }


def create_validation_folds(train_dataframe, seed):
    # Match Logistic Regression: split by original 0-3 ratings for both tasks.
    # Posts with identical text_hash stay in the same fold.
    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(
        train_dataframe,
        train_dataframe[target_column].astype(int),
        train_dataframe["text_hash"],
    ))


# -----------------------------
# 7. Save detailed prediction files
# -----------------------------

def make_prediction_table(dataframe, task_name, true_labels,
                          predicted_labels, probabilities, classes):
    identifying_columns = [
        column for column in [
            "record_id", "text", "text_clean", "source_dataset",
            "sampling_method", "text_hash",
        ] if column in dataframe.columns
    ]

    table = dataframe[identifying_columns].copy()
    table["original_ragebait_score"] = dataframe[target_column].astype(int).to_numpy()
    table["true_label"] = np.asarray(true_labels, dtype=int)
    table["predicted_label"] = np.asarray(predicted_labels, dtype=int)
    table["correct"] = (table["true_label"] == table["predicted_label"]).astype(int)
    for index, value in enumerate(classes):
        table[f"probability_{int(value)}"] = probabilities[:, index]
    return table


def save_error_summary(true_labels, predicted_labels, task_name, prefix,
                       metrics_dir):
    labels = task_labels[task_name]
    matrix = confusion_matrix(true_labels, predicted_labels, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        metrics_dir / f"{prefix}_confusion_matrix.csv")

    report = classification_report(
        true_labels, predicted_labels, labels=labels,
        output_dict=True, zero_division=0)
    (metrics_dir / f"{prefix}_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


# -----------------------------
# 8. Five-fold cross-validation (training data only)
# -----------------------------

def cross_validate_model(train_dataframe, experiment_name, task_name,
                         folds, settings, predictions_dir, metrics_dir):
    targets = select_targets(train_dataframe, task_name)
    fold_results = []
    prediction_tables = []

    for fold_number, (train_indices, validation_indices) in enumerate(folds, 1):
        fold_train = train_dataframe.iloc[train_indices]
        fold_validation = train_dataframe.iloc[validation_indices]
        fold_y_train = targets.iloc[train_indices]
        fold_y_validation = targets.iloc[validation_indices]

        model = create_model(task_name, settings)
        train_pool = make_pool(
            fold_train, fold_y_train, experiment_name, settings["text_column"])
        validation_pool = make_pool(
            fold_validation, fold_y_validation,
            experiment_name, settings["text_column"])

        # Text dictionaries and any target-aware features are learned within
        # the training fold, never using the validation posts.
        model.fit(train_pool)
        predictions = np.asarray(model.predict(validation_pool)).reshape(-1).astype(int)
        probabilities = model.predict_proba(validation_pool)

        metrics = calculate_metrics(fold_y_validation, predictions, task_name)
        fold_results.append({
            "task": task_name,
            "experiment": experiments[experiment_name],
            "fold": fold_number,
            "n_validation": len(validation_indices),
            **metrics,
        })

        detail = make_prediction_table(
            fold_validation, task_name, fold_y_validation,
            predictions, probabilities, model.classes_)
        detail["fold"] = fold_number
        detail["original_row"] = validation_indices
        prediction_tables.append(detail)

        print(f"  Fold {fold_number}/5: Macro F1 = {metrics['macro_f1']:.3f}"
              f" | Accuracy = {metrics['accuracy']:.3f}")

    prefix = f"catboost_{task_name}_{experiments[experiment_name]}"
    oof = (pd.concat(prediction_tables, ignore_index=True)
           .sort_values("original_row")
           .drop(columns="original_row")
           .reset_index(drop=True))
    if len(oof) != len(train_dataframe):
        raise RuntimeError("Out-of-fold predictions do not cover all training rows.")

    oof.to_csv(
        predictions_dir / f"{prefix}_oof_predictions.csv",
        index=False, encoding="utf-8-sig")
    save_error_summary(oof["true_label"], oof["predicted_label"],
                       task_name, prefix + "_oof", metrics_dir)
    return fold_results


# -----------------------------
# 9. Fit a final model on ALL training posts
# -----------------------------

def train_final_model(train_dataframe, experiment_name, task_name,
                      settings, model_dir, metrics_dir):
    model = create_model(task_name, settings)
    y_train = select_targets(train_dataframe, task_name)
    training_pool = make_pool(
        train_dataframe, y_train, experiment_name, settings["text_column"])
    model.fit(training_pool)

    prefix = f"catboost_{task_name}_{experiments[experiment_name]}"
    model.save_model(str(model_dir / f"{prefix}.cbm"))

    # Feature importance helps explore which HUMAN annotations matter in
    # CB2/CB3; importance is descriptive, not a causal explanation.
    if experiment_name != "text":
        feature_names = (binary_columns if experiment_name == "components"
                         else umbrella_columns)
        importance = pd.DataFrame({
            "feature": feature_names,
            "importance": model.get_feature_importance(training_pool),
        }).sort_values("importance", ascending=False)
        importance.to_csv(
            metrics_dir / f"{prefix}_feature_importance.csv", index=False)

    return model


# -----------------------------
# 10. Optional held-out test evaluation
# -----------------------------

def evaluate_on_test(model, test_dataframe, experiment_name, task_name,
                     text_column, predictions_dir, metrics_dir):
    test_targets = select_targets(test_dataframe, task_name)
    test_pool = make_pool(test_dataframe, test_targets,
                          experiment_name, text_column)
    predictions = np.asarray(model.predict(test_pool)).reshape(-1).astype(int)
    probabilities = model.predict_proba(test_pool)
    metrics = calculate_metrics(test_targets, predictions, task_name)

    prefix = f"catboost_{task_name}_{experiments[experiment_name]}"
    detail = make_prediction_table(
        test_dataframe, task_name, test_targets,
        predictions, probabilities, model.classes_)
    detail.to_csv(
        predictions_dir / f"{prefix}_test_predictions.csv",
        index=False, encoding="utf-8-sig")
    save_error_summary(test_targets, predictions, task_name,
                       prefix + "_test", metrics_dir)
    (metrics_dir / f"{prefix}_test_metrics.json").write_text(
        json.dumps({"task": task_name,
                    "experiment": experiments[experiment_name],
                    **metrics}, indent=2), encoding="utf-8")
    print(f"  HELD-OUT TEST Macro F1: {metrics['macro_f1']:.3f}")
    return {"task": task_name, "experiment": experiments[experiment_name],
            **metrics}


# -----------------------------
# 11. Run requested experiments
# -----------------------------

def run_experiments(arguments):
    train_dataframe = validate_data(
        load_data(arguments.train), "train.csv", arguments.text_column)

    metrics_dir = resolve_path(arguments.output_dir) / "metrics"
    predictions_dir = resolve_path(arguments.output_dir) / "predictions"
    model_dir = resolve_path(arguments.model_dir)
    for folder in (metrics_dir, predictions_dir, model_dir):
        folder.mkdir(parents=True, exist_ok=True)

    # Do not open test.csv unless the user explicitly requests it.
    test_dataframe = None
    if arguments.evaluate_test:
        test_dataframe = validate_data(
            load_data(arguments.test), "test.csv", arguments.text_column)
        if not set(train_dataframe["text_hash"]).isdisjoint(
                set(test_dataframe["text_hash"])):
            raise ValueError("Identical texts found in train and test files.")

    tasks_to_run = (list(task_labels) if arguments.task == "both"
                    else [arguments.task])
    experiments_to_run = (list(experiments) if arguments.experiment == "all"
                          else [arguments.experiment])
    folds = create_validation_folds(train_dataframe, arguments.seed)

    settings = {
        "seed": arguments.seed,
        "iterations": arguments.iterations,
        "learning_rate": arguments.learning_rate,
        "depth": arguments.depth,
        "balance_classes": not arguments.no_class_weighting,
        "text_column": arguments.text_column,
    }
    print(f"Training posts: {len(train_dataframe)}")
    print(f"Settings: {settings}")
    print("5-fold grouped cross-validation; test set evaluated:",
          "YES" if arguments.evaluate_test else "NO")

    for task_name in tasks_to_run:
        fold_results = []
        test_results = []
        print(f"\n{'=' * 54}\nTASK: {task_name.upper()}\n{'=' * 54}")

        for experiment_name in experiments_to_run:
            print(f"\nRunning {experiments[experiment_name]} ...")
            results = cross_validate_model(
                train_dataframe, experiment_name, task_name,
                folds, settings, predictions_dir, metrics_dir)
            fold_results.extend(results)
            scores = [row["macro_f1"] for row in results]
            print(f"  5-fold Macro F1: {np.mean(scores):.3f}"
                  f" ± {np.std(scores, ddof=1):.3f}")

            # Train final model after CV, but do not evaluate on test by default.
            model = train_final_model(
                train_dataframe, experiment_name, task_name,
                settings, model_dir, metrics_dir)
            if arguments.evaluate_test:
                test_results.append(evaluate_on_test(
                    model, test_dataframe, experiment_name, task_name,
                    arguments.text_column, predictions_dir, metrics_dir))

        fold_dataframe = pd.DataFrame(fold_results)
        fold_dataframe.to_csv(
            metrics_dir / f"catboost_{task_name}_cv_folds.csv", index=False)
        summary = fold_dataframe.groupby(["task", "experiment"], sort=False).agg(
            cv_macro_f1_mean=("macro_f1", "mean"),
            cv_macro_f1_std=("macro_f1", "std"),
            cv_accuracy_mean=("accuracy", "mean"),
            cv_macro_precision_mean=("macro_precision", "mean"),
            cv_macro_recall_mean=("macro_recall", "mean"),
        ).reset_index()
        summary.to_csv(
            metrics_dir / f"catboost_{task_name}_cv_summary.csv", index=False)
        print("\nCROSS-VALIDATION SUMMARY:")
        print(summary.round(3).to_string(index=False))

        if arguments.evaluate_test:
            pd.DataFrame(test_results).to_csv(
                metrics_dir / f"catboost_{task_name}_test_summary.csv",
                index=False)
        else:
            print("\nTest set NOT evaluated (use --evaluate-test only for final evaluation).")

    # Record settings so the results can be reproduced in the thesis.
    (metrics_dir / "catboost_run_settings.json").write_text(
        json.dumps({
            **settings,
            "tasks": tasks_to_run,
            "experiments": experiments_to_run,
            "train_file": str(resolve_path(arguments.train)),
            "test_evaluated": arguments.evaluate_test,
        }, indent=2), encoding="utf-8")


# -----------------------------
# 12. Terminal arguments
# -----------------------------

def get_arguments():
    parser = argparse.ArgumentParser(
        description="Compare native-text and human-annotation CatBoost models.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="saved_models")
    parser.add_argument("--task", choices=["binary", "multiclass", "both"],
                        default="binary")
    parser.add_argument("--experiment",
                        choices=["all", "text", "components", "umbrellas"],
                        default="all")
    parser.add_argument("--text-column", choices=["text", "text_clean"],
                        default="text_clean")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weighting", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1 or args.learning_rate <= 0 or not 1 <= args.depth <= 16:
        parser.error("Use iterations >= 1, learning rate > 0 and depth between 1 and 16.")
    return args


# -----------------------------
# 13. Run script
# -----------------------------

if __name__ == "__main__":
    run_experiments(get_arguments())


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Install the packages listed in requirements.txt and run data_prep.py first.
# Keep the filename catboost_experiments.py to avoid shadowing the CatBoost package.
#
# Cross-validation and final fitting for all three binary feature sets:
#   python src/models/catboost_experiments.py
#
# Cross-validation for both tasks and all three feature sets:
#   python src/models/catboost_experiments.py --task both
#
# Final reported comparison: both tasks, default text_clean input, class balancing,
# 400 boosting iterations, depth 5, learning rate 0.05, seed 42:
#   python src/models/catboost_experiments.py --task both --evaluate-test
#
# An optional alternative raw-text experiment uses --text-column text.
# Outputs: outputs/metrics/, outputs/predictions/, saved_models/ (.cbm files).
# CB2 and CB3 use human annotations rather than automatically predicted features.
# Preserve existing outputs before rerunning.
