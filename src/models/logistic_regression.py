# Train and evaluate Logistic Regression classifiers for perceived ragebait.
# Compare TF-IDF text features (LR1), 13 human-annotated components (LR2),
# and four umbrella variables (LR3) for binary and four-class prediction.
# Use five-fold grouped cross-validation on the development set.
# Held-out test evaluation requires --evaluate-test.

import argparse  # Allows settings to be specified through the terminal
import json  # Saves evaluation results in a readable format
from pathlib import Path  # Handles file and folder paths

import joblib  # Saves trained models for later use
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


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

# The same three feature sets are tested for both prediction tasks.
experiments = {
    "LR1_text": ["text_clean"],
    "LR2_components": binary_columns,
    "LR3_umbrellas": umbrella_columns,
}

# Multiclass: predict the exact original ragebait score (0, 1, 2 or 3).
# Binary: predict 0 = non-ragebait, 1 = ragebait (original scores 1, 2, 3).
tasks = {
    "multiclass": [0, 1, 2, 3],
    "binary": [0, 1],
}


# -----------------------------
# 2. Project paths
# -----------------------------

# Works when the script is stored in src/models/ or in the project root.
project_root = Path(__file__).resolve().parent

while not (project_root / "data").is_dir() and project_root != project_root.parent:
    project_root = project_root.parent


def resolve_path(file_path):

    file_path = Path(file_path).expanduser()
    return file_path if file_path.is_absolute() else project_root / file_path


# -----------------------------
# 3. Load and validate the training data
# -----------------------------

def load_data(file_path):

    file_path = resolve_path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path, encoding="utf-8-sig")


def validate_data(dataframe, file_name):

    required = [target_column, "text_hash", *binary_columns,
                *umbrella_columns, "text_clean"]
    missing = [column for column in required if column not in dataframe.columns]

    if missing:
        raise ValueError(f"{file_name}: Missing columns: {missing}")

    if dataframe[required].isna().any().any():
        raise ValueError(f"{file_name}: Missing values in model input columns.")

    if not dataframe[target_column].isin([0, 1, 2, 3]).all():
        raise ValueError(f"{file_name}: Ragebait scores must be 0, 1, 2 or 3.")

    for column in binary_columns + umbrella_columns:
        if not dataframe[column].isin([0, 1]).all():
            raise ValueError(f"{file_name}: Invalid 0/1 values in {column}.")

    return dataframe


# -----------------------------
# 4. Create the models and select their inputs
# -----------------------------

def create_model(experiment_name, seed):

    # All models use the same classifier and class balancing.
    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=seed)

    if experiment_name == "LR1_text":
        # TF-IDF is fitted inside each training fold to avoid data leakage.
        return Pipeline([
            ("tfidf", TfidfVectorizer(min_df=2, sublinear_tf=True)),
            ("classifier", classifier),
        ])

    # LR2 and LR3 receive numerical annotation values, not text.
    return classifier


def select_inputs(dataframe, experiment_name):

    columns = experiments[experiment_name]

    if experiment_name == "LR1_text":
        return dataframe["text_clean"].astype(str)

    return dataframe[columns].astype(float)


def select_targets(dataframe, task_name):

    original_scores = dataframe[target_column].astype(int)

    if task_name == "binary":
        # Original 0 stays 0; original 1, 2 and 3 become 1.
        return (original_scores >= 1).astype(int)

    return original_scores


# -----------------------------
# 5. Calculate evaluation metrics
# -----------------------------

def calculate_metrics(true_labels, predicted_labels, task_name):

    labels = tasks[task_name]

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


# -----------------------------
# 6. Five-fold cross-validation
# -----------------------------

def create_validation_folds(train_dataframe, seed):

    # Create folds using the original 0-3 labels for both tasks.
    # This means every experiment is validated on exactly the same posts.
    original_targets = train_dataframe[target_column].astype(int)
    groups = train_dataframe["text_hash"]

    folds = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed)

    return list(folds.split(train_dataframe, original_targets, groups))


def cross_validate_model(experiment_name, task_name,
                         train_dataframe, validation_folds, seed):

    inputs = select_inputs(train_dataframe, experiment_name)
    targets = select_targets(train_dataframe, task_name)
    results = []

    for fold_number, (train_indices, validation_indices) in enumerate(
            validation_folds, start=1):

        model = create_model(experiment_name, seed)
        model.fit(inputs.iloc[train_indices], targets.iloc[train_indices])
        predictions = model.predict(inputs.iloc[validation_indices])

        metrics = calculate_metrics(
            targets.iloc[validation_indices], predictions, task_name)

        results.append({
            "task": task_name,
            "experiment": experiment_name,
            "fold": fold_number,
            "n_validation": len(validation_indices),
            **metrics,
        })

    return results


# -----------------------------
# 7. Train and save the final models
# -----------------------------

def model_name(experiment_name, task_name):

    # Keep original multiclass filenames and give binary models a suffix.
    if task_name == "multiclass":
        return experiment_name

    return f"{experiment_name}_binary"


def train_final_model(experiment_name, task_name,
                      train_dataframe, seed, model_dir):

    model = create_model(experiment_name, seed)
    inputs = select_inputs(train_dataframe, experiment_name)
    targets = select_targets(train_dataframe, task_name)

    # Fit on all training posts after cross-validation.
    model.fit(inputs, targets)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = model_dir / f"{model_name(experiment_name, task_name)}.joblib"
    joblib.dump(model, model_file)

    return model


# -----------------------------
# 8. Evaluate the held-out test set (optional)
# -----------------------------

def evaluate_test(experiment_name, task_name, model, test_dataframe,
                  metrics_dir, predictions_dir, figures_dir):

    inputs = select_inputs(test_dataframe, experiment_name)
    targets = select_targets(test_dataframe, task_name)
    predictions = model.predict(inputs)
    probabilities = model.predict_proba(inputs)
    labels = tasks[task_name]
    name = model_name(experiment_name, task_name)

    # Save overall metrics and detailed results for each class.
    metrics = calculate_metrics(targets, predictions, task_name)
    report = classification_report(
        targets, predictions, labels=labels,
        output_dict=True, zero_division=0)

    result = {"task": task_name, "experiment": experiment_name,
              **metrics, "classification_report": report}

    (metrics_dir / f"{name}_test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")

    # Save individual predictions for subsequent error analysis.
    identifying_columns = [
        column for column in ["record_id", "text", "source_dataset",
                              "sampling_method", "text_hash"]
        if column in test_dataframe.columns
    ]
    prediction_dataframe = test_dataframe[identifying_columns].copy()
    prediction_dataframe["original_ragebait_score"] = (
        test_dataframe[target_column].astype(int).to_numpy())
    prediction_dataframe["true_label"] = targets.to_numpy()
    prediction_dataframe["predicted_label"] = predictions

    for index, label in enumerate(model.classes_):
        prediction_dataframe[f"probability_{int(label)}"] = probabilities[:, index]

    prediction_dataframe.to_csv(
        predictions_dir / f"{name}_test_predictions.csv",
        index=False, encoding="utf-8-sig")

    # Save the confusion matrix as both CSV and PNG.
    matrix = confusion_matrix(targets, predictions, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        metrics_dir / f"{name}_confusion_matrix.csv")

    display = ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(cmap="Blues", colorbar=False)
    plt.title(name)
    plt.tight_layout()
    plt.savefig(figures_dir / f"{name}_confusion_matrix.png", dpi=160)
    plt.close()

    return {"task": task_name, "experiment": experiment_name, **metrics}


# -----------------------------
# 9. Run the experiments
# -----------------------------

def run_experiments(train_file, test_file, output_dir,
                    model_dir, seed, evaluate_test_set):

    train_dataframe = validate_data(load_data(train_file), "train.csv")
    output_dir = resolve_path(output_dir)
    model_dir = resolve_path(model_dir)

    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    figures_dir = output_dir / "figures"

    for folder in [metrics_dir, predictions_dir, figures_dir, model_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # The test set is not opened unless final evaluation is requested.
    test_dataframe = None
    if evaluate_test_set:
        test_dataframe = validate_data(load_data(test_file), "test.csv")
        if not set(train_dataframe["text_hash"]).isdisjoint(
                set(test_dataframe["text_hash"])):
            raise ValueError("Identical posts found in both training and test data.")

    # Reuse the same five folds for all six configurations.
    validation_folds = create_validation_folds(train_dataframe, seed)

    fold_results = []
    test_results = []

    for task_name in tasks:
        print(f"\n{'=' * 48}")
        if task_name == "multiclass":
            print("MULTICLASS: predict exact ragebait score (0, 1, 2, 3)")
        else:
            print("BINARY: 0 = non-ragebait, 1 = ragebait (original 1-3)")
        print(f"{'=' * 48}")

        for experiment_name in experiments:
            print(f"\nRunning {experiment_name} ({task_name})...")

            results = cross_validate_model(
                experiment_name, task_name, train_dataframe,
                validation_folds, seed)
            fold_results.extend(results)

            average_f1 = np.mean([result["macro_f1"] for result in results])
            std_f1 = np.std([result["macro_f1"] for result in results], ddof=1)
            print(f"5-fold CV Macro F1: {average_f1:.3f} ± {std_f1:.3f}")

            model = train_final_model(
                experiment_name, task_name, train_dataframe, seed, model_dir)

            if evaluate_test_set:
                result = evaluate_test(
                    experiment_name, task_name, model, test_dataframe,
                    metrics_dir, predictions_dir, figures_dir)
                test_results.append(result)
                print(f"Final test Macro F1: {result['macro_f1']:.3f}")

    # Save fold results and a summary for the six configurations.
    cv_dataframe = pd.DataFrame(fold_results)
    cv_dataframe.to_csv(
        metrics_dir / "logistic_regression_cv_folds.csv", index=False)

    summary = cv_dataframe.groupby(["task", "experiment"], sort=False).agg(
        cv_macro_f1_mean=("macro_f1", "mean"),
        cv_macro_f1_std=("macro_f1", "std"),
        cv_accuracy_mean=("accuracy", "mean"),
        cv_macro_precision_mean=("macro_precision", "mean"),
        cv_macro_recall_mean=("macro_recall", "mean"),
    ).reset_index()
    summary.to_csv(
        metrics_dir / "logistic_regression_cv_summary.csv", index=False)

    print("\nCross-validation summary:")
    print(summary.round(3).to_string(index=False))

    if evaluate_test_set:
        pd.DataFrame(test_results).to_csv(
            metrics_dir / "logistic_regression_test_summary.csv", index=False)
        print("\nFinal test evaluation saved to outputs/.")
    else:
        print("\nTest set NOT evaluated. Use --evaluate-test when ready.")


# -----------------------------
# 10. Terminal arguments
# -----------------------------

def get_arguments():

    parser = argparse.ArgumentParser(
        description="Train Logistic Regression models for multiclass and binary ragebait detection.")

    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="saved_models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate the untouched test set after model choices are finalized.")

    return parser.parse_args()


# -----------------------------
# 11. Run script
# -----------------------------

if __name__ == "__main__":

    arguments = get_arguments()

    run_experiments(
        train_file=arguments.train,
        test_file=arguments.test,
        output_dir=arguments.output_dir,
        model_dir=arguments.model_dir,
        seed=arguments.seed,
        evaluate_test_set=arguments.evaluate_test)


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Install the packages listed in requirements.txt and run data_prep.py first.
#
# Five-fold cross-validation and final development-set fitting for LR1-LR3:
#   python src/models/logistic_regression.py
#
# Final held-out evaluation (both binary and four-class tasks):
#   python src/models/logistic_regression.py --evaluate-test
#
# Outputs: outputs/metrics/, outputs/predictions/, outputs/figures/.
# The models are stored in saved_models/ as .joblib files. Binary model
# filenames end in _binary; multiclass filenames retain the experiment name.
# CV summaries: logistic_regression_cv_summary.csv and
# logistic_regression_cv_folds.csv. Preserve existing outputs before rerunning.
#
# Binary classification maps scores 1-3 to 1; four-class retains scores 0-3.
# LR2 and LR3 use human annotations at prediction time, not raw text.
