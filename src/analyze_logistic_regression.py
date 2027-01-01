# Analyse Logistic Regression predictions on the development dataset.
# Generate out-of-fold predictions for LR1, LR2 and LR3 using the same
# five validation folds and model settings as logistic_regression.py.
# Examine GTA 6 posts, model disagreements, errors and annotated components.
# The held-out test set is not used by this script.

import argparse  # Allows file paths and the random seed to be given in the terminal
from pathlib import Path  # Handles file and folder paths

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xlsxwriter  # Creates a formatted Excel workbook
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

from models import logistic_regression as lr  # Reuses the original model settings


# -----------------------------
# 1. Project paths and columns
# -----------------------------

project_root = Path(__file__).resolve().parent

while not (project_root / "data").is_dir() and project_root != project_root.parent:
    project_root = project_root.parent


def resolve_path(file_path):

    file_path = Path(file_path).expanduser()
    return file_path if file_path.is_absolute() else project_root / file_path


# Recognises common spellings. It does not identify matched counterfactual pairs.
gta6_pattern = r"\b(?:GTA\s*[-:]?\s*(?:6|VI)|Grand\s+Theft\s+Auto\s*(?:6|VI))\b"

# The first columns appear at the left of all detailed Excel sheets.
identification_columns = [
    "record_id", "item_id", "text", "source_dataset",
    "sampling_method", "original_score", "true_binary", "fold",
]


# -----------------------------
# 2. Load the training dataset
# -----------------------------

def load_training_data(train_file):

    dataframe = lr.validate_data(
        lr.load_data(resolve_path(train_file)), "train.csv")

    # Reset the index so out-of-fold predictions align to the correct rows.
    return dataframe.reset_index(drop=True)


# -----------------------------
# 3. Create out-of-fold predictions
# -----------------------------

def create_oof_predictions(dataframe, seed):

    # Reuse the folds defined in the Logistic Regression script.
    folds = lr.create_validation_folds(dataframe, seed)
    results = dataframe.copy()
    results["original_score"] = dataframe[lr.target_column].astype(int)
    results["true_binary"] = (results["original_score"] >= 1).astype(int)
    results["fold"] = 0
    results["gta6_mention"] = (
        dataframe["text"].astype(str).str.contains(
            gta6_pattern, case=False, regex=True, na=False)
        if "text" in dataframe.columns
        else dataframe["text_clean"].astype(str).str.contains(
            gta6_pattern, case=False, regex=True, na=False)
    )

    for fold_number, (_, validation_indices) in enumerate(folds, start=1):
        results.loc[validation_indices, "fold"] = fold_number

    fold_rows = []

    for task_name in lr.tasks:
        targets = lr.select_targets(dataframe, task_name)

        for experiment_name in lr.experiments:
            print(f"  {task_name} / {experiment_name}")
            inputs = lr.select_inputs(dataframe, experiment_name)
            predictions = np.full(len(dataframe), -1, dtype=int)
            confidence = np.full(len(dataframe), np.nan, dtype=float)
            probability_ragebait = np.full(len(dataframe), np.nan, dtype=float)

            for fold_number, (train_indices, validation_indices) in enumerate(
                    folds, start=1):

                # Fit a new model excluding the observations in this validation fold.
                model = lr.create_model(experiment_name, seed)
                model.fit(inputs.iloc[train_indices], targets.iloc[train_indices])
                fold_predictions = model.predict(inputs.iloc[validation_indices])
                fold_probabilities = model.predict_proba(
                    inputs.iloc[validation_indices])

                predictions[validation_indices] = fold_predictions
                confidence[validation_indices] = fold_probabilities.max(axis=1)

                if task_name == "binary":
                    positive_index = list(model.classes_).index(1)
                    probability_ragebait[validation_indices] = (
                        fold_probabilities[:, positive_index])

                metrics = lr.calculate_metrics(
                    targets.iloc[validation_indices], fold_predictions, task_name)
                fold_rows.append({
                    "task": task_name,
                    "experiment": experiment_name,
                    "fold": fold_number,
                    "n_validation": len(validation_indices),
                    **metrics,
                })

            if (predictions == -1).any():
                raise ValueError("Some posts did not receive an out-of-fold prediction.")

            prefix = f"{task_name}_{experiment_name}"
            results[f"{prefix}_pred"] = predictions
            results[f"{prefix}_correct"] = (
                predictions == targets.to_numpy()).astype(int)
            results[f"{prefix}_confidence"] = confidence.round(4)

            if task_name == "binary":
                results[f"{prefix}_prob_ragebait"] = (
                    probability_ragebait.round(4))

    return results, pd.DataFrame(fold_rows)


# -----------------------------
# 4. Summarise model performance
# -----------------------------

def create_performance_tables(predictions, fold_results):

    summary_rows = []
    class_rows = []
    matrix_rows = []

    for task_name, labels in lr.tasks.items():
        true_labels = (predictions["true_binary"] if task_name == "binary"
                       else predictions["original_score"])

        for experiment_name in lr.experiments:
            name = f"{task_name}_{experiment_name}"
            predicted_labels = predictions[f"{name}_pred"]
            matching_folds = fold_results.loc[
                (fold_results["task"] == task_name) &
                (fold_results["experiment"] == experiment_name)]

            summary_rows.append({
                "task": task_name,
                "experiment": experiment_name,
                "n_posts": len(predictions),
                "cv_macro_f1_mean": matching_folds["macro_f1"].mean(),
                "cv_macro_f1_std": matching_folds["macro_f1"].std(),
                "pooled_oof_macro_f1": f1_score(
                    true_labels, predicted_labels,
                    labels=labels, average="macro", zero_division=0),
                "pooled_oof_accuracy": accuracy_score(
                    true_labels, predicted_labels),
                "n_errors": int((true_labels != predicted_labels).sum()),
            })

            report = classification_report(
                true_labels, predicted_labels, labels=labels,
                output_dict=True, zero_division=0)

            for label in labels:
                metrics = report[str(label)]
                class_rows.append({
                    "task": task_name,
                    "experiment": experiment_name,
                    "class": label,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1-score"],
                    "support": int(metrics["support"]),
                })

            matrix = confusion_matrix(
                true_labels, predicted_labels, labels=labels)

            for actual_index, actual in enumerate(labels):
                for predicted_index, predicted in enumerate(labels):
                    matrix_rows.append({
                        "task": task_name,
                        "experiment": experiment_name,
                        "actual": actual,
                        "predicted": predicted,
                        "posts": int(matrix[actual_index, predicted_index]),
                    })

    return (pd.DataFrame(summary_rows), pd.DataFrame(class_rows),
            pd.DataFrame(matrix_rows))


# -----------------------------
# 5. Classify errors and model disagreements
# -----------------------------

def create_error_tables(predictions):

    false_positives = []
    false_negatives = []
    multiclass_errors = []
    disagreements = []
    all_wrong = []

    for task_name in lr.tasks:
        true_column = ("true_binary" if task_name == "binary"
                       else "original_score")
        prediction_columns = [
            f"{task_name}_{experiment_name}_pred"
            for experiment_name in lr.experiments]
        correctness_columns = [
            f"{task_name}_{experiment_name}_correct"
            for experiment_name in lr.experiments]

        # Posts on which the three classifiers do not all agree.
        disagreement_mask = predictions[prediction_columns].nunique(axis=1) > 1
        disagreement_rows = predictions.loc[disagreement_mask].copy()
        disagreement_rows.insert(0, "task", task_name)
        disagreements.append(disagreement_rows)

        # Posts misclassified by all three classifiers on the same task.
        wrong_mask = (predictions[correctness_columns] == 0).all(axis=1)
        wrong_rows = predictions.loc[wrong_mask].copy()
        wrong_rows.insert(0, "task", task_name)
        all_wrong.append(wrong_rows)

        for experiment_name in lr.experiments:
            name = f"{task_name}_{experiment_name}"
            predicted_column = f"{name}_pred"
            incorrect = predictions[true_column] != predictions[predicted_column]
            rows = predictions.loc[incorrect].copy()
            rows.insert(0, "experiment", experiment_name)
            rows.insert(0, "task", task_name)
            rows.insert(2, "predicted_value", rows[predicted_column].to_numpy())

            if task_name == "multiclass":
                rows.insert(3, "absolute_error", (
                    rows[true_column] - rows[predicted_column]).abs())
                multiclass_errors.append(rows)
            else:
                false_positives.append(rows.loc[
                    (rows[true_column] == 0) &
                    (rows[predicted_column] == 1)].copy())
                false_negatives.append(rows.loc[
                    (rows[true_column] == 1) &
                    (rows[predicted_column] == 0)].copy())

    def combine(tables, columns):
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=columns)

    return {
        "False Positives": combine(false_positives, ["task", "experiment"]),
        "False Negatives": combine(false_negatives, ["task", "experiment"]),
        "Multiclass Errors": combine(multiclass_errors, ["task", "experiment"]),
        "Disagreements": combine(disagreements, ["task"]),
        "All Three Wrong": combine(all_wrong, ["task"]),
    }


def create_qualitative_review(predictions, seed):

    # Select a reproducible, deliberately varied set of cases for close reading.
    # Cases are selected only from out-of-fold training predictions.
    actual = predictions["true_binary"]
    lr1 = predictions["binary_LR1_text_pred"]
    lr2 = predictions["binary_LR2_components_pred"]
    lr3 = predictions["binary_LR3_umbrellas_pred"]

    all_wrong = (lr1 != actual) & (lr2 != actual) & (lr3 != actual)
    selection_groups = [
        ("LR1 false positive", (actual == 0) & (lr1 == 1)),
        ("LR1 false negative", (actual == 1) & (lr1 == 0)),
        ("LR1 wrong, LR2 correct", (lr1 != actual) & (lr2 == actual)),
        ("All three wrong (binary)", all_wrong),
        ("GTA 6: not rage bait", predictions["gta6_mention"] & (actual == 0)),
        ("GTA 6: rage bait", predictions["gta6_mention"] & (actual == 1)),
    ]

    already_selected = set()
    sampled = []

    for group_number, (reason, mask) in enumerate(selection_groups):
        candidates = predictions.loc[mask & ~predictions.index.isin(already_selected)]
        if candidates.empty:
            continue
        examples = candidates.sample(
            n=min(5, len(candidates)), random_state=seed + group_number)
        already_selected.update(examples.index)
        examples = examples.copy()
        examples.insert(0, "selection_reason", reason)
        sampled.append(examples)

    if sampled:
        review = pd.concat(sampled, ignore_index=True)
        columns = ["selection_reason", "record_id", "text", "source_dataset",
                   "sampling_method", "original_score", "true_binary",
                   "binary_LR1_text_pred", "binary_LR2_components_pred",
                   "binary_LR3_umbrellas_pred", "gta6_mention"]
        columns = [col for col in columns if col in review.columns]
        review = review[columns].copy()
    else:
        review = pd.DataFrame(columns=["selection_reason", "record_id", "text"])

    # Leave these columns blank for the researcher's own qualitative coding.
    review["observed_theme (fill in)"] = ""
    review["possible_explanation (fill in)"] = ""
    review["research_notes (fill in)"] = ""
    return review


# -----------------------------
# 6. Analyse GTA 6 posts
# -----------------------------

def analyse_gta6(predictions):

    gta_posts = predictions.loc[predictions["gta6_mention"]].copy()
    summary_rows = []

    # This includes all recognised GTA 6 posts, not assumed 30/30 pairs.
    for experiment_name in lr.experiments:
        predicted_column = f"binary_{experiment_name}_pred"
        for original_label, group in [(0, gta_posts[gta_posts["true_binary"] == 0]),
                                      (1, gta_posts[gta_posts["true_binary"] == 1])]:
            n_posts = len(group)
            n_correct = int((group[predicted_column] == original_label).sum())
            summary_rows.append({
                "experiment": experiment_name,
                "actual_binary": original_label,
                "n_posts": n_posts,
                "n_correct": n_correct,
                "n_wrong": n_posts - n_correct,
                "correct_rate": n_correct / n_posts if n_posts else np.nan,
            })

    return gta_posts, pd.DataFrame(summary_rows)


# -----------------------------
# 7. Analyse individual components and intensity
# -----------------------------

def analyse_components(predictions):

    rows = []

    for experiment_name in lr.experiments:
        predicted_column = f"binary_{experiment_name}_pred"
        incorrect = predictions[predicted_column] != predictions["true_binary"]

        for component in lr.binary_columns:
            for value in [0, 1]:
                mask = predictions[component] == value
                n_posts = int(mask.sum())
                n_errors = int((incorrect & mask).sum())
                rows.append({
                    "experiment": experiment_name,
                    "component": component,
                    "component_value": value,
                    "n_posts": n_posts,
                    "n_errors": n_errors,
                    "error_rate": n_errors / n_posts if n_posts else np.nan,
                    "ragebait_share": (
                        predictions.loc[mask, "true_binary"].mean()
                        if n_posts else np.nan),
                })

    return pd.DataFrame(rows)


def analyse_intensity(predictions):

    rows = []

    for experiment_name in lr.experiments:
        predicted_column = f"binary_{experiment_name}_pred"

        for original_score in [0, 1, 2, 3]:
            group = predictions.loc[
                predictions["original_score"] == original_score]
            n_posts = len(group)
            n_correct = int((
                group[predicted_column] == group["true_binary"]).sum())
            rows.append({
                "experiment": experiment_name,
                "original_score": original_score,
                "n_posts": n_posts,
                "n_correct": n_correct,
                "n_wrong": n_posts - n_correct,
                "correct_rate": n_correct / n_posts if n_posts else np.nan,
            })

    return pd.DataFrame(rows)


# -----------------------------
# 8. Calculate component coefficients
# -----------------------------

def calculate_coefficients(train_dataframe, seed):

    # These coefficients indicate associations, not causal effects.
    rows = []

    for experiment_name in ["LR2_components", "LR3_umbrellas"]:
        model = lr.create_model(experiment_name, seed)
        inputs = lr.select_inputs(train_dataframe, experiment_name)
        targets = lr.select_targets(train_dataframe, "binary")
        model.fit(inputs, targets)

        for feature, coefficient in zip(lr.experiments[experiment_name],
                                        model.coef_[0]):
            rows.append({
                "experiment": experiment_name,
                "component": feature,
                "coefficient": float(coefficient),
                "odds_ratio": float(np.exp(coefficient)),
            })

    return pd.DataFrame(rows)


# -----------------------------
# 9. Save confusion matrix figures
# -----------------------------

def save_confusion_figures(predictions, figures_dir):

    figures_dir.mkdir(parents=True, exist_ok=True)

    for task_name, labels in lr.tasks.items():
        actual = predictions["true_binary"] if task_name == "binary" else predictions["original_score"]

        for experiment_name in lr.experiments:
            name = f"{task_name}_{experiment_name}"
            matrix = confusion_matrix(
                actual, predictions[f"{name}_pred"], labels=labels)
            display = ConfusionMatrixDisplay(matrix, display_labels=labels)
            display.plot(cmap="Blues", colorbar=False)
            plt.title(f"Out-of-fold: {name}")
            plt.tight_layout()
            plt.savefig(figures_dir / f"{name}_oof_confusion.png", dpi=160)
            plt.close()


# -----------------------------
# 10. Create a readable Excel workbook
# -----------------------------

def save_excel_workbook(sheets, output_file):

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Prevent social media text beginning with '=' from becoming a formula.
    workbook = xlsxwriter.Workbook(
        str(output_file), {"strings_to_formulas": False,
                           "strings_to_urls": False, "nan_inf_to_errors": True})
    header_style = workbook.add_format({
        "bold": True, "font_color": "white", "bg_color": "#233951",
        "text_wrap": True, "valign": "vcenter"})
    numeric_style = workbook.add_format({"num_format": "0.000"})

    for sheet_name, dataframe in sheets.items():
        worksheet = workbook.add_worksheet(sheet_name[:31])
        worksheet.freeze_panes(1, 2 if sheet_name in ["All Predictions", "GTA6 Posts"] else 0)
        worksheet.set_row(0, 34)
        worksheet.set_default_row(18)

        # Keep the column layout consistent and readable in Excel.
        for index, column in enumerate(dataframe.columns):
            worksheet.write(0, index, str(column), header_style)
            column_width = 18
            if column in ["text", "text_clean"]:
                column_width = 75
            elif column in lr.binary_columns:
                column_width = 20
            elif column in ["component", "source_dataset", "sampling_method"]:
                column_width = 27
            elif column == "record_id":
                column_width = 23
            elif len(str(column)) > 24:
                column_width = 23
            worksheet.set_column(index, index, column_width)

        for row_index, row in enumerate(dataframe.itertuples(index=False, name=None), start=1):
            for column_index, value in enumerate(row):
                if pd.isna(value):
                    continue
                if isinstance(value, (np.bool_, bool)):
                    value = int(value)
                elif isinstance(value, np.integer):
                    value = int(value)
                elif isinstance(value, np.floating):
                    value = float(value)
                if isinstance(value, float):
                    worksheet.write_number(row_index, column_index, value, numeric_style)
                else:
                    worksheet.write(row_index, column_index, value)

        if len(dataframe.columns):
            worksheet.autofilter(0, 0, len(dataframe), len(dataframe.columns) - 1)

    workbook.close()


# -----------------------------
# 11. Run the full analysis
# -----------------------------

def run_analysis(train_file, output_dir, seed):

    print("Loading train.csv (test.csv will NOT be opened)...")
    train_dataframe = load_training_data(train_file)
    print(f"Analysing {len(train_dataframe)} training posts using five-fold cross-validation.")

    print("\nGenerating out-of-fold predictions...")
    predictions, fold_results = create_oof_predictions(train_dataframe, seed)
    summary, class_metrics, matrices = create_performance_tables(
        predictions, fold_results)
    errors = create_error_tables(predictions)
    qualitative_review = create_qualitative_review(predictions, seed)
    gta_posts, gta_summary = analyse_gta6(predictions)
    component_errors = analyse_components(predictions)
    intensity = analyse_intensity(predictions)
    coefficients = calculate_coefficients(train_dataframe, seed)

    guide = pd.DataFrame([
        ["Data used", "Only data/processed/train.csv. test.csv is never opened."],
        ["Predictions", "Out-of-fold: each prediction comes from a model NOT trained on that post."],
        ["Folds", "Uses the exact five folds and model settings from logistic_regression.py."],
        ["Binary labels", "Original score 0 -> 0; original scores 1, 2, 3 -> 1."],
        ["Summary", "CV mean/std are fold averages. Pooled OOF metrics aggregate all predictions and can differ slightly."],
        ["GTA 6", "Only text mentions matching GTA 6, GTA VI or Grand Theft Auto 6/VI; pair membership is unknown."],
        ["False positives", "Binary models predict 1, but the human label is 0."],
        ["False negatives", "Binary models predict 0, but the human label is 1."],
        ["Disagreements", "Posts where LR1, LR2 and LR3 predict different values, separately per task."],
        ["All three wrong", "All three models are incorrect on the same post, separately per task."],
        ["Intensity", "For binary predictions, share correctly classified within each ORIGINAL score 0, 1, 2, 3."],
        ["Qualitative Review", "Up to five examples per predefined case category; fill in your own observations. Not a representative random sample."],
        ["Component errors", "Error rate with/without each component; descriptive associations, not causal effects."],
        ["Coefficients", "Binary LR2/LR3 weights learned from all train.csv; correlated components affect interpretation."],
        ["Important limitation", "LR2/LR3 use HUMAN annotations. They do NOT automate identification of components."],
        ["Methodology", "These are training-set cross-validation findings, not an independent final test evaluation."],
    ], columns=["Topic", "Explanation"])

    sheets = {
        "Guide": guide,
        "Summary": summary,
        "All Predictions": predictions,
        "Qualitative Review": qualitative_review,
        "GTA6 Posts": gta_posts,
        "GTA6 Summary": gta_summary,
        "False Positives": errors["False Positives"],
        "False Negatives": errors["False Negatives"],
        "Disagreements": errors["Disagreements"],
        "All Three Wrong": errors["All Three Wrong"],
        "Multiclass Errors": errors["Multiclass Errors"],
        "Component Errors": component_errors,
        "Intensity": intensity,
        "Per Class Metrics": class_metrics,
        "Confusion Matrices": matrices,
        "Coefficients": coefficients,
        "CV Fold Results": fold_results,
    }

    output_dir = resolve_path(output_dir)
    workbook_file = output_dir / "logistic_regression_analysis.xlsx"
    save_excel_workbook(sheets, workbook_file)

    # Keep a CSV copy of the predictions for future comparisons with other models.
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "logistic_regression_oof_predictions.csv",
                       index=False, encoding="utf-8-sig")

    save_confusion_figures(
        predictions, output_dir.parent / "figures" / "logistic_regression_analysis")

    print("\nAnalysis complete!")
    print(f"Excel workbook: {workbook_file}")
    print(f"GTA 6 posts detected by text: {len(gta_posts)}")
    print("\nPooled out-of-fold performance:")
    print(summary[["task", "experiment", "pooled_oof_macro_f1",
                   "pooled_oof_accuracy"]].round(3).to_string(index=False))
    print("\nThe held-out test.csv was NOT used.")


# -----------------------------
# 12. Terminal arguments
# -----------------------------

def get_arguments():

    parser = argparse.ArgumentParser(
        description="Qualitative error analysis of Logistic Regression predictions.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--output-dir", default="outputs/analysis")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# -----------------------------
# 13. Run script
# -----------------------------

if __name__ == "__main__":

    arguments = get_arguments()
    run_analysis(
        train_file=arguments.train,
        output_dir=arguments.output_dir,
        seed=arguments.seed)


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Install the packages listed in requirements.txt and run data_prep.py first.
# Keep this script in src/, with logistic_regression.py in src/models/.
#
# Recreate the development-set out-of-fold predictions and workbook:
#   python src/analyze_logistic_regression.py
#
# Optional: specify a different training file or output directory.
#   python src/analyze_logistic_regression.py --train data/processed/train.csv
#   python src/analyze_logistic_regression.py --output-dir outputs/analysis_new
#
# Outputs: outputs/analysis/logistic_regression_analysis.xlsx,
# outputs/analysis/logistic_regression_oof_predictions.csv, and confusion
# matrix figures under outputs/figures/logistic_regression_analysis/.
# The workbook supports qualitative review, GTA 6 analysis and error comparison.
# This script fits 30 CV models and two coefficient models; it never reads test.csv.
# Preserve your workbook and notes before regenerating it.
