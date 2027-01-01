# Fine-tune and evaluate DistilBERT for perceived ragebait classification.
# Direct experiments predict binary or four-class ratings from normalized text.
# An optional experiment predicts all 13 binary annotation components.
# Use the common five-fold grouped cross-validation design; held-out test
# evaluation requires --evaluate-test. Class weighting is optional.

import argparse  # Allows settings to be supplied in the terminal
import json  # Saves model settings and evaluation results
from pathlib import Path  # Handles file and folder paths

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, Subset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)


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

# These short names appear in prediction files.
component_names = [
    "audience_address", "call_to_action", "insults", "mockery",
    "inflammatory_language", "denigration", "exaggeration",
    "deliberate_error", "harm", "blame", "unfairness",
    "expression_of_anger", "contentious_topic",
]

# BINARY: 0 = not ragebait, 1 = original scores 1-3.
# MULTICLASS: predict the exact original score 0, 1, 2 or 3.
# COMPONENTS: predict 13 separate binary component labels from text.
valid_tasks = ["binary", "multiclass", "components"]


# -----------------------------
# 2. Project paths
# -----------------------------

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

    file_path = resolve_path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path, encoding="utf-8-sig")


def validate_data(dataframe, file_name):

    required = [target_column, "text", "text_clean", "text_hash", *binary_columns]
    missing = [column for column in required if column not in dataframe.columns]

    if missing:
        raise ValueError(f"{file_name}: Missing columns: {missing}")

    if dataframe[required].isna().any().any():
        raise ValueError(f"{file_name}: Missing text or annotation values.")

    if dataframe["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{file_name}: Empty post text found.")

    if not dataframe[target_column].isin([0, 1, 2, 3]).all():
        raise ValueError(f"{file_name}: Ragebait scores must be 0-3.")

    for column in binary_columns:
        if not dataframe[column].isin([0, 1]).all():
            raise ValueError(f"{file_name}: Invalid 0/1 values in {column}.")

    return dataframe.reset_index(drop=True)


# -----------------------------
# 4. Select prediction targets
# -----------------------------

def select_targets(dataframe, task_name):

    if task_name == "binary":
        return (dataframe[target_column].to_numpy(dtype=int) >= 1).astype(int)

    if task_name == "multiclass":
        return dataframe[target_column].to_numpy(dtype=int)

    # For multi-label component prediction, each post has 13 target values.
    return dataframe[binary_columns].to_numpy(dtype=np.float32)


# -----------------------------
# 5. Tokenize the posts and create a PyTorch dataset
# -----------------------------

class PostDataset(Dataset):

    def __init__(self, tokenized_posts, labels, task_name):

        self.tokenized_posts = tokenized_posts
        self.labels = labels
        self.task_name = task_name

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: values[index]
            for key, values in self.tokenized_posts.items()
        }

        if self.task_name == "components":
            item["labels"] = self.labels[index].astype(np.float32).tolist()
        else:
            item["labels"] = int(self.labels[index])

        return item


def prepare_tokenized_dataset(dataframe, tokenizer, task_name, max_length):

    # Use the same normalized text as LR1 to keep input preparation comparable.
    # Punctuation is retained; the selected uncased model ignores capitalization.
    texts = dataframe["text_clean"].astype(str).tolist()
    tokenized = tokenizer(texts, truncation=True, max_length=max_length)
    labels = select_targets(dataframe, task_name)

    return PostDataset(tokenized, labels, task_name)


# -----------------------------
# 6. Create the DistilBERT classifier
# -----------------------------

def create_model(model_checkpoint, task_name, seed):

    set_seed(seed)
    number_of_labels = 13 if task_name == "components" else (2 if task_name == "binary" else 4)

    model_arguments = {
        "num_labels": number_of_labels,
        "ignore_mismatched_sizes": True,
    }

    if task_name == "components":
        # Use independent sigmoid predictions for the 13 component labels.
        model_arguments["problem_type"] = "multi_label_classification"

    return AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint, **model_arguments)


def create_training_arguments(folder, seed, epochs, batch_size, learning_rate):

    return TrainingArguments(
        output_dir=str(folder),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_strategy="no",
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,  # More reliable on Windows
        seed=seed,
        data_seed=seed,
    )


# -----------------------------
# 7. Optional class weighting for imbalanced target categories
# -----------------------------

def calculate_class_weights(training_labels, task_name):

    # Compute class weights from the current training subset only.
    # Never use a validation fold or the final test set to calculate weights.
    number_of_classes = 2 if task_name == "binary" else 4
    classes = np.arange(number_of_classes)
    observed_classes = np.unique(training_labels)

    if not np.array_equal(observed_classes, classes):
        raise ValueError(
            f"Cannot calculate balanced weights for {task_name}: "
            f"the current training fold contains classes {observed_classes.tolist()}, "
            f"but classes {classes.tolist()} are required."
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.asarray(training_labels, dtype=int),
    )
    return weights.astype(np.float32)


class ClassWeightedTrainer(Trainer):

    def __init__(self, *args, class_weights, **kwargs):

        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        # The custom loss uses the mean within each batch.
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):

        labels = inputs["labels"]
        model_inputs = {key: value for key, value in inputs.items()
                        if key != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits

        # Use weighted cross-entropy to make mistakes on rare classes
        # count more strongly than mistakes on the frequent classes.
        loss = torch.nn.functional.cross_entropy(
            logits.float(),
            labels.long(),
            weight=self.class_weights.to(logits.device),
        )

        return (loss, outputs) if return_outputs else loss


def create_trainer(model, arguments, dataset, collator, tokenizer,
                   task_name, class_weighted, training_labels):

    trainer_arguments = {
        "model": model,
        "args": arguments,
        "train_dataset": dataset,
        "data_collator": collator,
        "processing_class": tokenizer,
    }

    if not class_weighted:
        return Trainer(**trainer_arguments)

    if task_name == "components":
        raise ValueError(
            "--class-weighted is designed for binary or multiclass ragebait "
            "classification, not the 13-component multi-label task."
        )

    class_weights = calculate_class_weights(training_labels, task_name)
    print("Training class weights:",
          {index: round(float(weight), 3)
           for index, weight in enumerate(class_weights)})

    return ClassWeightedTrainer(
        **trainer_arguments,
        class_weights=class_weights,
    )


# -----------------------------
# 8. Calculate evaluation metrics
# -----------------------------

def convert_logits_to_predictions(logits, task_name):

    if task_name == "components":
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
        predictions = (probabilities >= 0.5).astype(int)
    else:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        predictions = probabilities.argmax(axis=1)

    return predictions, probabilities


def calculate_metrics(true_labels, predictions, task_name):

    if task_name == "components":
        return {
            "macro_f1": f1_score(true_labels, predictions, average="macro", zero_division=0),
            "micro_f1": f1_score(true_labels, predictions, average="micro", zero_division=0),
            "macro_precision": precision_score(true_labels, predictions, average="macro", zero_division=0),
            "macro_recall": recall_score(true_labels, predictions, average="macro", zero_division=0),
            "exact_match_accuracy": accuracy_score(true_labels, predictions),
        }

    labels = [0, 1] if task_name == "binary" else [0, 1, 2, 3]

    return {
        "accuracy": accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(true_labels, predictions, labels=labels, average="macro", zero_division=0),
        "macro_precision": precision_score(true_labels, predictions, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(true_labels, predictions, labels=labels, average="macro", zero_division=0),
    }


# -----------------------------
# 9. Create the same five cross-validation folds as Logistic Regression
# -----------------------------

def create_validation_folds(train_dataframe, seed):

    original_targets = train_dataframe[target_column].to_numpy(dtype=int)
    groups = train_dataframe["text_hash"]

    splitter = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed)

    return list(splitter.split(train_dataframe, original_targets, groups))


def create_prediction_rows(dataframe, task_name, indices, fold_number,
                           true_labels, predictions, probabilities):

    identifying_columns = [
        column for column in ["record_id", "item_id", "text", "source_dataset",
                              "sampling_method", "text_hash"]
        if column in dataframe.columns
    ]
    rows = dataframe.iloc[indices][identifying_columns].copy()
    rows["fold"] = fold_number
    rows["original_ragebait_score"] = dataframe.iloc[indices][target_column].to_numpy(dtype=int)

    if task_name == "components":
        for label_index, name in enumerate(component_names):
            rows[f"true_{name}"] = true_labels[:, label_index].astype(int)
            rows[f"predicted_{name}"] = predictions[:, label_index].astype(int)
            rows[f"prob_{name}"] = probabilities[:, label_index]
    else:
        rows["true_label"] = true_labels
        rows["predicted_label"] = predictions
        for label_index in range(probabilities.shape[1]):
            rows[f"probability_{label_index}"] = probabilities[:, label_index]

    return rows


# -----------------------------
# 10. Train, cross-validate and save predictions
# -----------------------------

def run_one_task(task_name, train_dataframe, test_dataframe, tokenizer,
                 validation_folds, args, metrics_dir, predictions_dir, model_dir):

    print(f"\n{'=' * 55}")
    print(f"DISTILBERT: {task_name.upper()}")
    print(f"{'=' * 55}")

    dataset = prepare_tokenized_dataset(
        train_dataframe, tokenizer, task_name, args.max_length)
    targets = select_targets(train_dataframe, task_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    fold_results = []
    out_of_fold_rows = []
    output_suffix = "_weighted" if args.class_weighted else ""
    task_output_name = f"{task_name}{output_suffix}"

    for fold_number, (train_indices, validation_indices) in enumerate(
            validation_folds, start=1):

        print(f"\nFold {fold_number}/5: training from pretrained weights...")
        model = create_model(args.model_checkpoint, task_name, args.seed)
        arguments = create_training_arguments(
            model_dir / "_temporary" / task_output_name / f"fold_{fold_number}",
            args.seed, args.epochs, args.batch_size, args.learning_rate)

        trainer = create_trainer(
            model=model,
            arguments=arguments,
            dataset=Subset(dataset, train_indices.tolist()),
            collator=collator,
            tokenizer=tokenizer,
            task_name=task_name,
            class_weighted=args.class_weighted,
            training_labels=targets[train_indices],
        )

        trainer.train()
        prediction_output = trainer.predict(Subset(dataset, validation_indices.tolist()))
        predictions, probabilities = convert_logits_to_predictions(
            prediction_output.predictions, task_name)
        true_labels = targets[validation_indices]
        metrics = calculate_metrics(true_labels, predictions, task_name)

        fold_results.append({
            "task": task_name,
            "class_weighted": args.class_weighted,
            "fold": fold_number,
            "n_validation": len(validation_indices),
            **metrics,
        })

        out_of_fold_rows.append(create_prediction_rows(
            train_dataframe, task_name, validation_indices, fold_number,
            true_labels, predictions, probabilities))

        print(f"Fold {fold_number} Macro F1: {metrics['macro_f1']:.3f}")

        # Free GPU memory between independent training runs.
        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fold_dataframe = pd.DataFrame(fold_results)
    fold_dataframe.to_csv(
        metrics_dir / f"distilbert_{task_output_name}_cv_folds.csv", index=False)

    oof_dataframe = pd.concat(out_of_fold_rows, ignore_index=True)
    oof_dataframe.to_csv(
        predictions_dir / f"distilbert_{task_output_name}_oof_predictions.csv",
        index=False, encoding="utf-8-sig")

    print(f"\n5-fold mean Macro F1: {fold_dataframe['macro_f1'].mean():.3f}"
          f" ± {fold_dataframe['macro_f1'].std(ddof=1):.3f}")

    # Train a fresh final model on ALL training posts, then save it.
    print("\nTraining final model on the complete training dataset...")
    final_model = create_model(args.model_checkpoint, task_name, args.seed)
    final_arguments = create_training_arguments(
        model_dir / "_temporary" / task_output_name / "final",
        args.seed, args.epochs, args.batch_size, args.learning_rate)

    final_trainer = create_trainer(
        model=final_model,
        arguments=final_arguments,
        dataset=dataset,
        collator=collator,
        tokenizer=tokenizer,
        task_name=task_name,
        class_weighted=args.class_weighted,
        training_labels=targets,
    )

    final_trainer.train()
    save_folder = model_dir / f"distilbert_{task_output_name}"
    final_trainer.save_model(str(save_folder))
    tokenizer.save_pretrained(str(save_folder))
    print(f"Saved final model: {save_folder}")

    if test_dataframe is not None:
        test_dataset = prepare_tokenized_dataset(
            test_dataframe, tokenizer, task_name, args.max_length)
        prediction_output = final_trainer.predict(test_dataset)
        predictions, probabilities = convert_logits_to_predictions(
            prediction_output.predictions, task_name)
        true_labels = select_targets(test_dataframe, task_name)
        test_metrics = calculate_metrics(true_labels, predictions, task_name)

        test_metrics_file = metrics_dir / f"distilbert_{task_output_name}_test_metrics.json"
        test_metrics_file.write_text(
            json.dumps(test_metrics, indent=2), encoding="utf-8")
        test_rows = create_prediction_rows(
            test_dataframe, task_name, np.arange(len(test_dataframe)),
            "test", true_labels, predictions, probabilities)
        test_rows.to_csv(
            predictions_dir / f"distilbert_{task_output_name}_test_predictions.csv",
            index=False, encoding="utf-8-sig")
        print(f"Final test Macro F1: {test_metrics['macro_f1']:.3f}")

    del final_trainer, final_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "task": task_name,
        "class_weighted": args.class_weighted,
        "model_checkpoint": args.model_checkpoint,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "cv_macro_f1_mean": float(fold_dataframe["macro_f1"].mean()),
        "cv_macro_f1_std": float(fold_dataframe["macro_f1"].std(ddof=1)),
        "cv_n_folds": len(fold_results),
        "cv_accuracy_mean": float(fold_dataframe["accuracy"].mean())
        if "accuracy" in fold_dataframe else float(fold_dataframe["exact_match_accuracy"].mean()),
    }


# -----------------------------
# 11. Run the experiments
# -----------------------------

def run_experiments(args):

    if len(args.tasks) != len(set(args.tasks)):
        raise ValueError("Each task should be listed only once.")

    if args.epochs <= 0 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("Epochs, batch size and max length must be positive.")

    if args.class_weighted and "components" in args.tasks:
        raise ValueError(
            "The --class-weighted option is currently supported for "
            "--tasks binary and/or multiclass only."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected by PyTorch. Check your NVIDIA PyTorch "
            "installation before starting DistilBERT training."
        )

    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    set_seed(args.seed)

    train_dataframe = validate_data(load_data(args.train), "train.csv")
    test_dataframe = None

    # The final test set is only opened when explicitly requested.
    if args.evaluate_test:
        test_dataframe = validate_data(load_data(args.test), "test.csv")
        if not set(train_dataframe["text_hash"]).isdisjoint(
                set(test_dataframe["text_hash"])):
            raise ValueError("Identical posts appear in both train and test.")

    metrics_dir = resolve_path(args.output_dir) / "metrics"
    predictions_dir = resolve_path(args.output_dir) / "predictions"
    model_dir = resolve_path(args.model_dir)

    for folder in [metrics_dir, predictions_dir, model_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    # Tokenization is pretrained; it is not learned from validation posts.
    tokenizer = AutoTokenizer.from_pretrained(args.model_checkpoint)
    folds = create_validation_folds(train_dataframe, args.seed)

    summary_rows = []
    for task_name in args.tasks:
        summary_rows.append(run_one_task(
            task_name, train_dataframe, test_dataframe, tokenizer, folds,
            args, metrics_dir, predictions_dir, model_dir))

    # Keep results from earlier tasks when running new tasks separately.
    summary_dataframe = pd.DataFrame(summary_rows)
    suffix = "_weighted" if args.class_weighted else ""
    summary_file = metrics_dir / f"distilbert_cv_summary{suffix}.csv"
    if summary_file.is_file():
        previous_summary = pd.read_csv(summary_file)
        previous_summary = previous_summary[
            ~previous_summary["task"].isin(args.tasks)]
        summary_dataframe = pd.concat(
            [previous_summary, summary_dataframe], ignore_index=True)

    summary_dataframe.to_csv(summary_file, index=False)

    settings = {
        "model_checkpoint": args.model_checkpoint,
        "tasks": args.tasks,
        "class_weighted": args.class_weighted,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "test_evaluated": args.evaluate_test,
    }
    (metrics_dir / f"distilbert_settings{suffix}.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8")

    print("\nCross-validation summary:")
    print(summary_dataframe.round(3).to_string(index=False))
    print("\nTest set evaluated." if args.evaluate_test else "\nTest set NOT evaluated.")


# -----------------------------
# 12. Terminal arguments
# -----------------------------

def get_arguments():

    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT for ragebait detection.")

    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="saved_models")
    parser.add_argument("--model-checkpoint", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--tasks", nargs="+", choices=valid_tasks,
                        default=["binary", "multiclass"])
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weighted", action="store_true",
                        help="Use class-balanced loss for binary or multiclass tasks.")
    parser.add_argument("--evaluate-test", action="store_true")

    return parser.parse_args()


# -----------------------------
# 13. Run script
# -----------------------------

if __name__ == "__main__":

    arguments = get_arguments()
    run_experiments(arguments)


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Install CUDA-enabled PyTorch using https://pytorch.org/get-started/locally/
# and the remaining packages listed in requirements.txt.
# Check GPU support before training:
#   python -c "import torch; print(torch.cuda.is_available())"
#
# Default exploratory run (three epochs, batch size 8, learning rate 2e-5):
#   python src/models/distilbert.py
#
# Reported class-weighted configurations (cross-validation and final fitting):
#   python src/models/distilbert.py --tasks binary --epochs 10 --learning-rate 3e-5 --batch-size 4 --class-weighted
#   python src/models/distilbert.py --tasks multiclass --epochs 10 --learning-rate 3e-5 --batch-size 16 --class-weighted
#
# For final held-out evaluation, repeat either command with --evaluate-test.
# The script repeats CV and final fitting before evaluating the held-out set.
#
# Optional exploratory component prediction (multi-label, not ragebait scoring):
#   python src/models/distilbert.py --tasks components
# Class weighting is not supported for the components task.
#
# Results: outputs/metrics/, outputs/predictions/ and saved_models/.
# Weighted experiments use the _weighted suffix. Weights are estimated only
# from the current training fold. Preserve existing outputs before rerunning.
