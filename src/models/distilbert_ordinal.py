# Exploratory ordinal DistilBERT experiment for the four-point ragebait scale.
# Learn three ordered thresholds: a score of at least 1, 2 and 3.
# Reuse dataset validation, tokenization and cross-validation from distilbert.py.
# This variant was exploratory; the report does not include held-out test
# results for it. Keep this script alongside distilbert.py in src/models/.

import argparse  # Allows model settings to be specified in the terminal
import json  # Saves results and experiment settings
from pathlib import Path  # Handles project paths

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    set_seed,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.distilbert.modeling_distilbert import (
    DistilBertModel,
    DistilBertPreTrainedModel,
)

# Reuse input validation, tokenization and train/validation splits.
# The original distilbert.py must be in the same folder as this script.
from distilbert import (
    create_training_arguments,
    create_validation_folds,
    load_data,
    prepare_tokenized_dataset,
    resolve_path,
    target_column,
    validate_data,
)


# -----------------------------
# 1. Ordinal classification model
# -----------------------------

class OrdinalDistilBert(DistilBertPreTrainedModel):
    """DistilBERT with three monotonically ordered threshold outputs."""

    def __init__(self, config):
        super().__init__(config)

        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        self.intensity = nn.Linear(config.dim, 1)

        # A shared intensity score and two positive gaps guarantee that:
        # P(score >= 1) >= P(score >= 2) >= P(score >= 3).
        # The gaps are learned and always positive because of softplus().
        self.first_threshold_bias = nn.Parameter(torch.tensor(0.0))
        self.raw_threshold_gaps = nn.Parameter(torch.zeros(2))

        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                **kwargs):

        bert_output = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        first_token = bert_output.last_hidden_state[:, 0]
        intensity_score = self.intensity(self.dropout(first_token))

        # The first threshold has offset zero. Subsequent offsets increase.
        positive_gaps = F.softplus(self.raw_threshold_gaps)
        offsets = torch.cat([
            positive_gaps.new_zeros(1),
            torch.cumsum(positive_gaps, dim=0),
        ])
        logits = intensity_score + self.first_threshold_bias - offsets

        # The custom Trainer below calculates ordinal training loss.
        return SequenceClassifierOutput(logits=logits)


# -----------------------------
# 2. Class weighting and ordinal loss
# -----------------------------

def calculate_ordinal_class_weights(training_labels):

    # These weights use the same balanced rule as weighted multiclass DB2.
    # Calculate them ONLY from the training portion of the current fold.
    observed = np.unique(training_labels)
    if not np.array_equal(observed, np.arange(4)):
        raise ValueError(
            "Every training fold must contain ragebait scores 0, 1, 2, 3. "
            f"Found {observed.tolist()}"
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(4),
        y=np.asarray(training_labels, dtype=int),
    )
    return weights.astype(np.float32)


class OrdinalTrainer(Trainer):

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = (
            torch.tensor(class_weights, dtype=torch.float32)
            if class_weights is not None else None
        )
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False

    def compute_loss(self, model, inputs, return_outputs=False,
                     num_items_in_batch=None):

        labels = inputs["labels"].long()
        model_inputs = {name: value for name, value in inputs.items()
                        if name != "labels"}
        outputs = model(**model_inputs)

        # Example: score 2 becomes [1, 1, 0] for thresholds 1, 2 and 3.
        thresholds = torch.tensor([1, 2, 3], device=labels.device)
        ordinal_targets = (labels[:, None] >= thresholds[None, :]).float()

        # BCE is calculated for each of the three threshold questions.
        # Averaging the three losses gives one loss per training example.
        threshold_losses = F.binary_cross_entropy_with_logits(
            outputs.logits.float(), ordinal_targets, reduction="none"
        )
        example_losses = threshold_losses.mean(dim=1)

        if self.class_weights is None:
            loss = example_losses.mean()
        else:
            # The original 0-3 labels determine the sample weights.
            # This is NOT the same as weighting the three thresholds separately.
            sample_weights = self.class_weights.to(labels.device)[labels]
            loss = (example_losses * sample_weights).sum() / sample_weights.sum()

        return (loss, outputs) if return_outputs else loss


# -----------------------------
# 3. Convert ordered outputs into ragebait scores
# -----------------------------

def convert_ordinal_logits(logits):

    threshold_probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))

    # As the model enforces monotonicity, the threshold probabilities
    # always descend, and this decoding gives a valid score from 0 to 3.
    predictions = (threshold_probs >= 0.5).sum(axis=1).astype(int)

    # Derive proper probabilities for each exact score (0, 1, 2, 3).
    p1, p2, p3 = threshold_probs.T
    class_probs = np.stack([1 - p1, p1 - p2, p2 - p3, p3], axis=1)
    class_probs = np.clip(class_probs, 0, 1)

    return predictions, threshold_probs, class_probs


def calculate_metrics(true_labels, predictions):

    return {
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_f1": float(f1_score(
            true_labels, predictions, labels=[0, 1, 2, 3],
            average="macro", zero_division=0)),
        "macro_precision": float(precision_score(
            true_labels, predictions, labels=[0, 1, 2, 3],
            average="macro", zero_division=0)),
        "macro_recall": float(recall_score(
            true_labels, predictions, labels=[0, 1, 2, 3],
            average="macro", zero_division=0)),
        # These additional metrics acknowledge that the labels are ordered.
        "mean_absolute_error": float(mean_absolute_error(
            true_labels, predictions)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(
            true_labels, predictions, weights="quadratic")),
    }


def create_prediction_rows(dataframe, indices, fold, true_labels,
                           predictions, threshold_probs, class_probs):

    identifying_columns = [
        column for column in ["record_id", "item_id", "text",
                              "source_dataset", "sampling_method", "text_hash"]
        if column in dataframe.columns
    ]
    rows = dataframe.iloc[indices][identifying_columns].copy()
    rows["fold"] = fold
    rows["original_ragebait_score"] = dataframe.iloc[indices][
        target_column].to_numpy(dtype=int)
    rows["true_label"] = true_labels
    rows["predicted_label"] = predictions
    rows["absolute_error"] = np.abs(true_labels - predictions)

    for label_index in range(4):
        rows[f"probability_{label_index}"] = class_probs[:, label_index]
    for label_index in range(3):
        rows[f"prob_score_at_least_{label_index + 1}"] = (
            threshold_probs[:, label_index]
        )

    return rows


# -----------------------------
# 4. Run cross-validation and save results
# -----------------------------

def run_ordinal_experiment(args):

    if args.epochs <= 0 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("Epochs, batch size and max length must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Check the NVIDIA PyTorch installation.")

    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    set_seed(args.seed)

    train_dataframe = validate_data(load_data(args.train), "train.csv")
    test_dataframe = None

    # Evaluate the held-out test set only when explicitly requested.
    if args.evaluate_test:
        test_dataframe = validate_data(load_data(args.test), "test.csv")
        if not set(train_dataframe["text_hash"]).isdisjoint(
                set(test_dataframe["text_hash"])):
            raise ValueError("Identical posts appear in train and test.")

    metrics_dir = resolve_path(args.output_dir) / "metrics"
    predictions_dir = resolve_path(args.output_dir) / "predictions"
    models_dir = resolve_path(args.model_dir)
    for folder in [metrics_dir, predictions_dir, models_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_checkpoint)
    dataset = prepare_tokenized_dataset(
        train_dataframe, tokenizer, "multiclass", args.max_length)
    true_labels = train_dataframe[target_column].to_numpy(dtype=int)
    folds = create_validation_folds(train_dataframe, args.seed)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    suffix = "_weighted" if args.class_weighted else ""
    experiment_name = "distilbert_ordinal" + suffix
    fold_metrics = []
    oof_rows = []

    for fold_number, (train_indices, validation_indices) in enumerate(
            folds, start=1):

        print(f"\nOrdinal fold {fold_number}/5: fresh pretrained DistilBERT...")
        set_seed(args.seed)  # Same fresh-head initialization seed in every fold
        model = OrdinalDistilBert.from_pretrained(args.model_checkpoint)
        training_arguments = create_training_arguments(
            models_dir / "_temporary" / experiment_name / f"fold_{fold_number}",
            args.seed, args.epochs, args.batch_size, args.learning_rate)

        weights = None
        if args.class_weighted:
            weights = calculate_ordinal_class_weights(true_labels[train_indices])
            print("Training class weights:",
                  {i: round(float(w), 3) for i, w in enumerate(weights)})

        trainer = OrdinalTrainer(
            model=model,
            args=training_arguments,
            train_dataset=Subset(dataset, train_indices.tolist()),
            data_collator=collator,
            processing_class=tokenizer,
            class_weights=weights,
        )
        trainer.train()
        output = trainer.predict(Subset(dataset, validation_indices.tolist()))
        predictions, threshold_probs, class_probs = convert_ordinal_logits(
            output.predictions)
        actual = true_labels[validation_indices]
        metrics = calculate_metrics(actual, predictions)

        fold_metrics.append({
            "task": "ordinal",
            "class_weighted": args.class_weighted,
            "fold": fold_number,
            "n_validation": len(validation_indices),
            **metrics,
        })
        oof_rows.append(create_prediction_rows(
            train_dataframe, validation_indices, fold_number,
            actual, predictions, threshold_probs, class_probs))

        print(f"Fold {fold_number} Macro F1: {metrics['macro_f1']:.3f} "
              f"| MAE: {metrics['mean_absolute_error']:.3f}")

        del trainer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fold_dataframe = pd.DataFrame(fold_metrics)
    fold_dataframe.to_csv(
        metrics_dir / f"{experiment_name}_cv_folds.csv", index=False)
    pd.concat(oof_rows, ignore_index=True).to_csv(
        predictions_dir / f"{experiment_name}_oof_predictions.csv",
        index=False, encoding="utf-8-sig")

    # Fit the final model on the full development set.
    print("\nTraining final ordinal model on the complete training set...")
    set_seed(args.seed)
    final_model = OrdinalDistilBert.from_pretrained(args.model_checkpoint)
    final_arguments = create_training_arguments(
        models_dir / "_temporary" / experiment_name / "final",
        args.seed, args.epochs, args.batch_size, args.learning_rate)

    final_weights = (
        calculate_ordinal_class_weights(true_labels)
        if args.class_weighted else None
    )
    final_trainer = OrdinalTrainer(
        model=final_model,
        args=final_arguments,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
        class_weights=final_weights,
    )
    final_trainer.train()
    save_folder = models_dir / experiment_name
    final_trainer.save_model(str(save_folder))
    tokenizer.save_pretrained(str(save_folder))
    print(f"Saved ordinal model: {save_folder}")

    if test_dataframe is not None:
        test_dataset = prepare_tokenized_dataset(
            test_dataframe, tokenizer, "multiclass", args.max_length)
        output = final_trainer.predict(test_dataset)
        predictions, threshold_probs, class_probs = convert_ordinal_logits(
            output.predictions)
        actual = test_dataframe[target_column].to_numpy(dtype=int)
        test_metrics = calculate_metrics(actual, predictions)
        (metrics_dir / f"{experiment_name}_test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2), encoding="utf-8")
        create_prediction_rows(
            test_dataframe, np.arange(len(test_dataframe)), "test",
            actual, predictions, threshold_probs, class_probs
        ).to_csv(predictions_dir / f"{experiment_name}_test_predictions.csv",
                 index=False, encoding="utf-8-sig")
        print(f"Final test Macro F1: {test_metrics['macro_f1']:.3f}")

    del final_trainer, final_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "task": "ordinal",
        "class_weighted": args.class_weighted,
        "model_checkpoint": args.model_checkpoint,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "cv_macro_f1_mean": float(fold_dataframe["macro_f1"].mean()),
        "cv_macro_f1_std": float(fold_dataframe["macro_f1"].std(ddof=1)),
        "cv_accuracy_mean": float(fold_dataframe["accuracy"].mean()),
        "cv_mae_mean": float(fold_dataframe["mean_absolute_error"].mean()),
        "cv_quadratic_weighted_kappa_mean": float(
            fold_dataframe["quadratic_weighted_kappa"].mean()),
        "cv_n_folds": len(fold_dataframe),
    }
    pd.DataFrame([summary]).to_csv(
        metrics_dir / f"{experiment_name}_cv_summary.csv", index=False)
    settings = vars(args).copy()
    settings["test_evaluated"] = args.evaluate_test
    (metrics_dir / f"{experiment_name}_settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8")

    print("\nOrdinal cross-validation summary:")
    print(pd.DataFrame([summary]).to_string(index=False,
                                            float_format=lambda value: f"{value:.5g}"))
    print("\nTest set evaluated." if args.evaluate_test
          else "\nTest set NOT evaluated.")


# -----------------------------
# 5. Terminal arguments
# -----------------------------

def get_arguments():

    parser = argparse.ArgumentParser(
        description="Fine-tune ordinal DistilBERT for ragebait intensity 0-3.")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-dir", default="saved_models")
    parser.add_argument("--model-checkpoint", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weighted", action="store_true",
                        help="Weight the original score categories using fold-training frequencies.")
    parser.add_argument("--evaluate-test", action="store_true")
    return parser.parse_args()


# -----------------------------
# 6. Run script
# -----------------------------

if __name__ == "__main__":
    run_ordinal_experiment(get_arguments())


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Reuse the CUDA PyTorch and DistilBERT dependencies in requirements.txt.
#
# Exploratory ordinal experiment (10 epochs, learning rate 3e-5, batch size 16):
#   python src/models/distilbert_ordinal.py
#   python src/models/distilbert_ordinal.py --class-weighted
#
# Both commands perform five-fold CV and final development-set fitting.
# The ordinal experiment was not evaluated on the held-out set for the report.
# Outputs: outputs/metrics/distilbert_ordinal* and
# outputs/predictions/distilbert_ordinal*; model under saved_models/.
# Ordinary binary and multiclass DistilBERT outputs are kept separate.
# Preserve existing outputs before repeating a run with the same weighting option.
