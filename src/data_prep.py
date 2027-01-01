# Prepare the annotated datasets for analysis and modelling.
# Validate the Excel files, normalize text, derive umbrella variables, and
# combine the base and targeted-enrichment datasets into a reproducible split.
# Additional annotated datasets can be included through the terminal.

import re  # Regular expression module
import json  # Saves information about the train/test split
import math  # Used when checking whether stratification is possible
import hashlib  # Creates fingerprints of datasets and post text
import argparse  # Allows file paths and settings to be given through the terminal
from pathlib import Path  # Handles file and folder paths

import pandas as pd
from sklearn.model_selection import train_test_split


# -----------------------------
# 1. Columns used in the project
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

required_columns = [
    "item_id",
    "text",
    "source_dataset",
    *binary_columns,
    target_column,
]

# The umbrella variables are 1 if at least one of their components is 1.
umbrella_columns = {
    "engagement": [
        "AUDIENCE ADDRESS (0/1)",
        "CALL TO ACTION (0/1)",
    ],
    "provocation": [
        "INSULTS (0/1)",
        "MOCKERY/HUMILIATION (0/1)",
        "INFLAMMATORY LANGUAGE (0/1)",
        "DENIGRATION OF VALUED TARGET (0/1)",
        "EXAGGERATION (0/1)",
        "DELIBERATE ERROR (0/1)",
    ],
    "anger_outrage": [
        "HARM/GOAL OBSTRUCTION (0/1)",
        "BLAME (0/1)",
        "UNFAIRNESS/NORM VIOLATION (0/1)",
        "EXPRESSION OF ANGER (0/1)",
    ],
    "contentiousness": [
        "CONTENTIOUS TOPIC (0/1)",
    ],
}


# -----------------------------
# 2. Project paths
# -----------------------------

# Allows the script to run from either the project root or the src folder.
project_root = Path(__file__).resolve().parent

if not (project_root / "data").is_dir():
    project_root = project_root.parent


def resolve_path(file_path):

    file_path = Path(file_path).expanduser()

    if file_path.is_absolute():
        return file_path

    return project_root / file_path


# -----------------------------
# 3. Load dataset
# -----------------------------

def load_data(file_path):

    file_path = resolve_path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {file_path}")

    dataframe = pd.read_excel(file_path)

    return dataframe


# -----------------------------
# 4. Validate dataset
# -----------------------------

def validate_data(dataframe, file_name):

    # Check that all required columns exist
    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns]

    if missing_columns:
        raise ValueError(
            f"{file_name}: Missing required columns: {missing_columns}")

    # Check that identifying information and text are not missing or empty
    for column in ["item_id", "text", "source_dataset"]:

        if (dataframe[column].isna().any() or
                dataframe[column].astype(str).str.strip().eq("").any()):
            raise ValueError(
                f"{file_name}: Missing or empty values in: {column}")

    # Convert item IDs to text for consistent handling
    dataframe["item_id"] = dataframe["item_id"].astype(str).str.strip()

    # Check for duplicate IDs within the file
    if dataframe["item_id"].duplicated().any():
        raise ValueError(
            f"{file_name}: Duplicate item_id values found.")

    # Check that all binary annotations contain only 0 or 1
    for column in binary_columns:

        values = pd.to_numeric(dataframe[column], errors="coerce")
        invalid_values = values.isna() | ~values.isin([0, 1])

        if invalid_values.any():
            excel_rows = (dataframe.index[invalid_values][:5] + 2).tolist()
            raise ValueError(
                f"{file_name}: Invalid or missing values in {column}. "
                f"Check Excel rows: {excel_rows}")

        dataframe[column] = values.astype(int)

    # Check that perceived ragebait only contains 0, 1, 2 or 3
    values = pd.to_numeric(dataframe[target_column], errors="coerce")
    invalid_values = values.isna() | ~values.isin([0, 1, 2, 3])

    if invalid_values.any():
        excel_rows = (dataframe.index[invalid_values][:5] + 2).tolist()
        raise ValueError(
            f"{file_name}: Invalid or missing perceived ragebait scores. "
            f"Check Excel rows: {excel_rows}")

    dataframe[target_column] = values.astype(int)

    return dataframe


# -----------------------------
# 5. Normalize text
# -----------------------------

def normalize_text(text):

    text = str(text)

    # Replace URLs with a generic token
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text)

    # Replace @mentions with a generic token
    text = re.sub(
        r"@\w+",
        "<USER>",
        text)

    # Keep punctuation, capitalization, emojis and the original wording
    return text.strip()


# -----------------------------
# 6. Derive umbrella variables
# -----------------------------

def derive_umbrellas(dataframe):

    # Engagement, provocation, anger/outrage and contentiousness
    for umbrella, components in umbrella_columns.items():
        dataframe[umbrella] = dataframe[components].max(axis=1)

    return dataframe


# -----------------------------
# 7. Create processed dataset
# -----------------------------

def create_processed_dataset(dataframe, file_path, sampling_method):

    # Keep a unique ID across different Excel files
    # The original item_id is also preserved
    dataframe["record_id"] = (
        file_path.stem + "::" + dataframe["item_id"])

    # Store where each observation came from
    dataframe["source_file"] = file_path.name
    dataframe["sampling_method"] = sampling_method

    # Select the columns needed for the experiments
    selected_columns = [
        "record_id",
        "item_id",
        "text",
        "text_clean",
        "source_dataset",
        "source_file",
        "sampling_method",
        *binary_columns,
        *umbrella_columns.keys(),
        target_column,
    ]

    processed_dataframe = dataframe[selected_columns].copy()

    return processed_dataframe


# -----------------------------
# 8. Prepare one dataset
# -----------------------------

def prepare_dataset(input_file, sampling_method):

    file_path = resolve_path(input_file)

    # Load and validate the Excel file
    dataframe = load_data(file_path)
    dataframe = validate_data(dataframe, file_path.name)

    # Create a minimally cleaned copy of the text
    dataframe["text"] = dataframe["text"].astype(str)
    dataframe["text_clean"] = dataframe["text"].apply(normalize_text)

    if dataframe["text_clean"].eq("").any():
        raise ValueError(
            f"{file_path.name}: Empty text found after cleaning.")

    dataframe["source_dataset"] = (
        dataframe["source_dataset"].astype(str).str.strip())

    # Create umbrella variables
    dataframe = derive_umbrellas(dataframe)

    # Keep only the relevant columns and add dataset information
    processed_dataframe = create_processed_dataset(
        dataframe, file_path, sampling_method)

    return processed_dataframe


# -----------------------------
# 9. Combine datasets
# -----------------------------

def create_text_hash(text):

    # Treat identical posts as one group for data splitting
    # Ignore differences in capitalization and repeated whitespace
    comparable_text = re.sub(r"\s+", " ", text).casefold().strip()

    return hashlib.sha256(comparable_text.encode("utf-8")).hexdigest()


def combine_datasets(input_files):

    prepared_datasets = []

    # Prepare each Excel file in the same way
    for input_file, sampling_method in input_files:
        processed_dataframe = prepare_dataset(input_file, sampling_method)
        prepared_datasets.append(processed_dataframe)

    # Combine all observations into one dataset
    combined_dataframe = pd.concat(
        prepared_datasets, ignore_index=True)

    # Check for duplicate record IDs across files
    if combined_dataframe["record_id"].duplicated().any():
        raise ValueError(
            "Duplicate record_id values found across Excel files. "
            "Check file names and item IDs.")

    # Create a hash to keep identical posts in the same split
    combined_dataframe["text_hash"] = (
        combined_dataframe["text_clean"].apply(create_text_hash))

    combined_dataframe = combined_dataframe.sort_values(
        "record_id").reset_index(drop=True)

    repeated_posts = combined_dataframe["text_hash"].duplicated().sum()

    if repeated_posts:
        print(
            f"WARNING: {repeated_posts} repeated or identical posts found. "
            "They will be kept in the same split. "
            "Check their annotations for inconsistencies.")

    return combined_dataframe


# -----------------------------
# 10. Split dataset into training and testing
# -----------------------------

def can_stratify(labels, test_size):

    # Check that every class can be represented in both splits
    counts = labels.value_counts()
    total = len(labels)
    test_count = max(1, math.ceil(total * test_size))
    train_count = total - test_count

    return (
        len(counts) > 1
        and counts.min() >= 2
        and test_count >= len(counts)
        and train_count >= len(counts))


def split_dataset(dataframe, test_size, seed):

    # Each unique text is treated as one group
    # Repeated posts must never appear in both train.csv and test.csv
    groups = dataframe.groupby("text_hash", as_index=False).agg(
        ragebait=(target_column, lambda scores: scores.mode().iloc[0]),
        sampling_method=(
            "sampling_method", lambda methods: methods.mode().iloc[0]))

    if len(groups) < 2:
        raise ValueError(
            "At least two distinct posts are required to split the dataset.")

    # Try to preserve both score and sampling-method distributions
    joint_labels = (
        groups["ragebait"].astype(str) + "|" + groups["sampling_method"])

    if can_stratify(joint_labels, test_size):
        stratification_labels = joint_labels
        split_method = "Ragebait score + sampling method"

    elif can_stratify(groups["ragebait"], test_size):
        stratification_labels = groups["ragebait"]
        split_method = "Ragebait score"

    else:
        stratification_labels = None
        split_method = "Random split (not enough examples to stratify)"

    train_hashes, test_hashes = train_test_split(
        groups["text_hash"],
        test_size=test_size,
        random_state=seed,
        stratify=stratification_labels)

    # Use the group split to select the original posts
    train_dataframe = dataframe[
        dataframe["text_hash"].isin(train_hashes)].copy()

    test_dataframe = dataframe[
        dataframe["text_hash"].isin(test_hashes)].copy()

    # Double-check that no identical posts appear in both datasets
    assert set(train_dataframe["text_hash"]).isdisjoint(
        set(test_dataframe["text_hash"]))

    assert len(train_dataframe) + len(test_dataframe) == len(dataframe)

    print(f"Split method: {split_method}")

    return train_dataframe, test_dataframe


# -----------------------------
# 11. Save processed data and protect the existing split
# -----------------------------

def create_dataset_fingerprint(dataframe):

    # A fingerprint changes if the dataset or its annotations change
    dataset_bytes = dataframe.to_csv(index=False).encode("utf-8")

    return hashlib.sha256(dataset_bytes).hexdigest()


def run_pipeline(input_files, output_dir, test_size, seed, resplit):

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    # Prepare and combine the input datasets
    combined_dataframe = combine_datasets(input_files)

    output_dir = resolve_path(output_dir)

    combined_file = output_dir / "combined_processed.csv"
    train_file = output_dir / "train.csv"
    test_file = output_dir / "test.csv"
    manifest_file = output_dir / "split_manifest.json"

    fingerprint = create_dataset_fingerprint(combined_dataframe)

    # Protect any existing split from being silently replaced
    if not resplit and any(
            file.exists() for file in [train_file, test_file, manifest_file]):

        if not all(file.exists() for file in [
                combined_file, train_file, test_file, manifest_file]):
            raise RuntimeError(
                "An incomplete split already exists. "
                "Check the files before using --resplit.")

        previous_split = json.loads(
            manifest_file.read_text(encoding="utf-8"))

        same_settings = (
            previous_split.get("fingerprint") == fingerprint
            and previous_split.get("seed") == seed
            and previous_split.get("test_size") == test_size)

        if same_settings:
            print("Dataset and split settings unchanged.")
            print("Existing train/test files will be reused.")
            print(f"Training file: {train_file}")
            print(f"Testing file:  {test_file}")
            return

        raise RuntimeError(
            "The dataset or split settings have changed. "
            "Existing train/test files were not overwritten. "
            "Use --resplit only if you intentionally want a new split.")

    # Create a new train/test split
    train_dataframe, test_dataframe = split_dataset(
        combined_dataframe, test_size, seed)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the combined dataset and the two splits
    combined_dataframe.to_csv(
        combined_file, index=False, encoding="utf-8-sig")

    train_dataframe.to_csv(
        train_file, index=False, encoding="utf-8-sig")

    test_dataframe.to_csv(
        test_file, index=False, encoding="utf-8-sig")

    # Save the settings so later runs can reproduce the split
    split_information = {
        "fingerprint": fingerprint,
        "seed": seed,
        "test_size": test_size,
        "inputs": [
            {
                "file": str(resolve_path(file_path)),
                "sampling_method": method,
            }
            for file_path, method in input_files
        ],
        "n_total": len(combined_dataframe),
        "n_train": len(train_dataframe),
        "n_test": len(test_dataframe),
    }

    manifest_file.write_text(
        json.dumps(split_information, indent=2), encoding="utf-8")

    # Show the number of observations in the output files
    print(f"\nCombined: {len(combined_dataframe)} posts -> {combined_file}")
    print(f"Train:    {len(train_dataframe)} posts -> {train_file}")
    print(f"Test:     {len(test_dataframe)} posts -> {test_file}")

    # Show how perceived ragebait scores are distributed
    score_distribution = pd.DataFrame({
        "all": combined_dataframe[target_column].value_counts().reindex(
            range(4), fill_value=0),
        "train": train_dataframe[target_column].value_counts().reindex(
            range(4), fill_value=0),
        "test": test_dataframe[target_column].value_counts().reindex(
            range(4), fill_value=0),
    })

    print("\nPerceived ragebait score distribution:")
    print(score_distribution.to_string())

    # Show how the two sampling methods are distributed
    sampling_distribution = pd.DataFrame({
        "all": combined_dataframe["sampling_method"].value_counts(),
        "train": train_dataframe["sampling_method"].value_counts(),
        "test": test_dataframe["sampling_method"].value_counts(),
    }).fillna(0).astype(int)

    print("\nSampling method distribution:")
    print(sampling_distribution.to_string())
    print("\nIMPORTANT: Keep test.csv untouched during model development.")


# -----------------------------
# 12. Terminal arguments
# -----------------------------

def get_arguments():

    parser = argparse.ArgumentParser(
        description="Prepare and split annotated ragebait datasets.")

    parser.add_argument(
        "--base",
        default="data/raw/base_500.xlsx",
        help="Path to the base annotated Excel file.")

    parser.add_argument(
        "--injection",
        default="data/raw/injection_150.xlsx",
        help="Path to the targeted-enrichment Excel file.")

    parser.add_argument(
        "--extra",
        nargs=2,
        action="append",
        metavar=("FILE", "SAMPLING_METHOD"),
        help="Add another annotated Excel file and its sampling method.")

    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Folder where the CSV files will be saved.")

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Proportion used for testing (default: 0.20).")

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splitting (default: 42).")

    parser.add_argument(
        "--resplit",
        action="store_true",
        help="Intentionally replace the previous train/test split.")

    return parser.parse_args()


# -----------------------------
# 13. Run script
# -----------------------------

if __name__ == "__main__":

    arguments = get_arguments()

    # Define the input Excel files and how they were sampled
    input_files = [
        (arguments.base, "base"),
        (arguments.injection, "targeted_enrichment"),
        *(arguments.extra or []),
    ]

    run_pipeline(
        input_files=input_files,
        output_dir=arguments.output_dir,
        test_size=arguments.test_size,
        seed=arguments.seed,
        resplit=arguments.resplit)


# -----------------------------
# HOW TO RUN THIS FILE
# -----------------------------

# Run from the project root with the virtual environment active.
# Install the packages listed in requirements.txt before running.
# Expected input workbooks (keep these original filenames):
#   data/raw/base_500.xlsx
#   data/raw/injection_150.xlsx  (180 observations in the final enrichment set)
#
# Prepare both datasets using the original 80/20 split and seed 42:
#   python src/data_prep.py
#
# Optional: use alternate input locations or include an additional dataset.
#   python src/data_prep.py --base data/raw/my_base.xlsx --injection data/raw/my_injection.xlsx
#   python src/data_prep.py --extra data/enrichment/more_posts.xlsx targeted_enrichment
#
# Outputs in data/processed/:
#   combined_processed.csv   Combined corpus and annotations
#   train.csv                Development set (cross-validation and final fitting)
#   test.csv                 Held-out evaluation set
#   split_manifest.json     Dataset fingerprint and split settings
#
# Re-running with unchanged data and settings reuses the saved split.
# --resplit intentionally replaces the split. Do not use it to reproduce the
# reported experiments or after model comparisons have already begun.
# Cross-validation is performed by the separate modelling scripts.
