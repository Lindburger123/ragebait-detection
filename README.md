# The Role of Artificial Intelligence in Detecting and Countering Ragebait on Social Media

Code accompanying an individual 10 ECTS bachelor project in Artificial Intelligence at the University of Southern Denmark (SDU), January 2027.

This repository documents the computational experiments for identifying **perceived ragebait**. The project compares text-only classification, classification using human-assigned annotations, and hybrid classification using Qwen-predicted components. It evaluates binary detection (0 vs. 1–3) and classification on the original four-point scale (0–3). The models predict annotation judgments, not verified sender intent or actual audience responses.

## 1. Project structure

```text
ragebait-detection/
├── README.md
├── requirements.txt                   # Shared dependencies and DistilBERT
├── requirements_qwen.txt              # Additional Qwen dependencies
├── .gitignore
├── data/
│   ├── README.md                     # Input files, labels and split information
│   ├── hybrid_codebook.txt            # Component instructions used by H1/H2
│   ├── qwen_ragebait_definition.txt   # Operational definition used by QW1–QW4
│   ├── raw/                          # Supply original annotated Excel files
│   └── processed/                    # Generated CSVs and split manifest
├── src/
│   ├── data_prep.py
│   ├── analyze_logistic_regression.py
│   └── models/
│       ├── logistic_regression.py
│       ├── catboost_experiments.py
│       ├── distilbert.py
│       ├── distilbert_ordinal.py
│       ├── qwen.py
│       └── hybrid.py
├── outputs/                          # Generated metrics and predictions
└── saved_models/                     # Generated checkpoints and adapters
```

The `data/raw/`, `data/processed/`, `outputs/` and `saved_models/` directories are created locally or supplied as supplementary material. They are intentionally excluded from version control by default. This is a **code-only** distribution: original data, interview notes, manually collected ChatGPT classifications, trained weights and archived result files are not included. Supply authorized copies separately for exact reproduction of the reported results. See `data/README.md` for the expected input format. The supplied text prompts are the originals and should not be edited when reproducing a run.

## 2. Experiment overview

| ID | Model | Input at prediction time | Tasks |
| --- | --- | --- | --- |
| LR1 | Logistic Regression | TF-IDF of normalized text | Binary, four-class |
| LR2 | Logistic Regression | 13 human-assigned binary components | Binary, four-class |
| LR3 | Logistic Regression | Four human-derived umbrella variables | Binary, four-class |
| CB1 | CatBoost | Normalized text, native text processing | Binary, four-class |
| CB2 | CatBoost | 13 human-assigned components | Binary, four-class |
| CB3 | CatBoost | Four human-derived umbrella variables | Binary, four-class |
| DB1 / DB2 | DistilBERT | Normalized text | Binary / four-class |
| GPT1 / GPT2 | ChatGPT 6.2 (Extra High reasoning) | Original text and instructions | Binary / four-class; manual external experiment |
| QW1 / QW2 | Qwen3-4B-Instruct-2507, zero-shot | Original text and instructions | Binary / four-class |
| QW3 / QW4 | Qwen3-4B-Instruct-2507, QLoRA | Original text and instructions | Binary / four-class |
| H1 | Zero-shot Qwen + LR2 | Original text → 13 predicted components → LR2 | Binary, four-class |
| H2 | QLoRA Qwen + LR2 | Original text → 13 predicted components → LR2 | Binary, four-class |

`distilbert_ordinal.py` is an additional exploratory ordinal model that learns cumulative thresholds. It was not evaluated on the held-out set for the report. The optional multi-label component task in `distilbert.py` is also separate from the reported direct classifiers. LR2/LR3 and CB2/CB3 assess the predictive value of human annotations; they are not deployable text-only detectors. In H1/H2, LR2 is fitted on human annotations and receives Qwen predictions at inference. The Qwen component model is not trained on the overall rating.

## 3. Installation

Use a Python virtual environment from the project root. The neural experiments were configured for an NVIDIA CUDA GPU; the original GPU was an RTX 4070 SUPER (12 GB VRAM). Choose a compatible Python version and CUDA-enabled PyTorch build for your machine. The exact original package versions are not available in this code-only archive; the requirements files specify the packages needed, not a validated lockfile.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For **DistilBERT and Qwen**, install a CUDA-enabled PyTorch build using the compatible installation command at <https://pytorch.org/get-started/locally/>. Do not replace an existing working CUDA installation with the CPU-only wheel. Confirm the GPU is visible:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
```

For Qwen and the hybrids, additionally install:

```powershell
python -m pip install -r requirements_qwen.txt
```

DistilBERT and Qwen load their pretrained checkpoints via Transformers on the first run, or reuse the local Hugging Face cache if already downloaded. Qwen uses 4-bit NF4 quantization and QLoRA fine-tuning, with adapters saved separately from the original weights.

For strict reproducibility, preserve a snapshot of the original working environment (`python --version` and `python -m pip freeze`) together with the original split and run settings. Record the CUDA/PyTorch installation separately. Do not distribute the virtual environment itself.

## 4. Data preparation and experimental design

Place the two original annotated files at:

- `data/raw/base_500.xlsx` (500 observations)
- `data/raw/injection_150.xlsx` (180 observations in the final corpus; the filename is historical)

```powershell
python src/data_prep.py
```

The script validates annotations, retains original text as well as a normalized text copy, derives umbrella categories and writes `combined_processed.csv`, `train.csv`, `test.csv` and `split_manifest.json` under `data/processed/`. The report used a fixed seed of 42 and an 80/20 split (544 development observations and 136 held-out observations). Duplicate text hashes are grouped; the split attempts stratification by original ratings and sampling stage. The original filenames form part of record IDs; preserve them, the exact rows and the original split manifest. Prefer using the archived split to regenerating it in another package environment.

The classical classifiers and direct DistilBERT use five-fold grouped cross-validation on the development set. Direct Qwen and H2 use an internal grouped training/validation partition to select fine-tuning checkpoints. The 72-post shared ChatGPT/Qwen comparison subset is defined by a fixed list of record IDs in `qwen.py` (36 base and 36 enrichment observations). It is a subset of the full 136-post test set, not a separate independent dataset. All comparison IDs must be present in the original `test.csv`.

**Do not run `--resplit` when reproducing the report.** Do not tune hyperparameters on held-out results. Preserve original outputs before rerunning any script; several scripts overwrite existing result files. As discussed in the report, held-out predictions were examined across exploratory experiments, so the results are comparative estimates rather than independent prospective validation on a newly collected corpus.

## 5. Reproduce the computational experiments

Run all commands from the project root with the virtual environment active and the processed data available. Each script also contains a `HOW TO RUN THIS FILE` section. The following commands document the reported configurations; use the original run artifacts where available rather than overwriting them.

### Logistic Regression (LR1–LR3)

```powershell
python src/models/logistic_regression.py
```

The default uses unigram TF-IDF (`min_df=2`, `sublinear_tf=True`) for LR1, balanced Logistic Regression, and seed 42. Add `--evaluate-test` for the final held-out evaluation of all six task/input configurations.

Qualitative analysis of development-set out-of-fold predictions:

```powershell
python src/analyze_logistic_regression.py
```

The Excel workbook and individual predictions are saved under `outputs/analysis/`. The analysis script does not read the held-out test data.

### CatBoost (CB1–CB3)

```powershell
python src/models/catboost_experiments.py --task both
```

The report used 400 iterations, depth 5, learning rate 0.05, class balancing, `text_clean` for CB1, and seed 42. Add `--evaluate-test` for the final held-out evaluation of both tasks.

### DistilBERT (DB1–DB2)

The reported direct classifiers used class-weighted cross-entropy, 10 epochs, a learning rate of `3e-5`, maximum sequence length 128 and seed 42. Binary and four-class classification used different batch sizes; run them separately.

```powershell
python src/models/distilbert.py --tasks binary --epochs 10 --learning-rate 3e-5 --batch-size 4 --class-weighted
python src/models/distilbert.py --tasks multiclass --epochs 10 --learning-rate 3e-5 --batch-size 16 --class-weighted
```

Add `--evaluate-test` to either command for the final held-out results. This script reruns CV and final fitting rather than loading a previously saved final checkpoint. Since the settings JSON is shared between runs with the same weighting option, save each run's settings separately if you want to retain both configurations.

Exploratory ordinal classification (development set only):

```powershell
python src/models/distilbert_ordinal.py --class-weighted
```

The unweighted ordinal variant omits `--class-weighted`.

### ChatGPT (GPT1–GPT2)

This was a separate, manually prompted experiment using ChatGPT 6.2 with the Extra High reasoning setting. The report compares binary and four-class responses for the same 72 held-out posts. It is not executed through any Python script in this repository. For reproducibility, retain the original prompt text, model responses, date/configuration and record IDs with the authorized supplementary files. The Qwen definition file contains the operational definition, not the complete historical ChatGPT prompts. No guessed prompt or regenerated ChatGPT responses are provided here.

### Direct Qwen (QW1–QW4)

Check the data before model loading:

```powershell
python src/models/qwen.py --method zero-shot --task binary --dry-run
```

Zero-shot held-out evaluation (72-post subset):

```powershell
python src/models/qwen.py --method zero-shot --task binary
python src/models/qwen.py --method zero-shot --task multiclass
```

QLoRA training and internal validation only:

```powershell
python src/models/qwen.py --method lora --task binary
python src/models/qwen.py --method lora --task multiclass
```

The default training settings are 3 epochs, learning rate `2e-4`, batch size 1, gradient accumulation 8, sequence length 512 and up to 8 new tokens per inference. The default does not oversample minority classes. The best validation macro F1 determines the selected checkpoint.

Final held-out evaluation without further training:

```powershell
python src/models/qwen.py --method lora --task binary --evaluate-only --evaluate-test
python src/models/qwen.py --method lora --task multiclass --evaluate-only --evaluate-test
```

The default uses the same fixed 72-post subset as ChatGPT. Use `--eval-scope full136` only for an additional full-test evaluation. `--all` runs the four configurations in separate processes; the explicit commands above make each step and test boundary clear.

Offline inspection (no GPU required after prediction files exist):

```powershell
python src/models/qwen.py --review
python src/models/qwen.py --inspect-record RB0579
```

### Concept-based hybrids (H1–H2)

```powershell
python src/models/hybrid.py --method zero-shot --dry-run
python src/models/hybrid.py --method zero-shot
python src/models/hybrid.py --method lora
```

H1 evaluates original Qwen annotations using binary and four-class LR2 classifiers. H2 trains QLoRA on the 13 component labels using a maximum sequence length of 2,048 and up to 80 generated tokens at inference. The other default fine-tuning hyperparameters match direct Qwen. H2 selects the best checkpoint using mean validation component macro F1, not final ragebait prediction performance.

Final H2 held-out evaluation:

```powershell
python src/models/hybrid.py --method lora --evaluate-only --evaluate-test
python src/models/hybrid.py --review
```

The default evaluates both test scopes (`full136` and `chatgpt72`) from one inference pass per hybrid. The qualitative workbooks contain predicted and reference components, downstream classification errors and diagnostic interventions.

## 6. Outputs and documentation

| Location | Contents |
| --- | --- |
| `outputs/metrics/` | CV and held-out metrics, classification reports and run settings |
| `outputs/predictions/` | Individual predictions, including out-of-fold predictions where generated |
| `outputs/analysis/` | Logistic Regression qualitative workbook and detailed predictions |
| `outputs/qwen/` | QW1–QW4 prediction files, settings, metrics and qualitative review |
| `outputs/hybrid/` | H1/H2 component-level and classification metrics, predictions and workbooks |
| `saved_models/` | Fitted classical models, DistilBERT checkpoints and QLoRA adapters |

The qualitative Excel workbooks may contain manual notes. Back them up before running review commands again. Use separate output/model directories for new experiments, or explicitly choose overwrite only when existing results may be replaced. `--help` lists the available terminal arguments for every script.

For a submission archive, include the original Excel codebook, authorized input data and frozen split, exact prompts and saved ChatGPT classifications, reported result summaries and any needed supplemental documentation separately from this repository. Do not publish interview records, material containing identifying information, credentials, or data whose terms do not allow redistribution. The `.gitignore` excludes common local/restricted folders; it is not a substitute for checking each file before publishing.

The hybrid experiment is inspired by Koh et al. (2020), *Concept Bottleneck Models*, ICML: <https://proceedings.mlr.press/v119/koh20a.html>. See the report for the full methodological context and theoretical references.
