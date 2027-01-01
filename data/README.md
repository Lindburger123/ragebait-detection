# Dataset and prompt files

This distribution contains only the two text files used by the local Qwen experiments. The original annotated datasets and split files must be provided separately through an authorized channel, normally the supplementary material for the report. Do not publish raw datasets or interview material without checking permissions.

## Required raw input

Place the original workbooks under `data/raw/`:

| File | Final corpus size |
| --- | ---: |
| `base_500.xlsx` | 500 |
| `injection_150.xlsx` | 180 |
| **Total** | **680** |

The workbook names are significant: `data_prep.py` constructs `record_id` from the workbook stem and `item_id`. Renaming them or changing rows may break the fixed 72-post comparison subset or alter the split.

The first sheet of each workbook must contain the following column names exactly:

- `item_id`
- `text`
- `source_dataset`
- `AUDIENCE ADDRESS (0/1)`
- `CALL TO ACTION (0/1)`
- `INSULTS (0/1)`
- `MOCKERY/HUMILIATION (0/1)`
- `INFLAMMATORY LANGUAGE (0/1)`
- `DENIGRATION OF VALUED TARGET (0/1)`
- `EXAGGERATION (0/1)`
- `DELIBERATE ERROR (0/1)`
- `HARM/GOAL OBSTRUCTION (0/1)`
- `BLAME (0/1)`
- `UNFAIRNESS/NORM VIOLATION (0/1)`
- `EXPRESSION OF ANGER (0/1)`
- `CONTENTIOUS TOPIC (0/1)`
- `PERCEIVED RAGEBAIT (0-3)`

Each binary component must contain a valid 0 or 1. Overall scores are 0–3. The four umbrella variables (`engagement`, `provocation`, `anger_outrage`, `contentiousness`) are derived by setting an umbrella to 1 if any constituent label is 1. See `src/data_prep.py` for the complete implementation.

The original data sources and sampling procedure are described in the report. The enrichment dataset was purposively selected and does not provide a population prevalence estimate.

## Processed data and split

Run `python src/data_prep.py` from the project root or use the archived original `data/processed/` files. The script creates four files:

- `combined_processed.csv`
- `train.csv` (544 observations for the original experiment)
- `test.csv` (136 observations)
- `split_manifest.json`

The schema retains the original `text`, derived `text_clean`, the original item identifier, a grouped `text_hash`, provenance, annotations, and umbrella variables. Original text is passed to the Qwen models; `text_clean` is used by the reported LR1, CB1 and DistilBERT configurations. The source information and identifiers support traceability and split construction rather than being separate predictive features.

For the 72-post ChatGPT comparison, `qwen.py` contains the exact held-out record IDs. Preserve the original file names, row data and split. Only validated, authorized data can reproduce the reported numerical results.

## Prompts

- `qwen_ragebait_definition.txt` is the operational definition supplied to the direct Qwen experiments. The remainder of the system prompt and rating instructions is constructed by `make_system_prompt` in `qwen.py`.
- `hybrid_codebook.txt` contains the 13 component definitions and coding rules supplied to H1/H2. The system prompt is constructed by `build_prompt` in `hybrid.py`.

These files are retained exactly as supplied for the original experiments. They should not be edited when reusing model adapters or reproducing published results. The historical manually prompted ChatGPT inputs and responses should be preserved separately; this code archive does not contain them.
