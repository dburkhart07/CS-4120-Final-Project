# Named Entity Recognition: Comparing Three Approaches

This CS4120 project compares a rule-based model, a Conditional Random Field (CRF), and DistilBERT on the CoNLL-2003 English Named Entity Recognition dataset.

## Setup

We used Python 3.13. Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Linux / macOS:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

We use the existing training, validation, and test splits from:
https://huggingface.co/datasets/tomaarsen/conll2003

| Split | Sentences | Tokens |
| --- | ---: | ---: |
| Training | 14,041 | 203,621 |
| Validation | 3,250 | 51,362 |
| Test | 3,453 | 46,435 |

The dataset contains four entity types:

- PER: Person
- ORG: Organization
- LOC: Location
- MISC: Miscellaneous entity

This dataset version uses BIO2 labels:

- B-TYPE: Beginning of an entity
- I-TYPE: Continuation of an entity
- O: Outside any entity

## Data Preparation

The prepared data files are already included in the `data` folder, so this step is optional. To rebuild them from the original source, run:

```bash
python data.py
```
This script downloads the dataset and turns the numeric NER and POS labels into readable tags. It checks that every token lines up with its label and that the BIO2 sequences are valid.
Tokens, capitalization, punctuation, sentence order, and the train/validation/test splits all stay as they were.

When it finishes, you'll find three files in the `data` folder:

- `train.jsonl`
- `validation.jsonl`
- `test.jsonl`

If you run the script again, it overwrites them.

## Output Format

Each JSONL file contains one sentence per line with these fields:

| Field | Description |
| --- | --- |
| id | Unique sentence ID within the prepared dataset |
| document_id | Original document identifier |
| sentence_id | Original sentence identifier |
| tokens | List of original words and punctuation |
| pos_tags | Part-of-speech tag for each token |
| ner_tags | Correct BIO2 entity label for each token |

Read a prepared file using:

```python
import json

with open("data/train.jsonl", encoding="utf-8") as file:
    train_data = [json.loads(line) for line in file]

print(train_data[0]["tokens"])
print(train_data[0]["ner_tags"])
```

## Running the Models

Run each command from the repository folder. Each script prints its results and saves its test predictions to the `predictions` folder.

**Rule-Based**: Builds a dictionary of entity names from the labeled data and tags each sentence by longest-match lookup. It has no learned parameters and uses no context. Use `--split test` for the final results; the default `--split validation` builds the dictionary from the training data only and scores the validation set.

```bash
python rule_based.py --split test
```

**CRF**: Trains a Conditional Random Field on hand-engineered features like word shape, POS tags, and prefixes/suffixes to predict entity labels as a sequence. It first runs a grid search over 48 hyperparameter settings, scored by micro F1 on the validation set, then trains the final model on the training and validation sets and scores it on the test set.

**Note: `crf.py` takes over an hour to run because of the grid search.** The final model itself trains in about a minute.

```bash
python crf.py
```

**DistilBERT**: Fine-tunes a pre-trained DistilBERT transformer on the NER task. It runs four configurations that vary the model variant, epochs, and learning rate, picks the best one on the validation set, retrains it on the training and validation sets, and scores it once on the test set.

```bash
python distilbert.py
```

## Expected Results

Test-set results from our runs (entity-level, micro-averaged). Runtimes depend on hardware.

| Model | Precision | Recall | F1 | Approximate runtime |
| --- | ---: | ---: | ---: | --- |
| Rule-Based | 0.714 | 0.535 | 0.612 | Under 1 second on a CPU |
| CRF | 0.838 | 0.825 | 0.832 | Over an hour on a CPU, including the grid search |
| DistilBERT | 0.895 | 0.909 | 0.902 | About 50 minutes on an Apple Silicon GPU, much slower on a CPU |

DistilBERT also downloads the pretrained model weights the first time it runs. The CRF downloads the NLTK part-of-speech tagger the first time it runs.

## Error Analysis

After running a model script, run the error analysis on its saved test predictions:

```bash
python error_analysis.py predictions/rule_based_test.jsonl
python error_analysis.py predictions/crf_test.jsonl
python error_analysis.py predictions/distilbert_test.jsonl
```

It prints the numbers used in the report's error analysis: recall on names seen versus unseen in the training and validation data, the number of unseen names per entity type, gold entities with the wrong type, wrong boundaries or no prediction, spurious predictions, the most common type confusions, and the number of invalid BIO2 tags. It runs in a few seconds.