import json
import argparse
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# read a jsonl file into a list of records
def load_data(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


# turn bio2 tags into start end and type spans
# works the same as seqeval so counts match the reported f1
def extract_spans(tags):
    spans = []
    start = None
    entity_type = None

    for index, tag in enumerate(tags + ["O"]):
        continues = tag.startswith("I-") and tag[2:] == entity_type

        if not continues:
            if start is not None:
                spans.append((start, index, entity_type))

            start = None
            entity_type = None

            if tag != "O":
                start = index
                entity_type = tag[2:]

    return spans


# true if two spans share a token
def overlaps(span, other):
    return span[0] < other[1] and other[0] < span[1]


# count inside tags with no matching begin or inside tag before them
def count_invalid_tags(tags):
    invalid = 0
    previous = "O"

    for tag in tags:
        if tag.startswith("I-") and previous not in (f"B-{tag[2:]}", f"I-{tag[2:]}"):
            invalid += 1

        previous = tag

    return invalid


parser = argparse.ArgumentParser()
parser.add_argument(
    "predictions",
    help="predictions file saved by rule_based.py or distilbert.py",
)
args = parser.parse_args()

# load gold test data and model predicitons
test_data = {
    record["id"]: record
    for record in load_data(BASE_DIR / "data" / "test.jsonl")
}
predictions = load_data(Path(args.predictions))

# final models trained on train and validation
# so a name is seen if its labeled as an entity in either split
seen_names = set()

for split in ["train", "validation"]:
    for record in load_data(BASE_DIR / "data" / f"{split}.jsonl"):
        for start, end, entity_type in extract_spans(record["ner_tags"]):
            seen_names.add(tuple(record["tokens"][start:end]))

seen_total = Counter()
seen_correct = Counter()
unseen_by_type = Counter()
gold_by_type = Counter()

wrong_type = Counter()
boundary = Counter()
missed = Counter()
spurious = Counter()
invalid_tags = 0

for prediction in predictions:
    record = test_data[prediction["id"]]
    tokens = record["tokens"]

    gold_spans = set(extract_spans(record["ner_tags"]))
    predicted_spans = set(extract_spans(prediction["pred_tags"]))
    predicted_types = {(start, end): entity_type for start, end, entity_type in predicted_spans}

    invalid_tags += count_invalid_tags(prediction["pred_tags"])

    # recall on seen vs unseen names
    for span in gold_spans:
        start, end, entity_type = span
        group = "seen" if tuple(tokens[start:end]) in seen_names else "unseen"

        seen_total[group] += 1
        seen_correct[group] += span in predicted_spans
        gold_by_type[entity_type] += 1

        if group == "unseen":
            unseen_by_type[entity_type] += 1

    # sort each missed gold entity into one error type
    for span in gold_spans - predicted_spans:
        start, end, entity_type = span

        if (start, end) in predicted_types:
            wrong_type[(entity_type, predicted_types[(start, end)])] += 1
        elif any(overlaps(span, other) for other in predicted_spans):
            boundary[entity_type] += 1
        else:
            missed[entity_type] += 1

    # predicted entities that dont overlap any gold entity
    for span in predicted_spans - gold_spans:
        if not any(overlaps(span, other) for other in gold_spans):
            spurious[span[2]] += 1

total = seen_total["seen"] + seen_total["unseen"]

print(f"Predictions: {args.predictions}")

print("\nSeen vs unseen names (seen = labeled as an entity in train + validation)")
for group in ["seen", "unseen"]:
    recall = seen_correct[group] / seen_total[group] if seen_total[group] else 0.0
    share = seen_total[group] / total if total else 0.0
    print(f"{group:8} {seen_total[group]:6,d} entities ({share:.2%})  recall {recall:.4f}")

print("\nUnseen entities by type")
for entity_type in ["PER", "ORG", "LOC", "MISC"]:
    share = unseen_by_type[entity_type] / gold_by_type[entity_type] if gold_by_type[entity_type] else 0.0
    print(f"{entity_type:5} {unseen_by_type[entity_type]:6,d} of {gold_by_type[entity_type]:,d} ({share:.2%})")

print("\nErrors on gold entities")
print(f"Right span, wrong type:      {sum(wrong_type.values()):6,d}")
print(f"Overlapping, wrong boundary: {sum(boundary.values()):6,d}  {dict(boundary.most_common())}")
print(f"Missed entirely:             {sum(missed.values()):6,d}  {dict(missed.most_common())}")
print(f"Spurious predictions:        {sum(spurious.values()):6,d}  {dict(spurious.most_common())}")

print("\nMost common type confusions (gold -> predicted)")
for (gold_type, predicted_type), count in wrong_type.most_common(5):
    print(f"{gold_type:5} -> {predicted_type:5} {count:6,d}")

loc_org = wrong_type[("LOC", "ORG")] + wrong_type[("ORG", "LOC")]
print(f"LOC and ORG confused in either direction: {loc_org:,d}")

print(f"\nInvalid BIO2 tags (I tag with no matching B or I before it): {invalid_tags:,d}")
