import sklearn_crfsuite
import json
import os
import time
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from itertools import product
import nltk
nltk.download('averaged_perceptron_tagger_eng', quiet=True)

# Give a word in a sentence a list of features to help infer its NER tag
def word2features(sentence, pos_tags, i):
    word = sentence[i]
    features = {
        'pos': pos_tags[i],
        'bias': 1.0,
        'word.lower()': word.lower(),
        'word[-3:]': word[-3:],
        'word[-2:]': word[-2:],
        'word[:1]': word[:1],
        'word[:2]': word[:2],
        'word[:3]': word[:3],
        'word.isupper()': word.isupper(),
        'word.istitle()': word.istitle(),
        'word.isdigit()': word.isdigit(),
        'word.has_hyphen': '-' in word,
        'word.has_digit': any(c.isdigit() for c in word),
        'word.length': len(word),
        # Capture the general structure of the word between upper, lowercase, digits, and special characters
        'word.shape': ''.join('A' if c.isupper() else 'a' if c.islower() else '0' if c.isdigit() else c for c in word),
    }

    # use context window of +-2

    # Features from previous token
    if i > 0:
        prev = sentence[i - 1]
        features.update({
            '-1:word.lower()': prev.lower(),
            '-1:word[-3:]': prev[-3:],
            '-1:word.istitle()': prev.istitle(),
            '-1:word.isupper()': prev.isupper(),
            '-1:pos': pos_tags[i - 1],
        })
    else:
        features['BOS'] = True

    # Features from two tokens back
    if i > 1:
        prev2 = sentence[i - 2]
        features.update({
            '-2:word.lower()': prev2.lower(),
            '-2:word.istitle()': prev2.istitle(),
            '-2:word.isupper()': prev2.isupper(),
        })

    # Features from next token
    if i < len(sentence) - 1:
        nxt = sentence[i + 1]
        features.update({
            '+1:word.lower()': nxt.lower(),
            '+1:word[-3:]': nxt[-3:],
            '+1:word.istitle()': nxt.istitle(),
            '+1:word.isupper()': nxt.isupper(),
            '+1:pos': pos_tags[i + 1],
        })
    else:
        features['EOS'] = True

    # Features from two tokens ahead
    if i < len(sentence) - 2:
        nxt2 = sentence[i + 2]
        features.update({
            '+2:word.lower()': nxt2.lower(),
            '+2:word.istitle()': nxt2.istitle(),
            '+2:word.isupper()': nxt2.isupper(),
        })

    return features

# Go through each list of tokens and append their word features onto them as the trained data
def prepare_data_for_crf(X):
    X_crf = []
    for tokens in X:
        pos_tags = [tag for _, tag in nltk.pos_tag(tokens)]
        features_i = []
        for i in range(len(tokens)):
            features_i.append(word2features(tokens, pos_tags, i))
        X_crf.append(features_i)

    return X_crf

# Runs a hyperparameter search, training on the actual training data and testing on the validation to get the best parameters
def hyperparameter_search(X_train, y_train, X_val, y_val):
    c1_values = [0.01, 0.05, 0.1, 0.5]
    c2_values = [0.01, 0.05, 0.1, 0.5]
    max_iter_values = [100, 200, 300]

    best_f1 = 0
    best_params = {}

    # Generate all possible combinations for the 3 lists
    for c1, c2, max_iter in product(c1_values, c2_values, max_iter_values):
        crf = sklearn_crfsuite.CRF(
            algorithm='lbfgs', c1=c1, c2=c2,
            max_iterations=max_iter, all_possible_states=True
        )
        crf.fit(X_train, y_train)
        y_pred = crf.predict(X_val)

        micro_f1 = f1_score(y_val, y_pred, average='micro')

        print(f"c1={c1}, c2={c2}, max_iter={max_iter} — micro_f1={micro_f1:.4f}")

        if micro_f1 > best_f1:
            best_f1 = micro_f1
            best_params = {'c1': c1, 'c2': c2, 'max_iterations': max_iter}

    print(f"\nBest params: {best_params} with micro_f1={best_f1:.4f}")

# Load train, validation, and test data
with open("data/train.jsonl", encoding="utf-8") as file:
    train_data = [json.loads(line) for line in file]
with open("data/validation.jsonl", encoding="utf-8") as file:
    validation_data = [json.loads(line) for line in file]
with open("data/test.jsonl", encoding="utf-8") as file:
    test_data = [json.loads(line) for line in file]

# Prepare dataset
X_train = prepare_data_for_crf([record["tokens"] for record in train_data])
y_train = [record["ner_tags"] for record in train_data]
X_val = prepare_data_for_crf([record["tokens"] for record in validation_data])
y_val = [record["ner_tags"] for record in validation_data]
X_test = prepare_data_for_crf([record["tokens"] for record in test_data])
y_test = [record["ner_tags"] for record in test_data]

# Get the best hyperparameters using validation set (only run once to get values on line 140)
# hyperparameter_search(X_train, y_train, X_val, y_val)

# Initialize model and train it
crf = sklearn_crfsuite.CRF(algorithm='lbfgs', c1=0.01, c2=0.05, max_iterations=100, all_possible_states=True)

# Fit CRF model on train + validation data
train_start = time.time()
# Train the final model on train + validation now that the hyperparameters are chosen
crf.fit(X_train + X_val, y_train + y_val)
train_time = time.time() - train_start

predict_start = time.time()
y_pred = crf.predict(X_test)
predict_time = time.time() - predict_start
for avg in ['micro', 'macro', 'weighted']:
    precision = precision_score(y_test, y_pred, average=avg)
    recall = recall_score(y_test, y_pred, average=avg)
    f1 = f1_score(y_test, y_pred, average=avg)
    print(f"{avg} avg — precision: {precision:.3f}  recall: {recall:.3f}  f1: {f1:.3f}")

print(f"Training time: {train_time:.1f}s")
print(f"Inference time: {predict_time:.1f}s")

print("\nPer-entity results:")
print(classification_report(y_test, y_pred, digits=4))

# save predicted tags so the error analysis script can use them
os.makedirs("predictions", exist_ok=True)
predictions_path = os.path.join("predictions", "crf_test.jsonl")

with open(predictions_path, "w", encoding="utf-8") as file:
    for record, predicted_tags in zip(test_data, y_pred):
        line = {
            "id": record["id"],
            "tokens": record["tokens"],
            "pred_tags": list(predicted_tags),
        }
        file.write(json.dumps(line, ensure_ascii=False) + "\n")

print(f"Saved predictions to: {predictions_path}")