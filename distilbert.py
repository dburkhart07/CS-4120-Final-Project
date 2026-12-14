import json
import time
from pathlib import Path

import numpy as np
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

BATCH_SIZE =16
SEED= 42

# each run changes one thing from the run before it so we can see what helped
# the first run is the setup from the proposal
EXPERIMENTS =[
    {"model_name": "distilbert-base-uncased", "epochs":2, "learning_rate": 2e-5},
    # cased keeps capitalization which is a big hint for names
    {"model_name" : "distilbert-base-cased", "epochs": 2,"learning_rate": 2e-5},

    {"model_name": "distilbert-base-cased","epochs": 3, "learning_rate":2e-5},
    { "model_name": "distilbert-base-cased", "epochs": 3, "learning_rate": 5e-5 },
]

BASE_DIR= Path(__file__).resolve().parent

def load_split(name):

    with open(BASE_DIR / "data" / f"{name}.jsonl", encoding="utf-8") as file:
        records=[]

        for line in file:
            records.append(json.loads(line))
    return records


train_data = load_split("train")
validation_data = load_split( "validation")

test_data = load_split("test")

# build the label list from the training tags
labels =[]

for record in train_data:
    for tag in record["ner_tags"]:
        if tag not in labels:

            labels.append(tag)

labels.sort()

label2id = {}
id2label= {}

for i in range(len(labels)):

    label2id[labels[i]] = i
    id2label[i] = labels[i]


# turns words into distilbert tokens and lines the labels up with them
# distilbert uses wordpiece (subword) tokens so one word can turn into a few tokens
# only the first subword keeps the word's tag, the rest get -100 so the loss skips them
def tokenize_and_align(batch, tokenizer):

    encoded = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True)

    all_labels = []

    for i, tags in enumerate(batch["ner_tags"]):
        aligned = []

        previous_word=None
        for word_id in encoded.word_ids(batch_index=i):

            if word_id is None or word_id == previous_word:
                aligned.append(-100)
            else:
                aligned.append(label2id[tags[word_id]])

            previous_word = word_id
        all_labels.append(aligned)


    encoded["labels"] = all_labels
    return encoded


# turns the sentences into model inputs like token ids + aligned labels
def to_dataset(records, tokenizer):

    dataset = Dataset.from_list(records)
    return dataset.map(
        tokenize_and_align,
        batched=True,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
    )


#changes model output back into tag names so seqeval can read them
def to_tag_sequences(logits, label_ids):

    #turn model output back into one tag per word
    predictions= np.argmax(logits, axis=-1)
    true_tags = []
    pred_tags =[]
    for row in range(len(label_ids)):
        sentence_true = []
        sentence_pred=[]
        for col in range( len(label_ids[row])):

            if label_ids[row][col] ==-100:
                continue
            sentence_true.append(id2label[label_ids[row][col]])
            sentence_pred.append(id2label[predictions[row][col]])

        true_tags.append(sentence_true)
        pred_tags.append(sentence_pred)
    return true_tags, pred_tags


#  the trainer calls compute_metrics to get precision recall and f1
def compute_metrics(eval_pred):
    logits, label_ids= eval_pred

    true_tags, pred_tags =to_tag_sequences(logits, label_ids)

    return {

        "precision": precision_score(true_tags, pred_tags),
        "recall" : recall_score(true_tags, pred_tags),
        "f1": f1_score(true_tags, pred_tags),
    }


# fine-tunes one setup and scores it on the validation (dev) set
# the test set is not used here so it does not affect which setup we pick
# final=True trains on train + validation together and skips the validation scores
def run_experiment(experiment, final=False):

    # same seed every run so the new classifier layer starts the same way
    set_seed( SEED)

    tokenizer =AutoTokenizer.from_pretrained(experiment["model_name"])


    if final:
        # validation was only used to pick the setup so now it can be extra training data
        train_dataset = to_dataset(train_data + validation_data,tokenizer)
        validation_dataset= None
    else:
        train_dataset = to_dataset(train_data,tokenizer)
        validation_dataset=to_dataset(validation_data, tokenizer)

    # pretrained encoder + a linear classifier head on every token
    # all the weights get updated (fine-tuning), not just the head
    model= AutoModelForTokenClassification.from_pretrained(
        experiment["model_name"], num_labels = len(labels), id2label=id2label, label2id =label2id
    )

    # settings for how the model gets trained
    training_args= TrainingArguments(
        output_dir = "distilbert-output",
        num_train_epochs=experiment["epochs"],
        learning_rate=experiment["learning_rate"],

        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size =BATCH_SIZE,
        eval_strategy="no" if final else "epoch",
        save_strategy ="no",
        logging_steps = 100,
        report_to="none",
    )

    # the trainer runs the training loop for us
    trainer =Trainer(
        model =model,
        args =training_args,
        train_dataset = train_dataset,
        eval_dataset = validation_dataset,
        data_collator = DataCollatorForTokenClassification(tokenizer),
        compute_metrics = compute_metrics,
    )

    # train and check validation scores after each epcoh
    start = time.time()
    trainer.train()
    train_time = time.time()-start

    result = {
        "model_name" : experiment["model_name"],
        "epochs": experiment["epochs"],
        "learning_rate":experiment["learning_rate"],
        "training_time": train_time,
    }

    # the final model has no validation set left to score on
    if not final:
        validation_metrics =trainer.evaluate()

        result["validation_precision"]= validation_metrics["eval_precision"]
        result["validation_recall"] = validation_metrics["eval_recall"]
        result["validation_f1"] =validation_metrics["eval_f1"]

    return trainer,tokenizer, result


# run every setup and keep the one with the best validation f1
results =[]
best_result= None

for experiment in EXPERIMENTS:

    print(f"\nrunning {experiment}")
    trainer, tokenizer, result= run_experiment( experiment)
    results.append(result)


    print(f"validation f1: {result['validation_f1']:.4f}")
    print( f"training time: {result['training_time']:.1f}s")

    if best_result is None or result["validation_f1"] >best_result["validation_f1"]:
        best_result = result


print("\nvalidation results for every setup")

for result in results:

    print(result)

print(f"\nbest setup: {best_result['model_name']}, {best_result['epochs']} epochs, lr {best_result['learning_rate']}" )


# retrain the best setup on train + validation to get the most data for the final model
print("\ntraining final model on train + validation")
final_trainer, final_tokenizer, final_result= run_experiment(best_result, final=True)


# run the final model on the test set once
test_dataset= to_dataset(test_data, final_tokenizer)

start= time.time()
output =final_trainer.predict(test_dataset)
inference_time = time.time() - start

print( "\ntest results")

print(f"precision: {output.metrics['test_precision']:.4f}")
print(f"recall: {output.metrics['test_recall']:.4f}")
print(f"f1: {output.metrics['test_f1']:.4f}")

print(f"training time: {final_result['training_time']:.1f}s" )
print(f"inference time: {inference_time:.1f}s")

true_tags, pred_tags = to_tag_sequences(output.predictions, output.label_ids)
print("\nper entity results")
print(classification_report(true_tags, pred_tags, digits=4))


# save one predicted tag per word so the error analysis can use them
output_dir= BASE_DIR / "predictions"
output_dir.mkdir(exist_ok =True)
predictions_path = output_dir/ "distilbert_test.jsonl"

with predictions_path.open("w", encoding= "utf-8") as file:
    for record, predicted_tags in zip(test_data,pred_tags):

        # every word should have a tag unless a sentence got cut off by truncation
        if len(predicted_tags) != len( record["tokens"]):

            raise ValueError(f"tag count does not match word count for {record['id']}")

        line ={
            "id": record["id"],
            "tokens" : record["tokens"],
            "pred_tags":predicted_tags,
        }
        file.write(json.dumps(line, ensure_ascii=False) +"\n")

print(f"saved predictions to: {predictions_path}" )
