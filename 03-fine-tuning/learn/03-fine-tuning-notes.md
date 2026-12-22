# Chapter 3 — Fine-Tuning a Pretrained Model (`Trainer` API)

This file walks through everything performed in `03_fine_tuning_pretrained_model.ipynb`: loading the GLUE MRPC paraphrase-detection dataset, preprocessing sentence pairs with a BERT tokenizer, applying dynamic padding, fine-tuning `bert-base-uncased` using Hugging Face's `Trainer` API, and evaluating predictions with accuracy and F1.

---

## 1. Installing the Required Libraries

```python
!pip install -q datasets evaluate transformers accelerate
```

* The `!` prefix tells the notebook cell to execute a shell command rather than Python code.
* `-q` runs `pip` in quiet mode so installation output stays concise.
* **What each library handles:**
  * `datasets`: downloading, inspecting, caching, and transforming datasets (backed by Apache Arrow).
  * `evaluate`: loading standardized benchmark metrics (such as accuracy, F1, and GLUE task evaluators).
  * `transformers`: loading pretrained tokenizers, model architectures, `DataCollatorWithPadding`, `TrainingArguments`, and `Trainer`.
  * `accelerate`: device management, distributed/mixed-precision support, and execution utilities required by `Trainer`.

---

## 2. Checking GPU (CUDA) Availability

```python
import torch

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
```

* `torch.cuda.is_available()` returns `True` if PyTorch detects an NVIDIA CUDA-compatible GPU in the runtime (such as a Colab GPU) and `False` if the notebook is running only on CPU.
* `torch.cuda.get_device_name(0)` prints the name of the first GPU (index `0`). Fine-tuning Transformer models like BERT relies heavily on parallel matrix multiplications, which are far faster on a GPU than on a CPU.

---

## 3. Loading and Inspecting the Dataset

```python
from datasets import load_dataset

raw_datasets = load_dataset("nyu-mll/glue", "mrpc")
raw_datasets
```

* `load_dataset("nyu-mll/glue", "mrpc")` downloads and caches the **MRPC (Microsoft Research Paraphrase Corpus)** subset of the GLUE benchmark.
* The first argument (`"nyu-mll/glue"`) is the full `owner/repo` Hugging Face Hub dataset identifier (used instead of the bare shorthand `"glue"` so newer versions of `datasets` / `huggingface_hub` resolve the Hub URI cleanly).
* The second argument (`"mrpc"`) selects the specific task configuration inside GLUE. MRPC consists of pairs of sentences labeled as either paraphrases of each other or not.
* `raw_datasets` is a `DatasetDict` containing three splits: `"train"`, `"validation"`, and `"test"`.

```python
raw_train_dataset = raw_datasets["train"]
raw_train_dataset[0]
```

* Indexing `raw_datasets["train"]` selects the training split, and `[0]` returns the first example as a Python dictionary containing four keys:
  * `sentence1`: first sentence (string).
  * `sentence2`: second sentence (string).
  * `label`: integer class label (`0` or `1`).
  * `idx`: unique integer row ID from the original dataset.

```python
raw_train_dataset.features
```

* `.features` displays the schema (column names and data types) of the dataset.
* Specifically, the `label` column is stored as a `ClassLabel` feature rather than a plain integer, which maps integer values to human-readable class names:
  * `0` → `not_equivalent` (the two sentences do not mean the same thing).
  * `1` → `equivalent` (the two sentences are paraphrases).

```python
raw_train_dataset[15]
```

```python
raw_validation_dataset = raw_datasets["validation"]
raw_validation_dataset[87]
```

* These two cells manually spot-check specific rows from the training split (index `15`) and the validation split (index `87`) to inspect real sentence pairs alongside their integer labels before preprocessing.

---

## 4. Preprocessing Text with the Tokenizer

Models cannot process raw text strings; text must be converted into numerical token IDs matching the exact vocabulary and rules the pretrained model was trained with.

### Loading the Tokenizer and Tokenizing Separately

```python
from transformers import AutoTokenizer

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
tokenized_sentences_1 = tokenizer(list(raw_datasets["train"]["sentence1"]))
tokenized_sentences_2 = tokenizer(list(raw_datasets["train"]["sentence2"]))
```

* `checkpoint = "bert-base-uncased"` selects the model checkpoint. `"uncased"` means the tokenizer lowercases all text and strips accents before splitting words into subword tokens (using WordPiece).
* `AutoTokenizer.from_pretrained(checkpoint)` automatically downloads the tokenizer configuration and vocabulary associated with `bert-base-uncased` and instantiates the matching tokenizer class.
* `list(...)` is wrapped around `raw_datasets["train"]["sentence1"]` and `["sentence2"]` because newer versions of `datasets` return a lazy `Column` object when indexing a column directly, while `transformers` tokenizers require a `str` or plain Python `list` input.
* **Why separate calls are not enough:** Tokenizing `sentence1` and `sentence2` independently produces two unrelated sequences. For a paraphrase-detection task, BERT needs to read *both* sentences together in a single sequence so its self-attention layers can directly compare words across the pair.

### Tokenizing a Pair of Sentences Together

```python
inputs = tokenizer("This is the first sentence.", "This is the second sentence.")
inputs
```

Passing both sentences as positional arguments tells the tokenizer to pack them into a single model input dictionary containing three keys:

* `input_ids`: the numeric vocabulary IDs for the combined sequence formatted as `[CLS] sentence1 [SEP] sentence2 [SEP]`.
* `token_type_ids`: binary segment markers telling BERT which sentence each token belongs to — `0` for tokens from the first sentence (including `[CLS]` and the first `[SEP]`), and `1` for tokens from the second sentence (including the final `[SEP]`). Not every Transformer architecture uses `token_type_ids`, but BERT was pretrained with them to distinguish sentence pairs.
* `attention_mask`: a list of `1`s and `0`s indicating which tokens are real (`1`) and which are padding (`0`) so self-attention ignores padded positions.

### Decoding IDs Back to Tokens

```python
tokenizer.convert_ids_to_tokens(inputs["input_ids"])
```

* `convert_ids_to_tokens` maps each integer ID back to its exact string token in the vocabulary (rather than merging everything back into a plain sentence).
* This reveals the special tokens the tokenizer automatically inserted:
  * `[CLS]` at the start (whose final hidden state represents the full sentence pair for classification).
  * `[SEP]` after the first sentence and at the end of the second sentence to mark boundaries.
  * Lowercased words and punctuation separated into individual WordPiece tokens.

---

## 5. Tokenizing the Entire Dataset

### Direct Tokenization (Whole Split in RAM)

```python
tokenized_dataset = tokenizer(list(
    raw_datasets["train"]["sentence1"]),
    list(raw_datasets["train"]["sentence2"]),
    padding = True,
    truncation = True,
)
```

* This call tokenizes every sentence pair in the `"train"` split in one shot:
  * `list(...)` converts each dataset column into a plain Python list of strings.
  * `padding = True` pads every example in the split to the length of the **longest sentence pair in the entire split**.
  * `truncation = True` cuts off any sequence longer than the model's maximum supported length (`512` tokens for BERT).
* **Drawbacks of this approach:**
  * Returns a regular Python dictionary that loads the entire tokenized split into RAM at once.
  * Wastes compute and memory by padding short pairs up to the global maximum length of the dataset instead of only the length of the current batch.

### Batched Mapping with `Dataset.map()` (Recommended Approach)

```python
def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation = True)
```

```python
tokenized_datasets = raw_datasets.map(tokenize_function, batched = True)
tokenized_datasets
```

* `tokenize_function` takes an example (or batch dictionary when `batched=True`) and returns the tokenizer's output dictionary (`input_ids`, `token_type_ids`, `attention_mask`).
* `truncation = True` stays enabled so no sequence exceeds BERT's maximum length.
* `padding` is **intentionally omitted** here so every example keeps its natural length until batch creation (enabling dynamic padding later).
* `raw_datasets.map(tokenize_function, batched = True)` applies the function across **all splits** (`train`, `validation`, `test`) and returns a new `DatasetDict` with the original columns (`sentence1`, `sentence2`, `label`, `idx`) preserved alongside the newly added `input_ids`, `token_type_ids`, and `attention_mask` columns.
* **Why `batched = True` matters:**
  * Processes multiple examples at once using the Rust-backed fast tokenizer's multithreading, making tokenization substantially faster.
  * Inside `tokenize_function`, `example["sentence1"]` and `example["sentence2"]` are already plain Python `list`s, so manual `list(...)` conversion is not needed.
  * Because `map` stays backed by Apache Arrow, results are cached on disk instead of duplicating the entire dataset in RAM.

---

## 6. Dynamic Padding with `DataCollatorWithPadding`

A **collate function** takes a list of individual dataset samples and combines them into a single rectangular batch tensor that the model can process in parallel.

```python
from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
```

* `DataCollatorWithPadding` implements **dynamic padding**: instead of padding every example in the dataset to the single global maximum length, it pads each batch only to the length of the **longest sequence inside that specific batch**.
* It requires `tokenizer=tokenizer` so it knows which padding token ID (`pad_token_id`) the model expects, which side to pad on (right or left), and how to construct matching `attention_mask` and `token_type_ids` entries.

### Testing Dynamic Padding on an 8-Sample Batch

```python
samples = tokenized_datasets["train"][:8]
samples = {k: v for k, v in samples.items() if k not in ["idx", "sentence1", "sentence2"]}
[len(x) for x in samples["input_ids"]]
```

* `tokenized_datasets["train"][:8]` slices the first 8 training examples.
* The dictionary comprehension removes `"idx"`, `"sentence1"`, and `"sentence2"` because raw string columns cannot be turned into numeric tensors, and `idx` is not an input to the model.
* `[len(x) for x in samples["input_ids"]]` prints the individual token lengths of those 8 samples, showing varying lengths (between 32 and 67 in the course example).

```python
batch = data_collator(samples)
{k: v.shape for k, v in batch.items()}
```

* Calling `data_collator(samples)` pads all 8 examples up to the maximum length found inside this batch (67 in the example), inserts `0`s into `attention_mask` for the padded positions, converts the lists into PyTorch tensors, and maps `label` to `labels`.
* Checking `{k: v.shape for k, v in batch.items()}` verifies that `input_ids`, `token_type_ids`, and `attention_mask` all share the uniform 2D shape `(8, max_len_in_batch)` while `labels` is a 1D tensor of shape `(8,)`.

---

## 7. Training with the `Trainer` API

### Defining Training Hyperparameters

```python
from transformers import TrainingArguments

training_args = TrainingArguments("test-trainer")
```

* `TrainingArguments` stores every hyperparameter and runtime configuration used by `Trainer` (learning rate, batch size, number of epochs, weight decay, logging frequency, checkpoint saving, etc.).
* The single positional argument `"test-trainer"` sets `output_dir`, the folder where the trainer saves model checkpoints and training artifacts. All other settings use library defaults (for example, 3 training epochs, learning rate `5e-5`, and per-device train batch size `8`).

### Loading the Pretrained Model with a Classification Head

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
```

* Unlike `AutoModel` (which returns raw hidden states), `AutoModelForSequenceClassification` loads BERT's pretrained encoder weights and attaches a **sequence classification head** (a linear layer) on top.
* `num_labels=2` sizes that final output layer to produce 2 raw scores (logits) per sentence pair—one for `not_equivalent` (`0`) and one for `equivalent` (`1`).
* When loading from `bert-base-uncased`, BERT's original pretraining heads (masked language modeling and next-sentence prediction) are discarded because they are not needed here, and the new classification head weights are initialized randomly so they can be learned during fine-tuning.

### Creating the `Trainer` and Running Fine-Tuning

```python
from transformers import Trainer

trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
)
```

* `model`: the BERT classification model to fine-tune.
* `training_args`: the `TrainingArguments` configuration created above.
* `train_dataset`: the tokenized training split. `Trainer` automatically ignores dataset columns that the model's `forward` method does not accept (such as `sentence1`, `sentence2`, and `idx`), so no manual column removal is needed here.
* `eval_dataset`: the tokenized validation split reserved for evaluation.
* `data_collator`: the `DataCollatorWithPadding` instance that dynamically pads each batch during training and evaluation.
* `processing_class=tokenizer`: passes the tokenizer to `Trainer` (this replaces the older `tokenizer=` argument). When `processing_class` is set to a tokenizer, `Trainer` automatically uses `DataCollatorWithPadding` as its default collator, meaning `data_collator=data_collator` is optional here.

```python
#to fine tune we just need to call the train method of the trainer object. This will start the training process using the specified model, training arguments, datasets, data collator, and tokenizer. (it will take some time)
trainer.train()
```

* `trainer.train()` executes the entire fine-tuning loop automatically: moving tensors to the GPU, looping over epochs and shuffled batches, running forward passes, computing cross-entropy loss between logits and labels, backpropagating gradients, stepping the optimizer (`AdamW`) and learning-rate scheduler, clearing gradients, and saving checkpoints to `"test-trainer"`.

---

## 8. Manual Evaluation After Training

```python
predictions = trainer.predict(tokenized_datasets["validation"])
print(predictions.predictions.shape, predictions.label_ids.shape)
```

* `trainer.predict(...)` runs the fine-tuned model in evaluation mode over the entire validation split and returns a `PredictionOutput` named tuple with three fields:
  * `predictions`: a 2D NumPy array of raw unnormalized model **logits**, shaped `(num_validation_examples, 2)`.
  * `label_ids`: a 1D NumPy array of the true ground-truth labels (`0` or `1`), shaped `(num_validation_examples,)`.
  * `metrics`: a dictionary containing summary values like validation loss and runtime speed.

```python
import numpy as np

preds = np.argmax(predictions.predictions, axis=-1)
```

* Raw logits are arbitrary real numbers rather than class IDs.
* `np.argmax(..., axis=-1)` selects the index of the larger logit along the last axis (index `0` vs. index `1`) for each example, converting the `(num_validation_examples, 2)` logit matrix into a 1D array of predicted class labels (`0` or `1`).
* Applying SoftMax beforehand is unnecessary when only the predicted class is needed because SoftMax is strictly order-preserving (the largest logit always becomes the highest probability).

```python
import evaluate

metric = evaluate.load("glue", "mrpc")
metric.compute(predictions=preds, references=predictions.label_ids)
```

* `evaluate.load("glue", "mrpc")` loads the official MRPC evaluation metric. Note that `evaluate.load` uses the bare `"glue"` name rather than `"nyu-mll/glue"`, because `evaluate` resolves metrics from its own metric registry rather than the dataset repository namespace.
* `metric.compute(predictions=preds, references=predictions.label_ids)` compares the predicted class labels against the true validation labels and returns a dictionary with two metrics:
  * `accuracy`: proportion of total pairs classified correctly.
  * `f1`: harmonic mean of precision and recall, which balances false positives and false negatives (especially useful on MRPC because the two classes are not perfectly 50/50).

---

## 9. Automatic Per-Epoch Evaluation with `compute_metrics`

Without `compute_metrics`, `trainer.train()` only tracks training loss (and, if evaluation is enabled, validation loss). Wrapping the evaluation steps into a function lets `Trainer` compute accuracy and F1 automatically during training.

```python
def compute_metrics(eval_preds):
    metric = evaluate.load("glue", "mrpc")
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)
```

* `eval_preds` is an `EvalPrediction` object (a 2-element tuple containing `(logits, labels)`).
* `logits, labels = eval_preds` unpacks the raw logit array and the true label array.
* `np.argmax(logits, axis=-1)` converts logits into predicted class IDs (`0` or `1`).
* Returns the dictionary produced by `metric.compute(...)` (`{"accuracy": ..., "f1": ...}`), which `Trainer` logs directly in its training table.

```python
training_args = TrainingArguments("test-trainer", eval_strategy="epoch")
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

trainer = Trainer(
    model,
    training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)
```

```python
trainer.train()
```

* `eval_strategy="epoch"` instructs `Trainer` to run evaluation on `eval_dataset` automatically at the end of every epoch.
* **`model` is re-instantiated from `checkpoint` on purpose:** calling `trainer.train()` on the previous `model` variable would resume training weights that were already fine-tuned in section 7 instead of starting cleanly from the original pretrained `bert-base-uncased` weights.
* Passing `compute_metrics=compute_metrics` wires the custom evaluation function into the `Trainer` so each epoch outputs validation loss together with `accuracy` and `f1`.