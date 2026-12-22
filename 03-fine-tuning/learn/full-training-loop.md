# Chapter 3 — Full PyTorch Training & Evaluation Loop

This file walks through everything performed in `full-training-loop.ipynb`: replacing Hugging Face's high-level `Trainer` API with a manual PyTorch training and evaluation loop to fine-tune `bert-base-uncased` on the GLUE MRPC paraphrase-detection dataset (`nyu-mll/glue`, config `"mrpc"`).

---

## 1. Installing the Required Libraries

```python
!pip install -q datasets evaluate transformers accelerate
```

* `!` runs a shell command from inside the notebook cell, and `-q` keeps `pip` output quiet.
* Installs the same four core libraries used in the `Trainer` notebook: `datasets`, `evaluate`, `transformers`, and `accelerate`.

---

## 2. Loading, Tokenizing, and Creating the Data Collator

```python
from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

raw_datasets = load_dataset("nyu-mll/glue", "mrpc")
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)


def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)


tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
```

* **Dataset loaded (`nyu-mll/glue`, `"mrpc"`):** Downloaded as three Parquet splits:
  * `train`: **3,668** examples (`649 kB`)
  * `validation`: **408** examples (`75.7 kB`)
  * `test`: **1,725** examples (`308 kB`)
* **Tokenizer files downloaded (`bert-base-uncased`):** `config.json` (`570 B`), `tokenizer_config.json` (`48.0 B`), `vocab.txt` (`232 kB`), and `tokenizer.json` (`466 kB`).
* **`tokenize_function` + `.map(..., batched=True)`:** Tokenizes each sentence pair across all three splits in batches with `truncation=True` and leaves padding out so each batch can be padded dynamically.
* **`DataCollatorWithPadding(tokenizer=tokenizer)`:** Will be passed directly to PyTorch's `DataLoader` as `collate_fn` so each batch is padded only to the longest sequence in that batch.
* **Notebook warnings explained:**
  * `Error while fetching HF_TOKEN secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'` — Happens when running Colab through VS Code because VS Code cannot read Colab UI Secrets.
  * `Warning: You are sending unauthenticated requests to the HF Hub...` — Non-fatal fallback notice. Public datasets and models like MRPC and `bert-base-uncased` still download and run normally without a token.

---

## 3. Preparing the Dataset Format for Pure PyTorch

When using `Trainer`, unused columns and data conversion are handled automatically. In a pure PyTorch loop, you have to format the dataset so every item matches what `model(**batch)` expects:

```python
tokenized_datasets = tokenized_datasets.remove_columns(["sentence1", "sentence2", "idx"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format("torch")
tokenized_datasets["train"].column_names
```

**Output:**

```python
['labels', 'input_ids', 'token_type_ids', 'attention_mask']
```

* **`remove_columns(["sentence1", "sentence2", "idx"])`:** Drops the raw string columns and row ID. Strings cannot be converted into PyTorch tensors, and `BertForSequenceClassification.forward()` does not accept `sentence1`, `sentence2`, or `idx`.
* **`rename_column("label", "labels")`:** Renames the ground-truth column to `labels`, which is the exact keyword argument Hugging Face models look for to compute loss automatically during a forward pass.
* **`set_format("torch")`:** Switches the dataset output format from plain Python lists to PyTorch tensors (`torch.Tensor`) whenever rows are accessed.
* Checking `tokenized_datasets["train"].column_names` confirms only the four columns expected by BERT remain.

---

## 4. Creating the `DataLoader`s and Inspecting a Batch

```python
from torch.utils.data import DataLoader

train_dataloader = DataLoader(
    tokenized_datasets["train"], shuffle = True, batch_size = 8, collate_fn = data_collator 
)
eval_dataloader = DataLoader(
    tokenized_datasets["validation"], batch_size = 8, collate_fn = data_collator
)
```

* **`DataLoader`** wraps a dataset into an iterable that yields mini-batches of size `8`:
  * `shuffle = True` is enabled on `train_dataloader` so the model sees training examples in a different random order each epoch (preventing updates from memorizing dataset order).
  * `shuffle` stays off (default `False`) on `eval_dataloader` because evaluation order does not affect accuracy or F1.
  * `collate_fn = data_collator` applies `DataCollatorWithPadding` as each group of 8 examples is assembled, padding shorter examples only up to the longest pair inside that specific batch.

### Sanity-Checking One Batch

```python
for batch in train_dataloader:
    break
{k: v.shape for k, v in batch.items()}
```

**Output:**

```python
{'labels': torch.Size([8]),
 'input_ids': torch.Size([8, 73]),
 'token_type_ids': torch.Size([8, 73]),
 'attention_mask': torch.Size([8, 73])}
```

* The `for ...: break` loop grabs just the first shuffled batch without iterating through the whole dataset.
* Every input sequence tensor (`input_ids`, `token_type_ids`, `attention_mask`) has shape `[8, 73]`—meaning 8 examples in the batch, padded to the longest example inside that batch (`73` tokens; other batches will have different second dimensions depending on their longest pair).
* `labels` has shape `[8]`, holding one integer class label (`0` or `1`) per sentence pair.

---

## 5. Instantiating the Model & Reading the Load Report

```python
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
```

* Downloads `model.safetensors` (`440 MB`, `199` weight tensors) from `bert-base-uncased` and constructs a `BertForSequenceClassification` model with a 2-output linear classification head (`num_labels=2`).
* **Understanding the `LOAD REPORT` printed in stderr:**
  * **`UNEXPECTED` (7 tensors safely ignored):**
    * `cls.predictions.bias`, `cls.predictions.transform.dense.weight`, `cls.predictions.transform.dense.bias`, `cls.predictions.transform.LayerNorm.weight`, `cls.predictions.transform.LayerNorm.bias` — BERT's original **Masked Language Modeling (MLM)** pretraining head.
    * `cls.seq_relationship.weight`, `cls.seq_relationship.bias` — BERT's original **Next Sentence Prediction (NSP)** pretraining head.
    * These are discarded because we are replacing pretraining tasks with sequence classification.
  * **`MISSING` (2 tensors newly initialized):**
    * `classifier.weight`, `classifier.bias` — the new linear classification head sitting on top of BERT. Because these parameters did not exist in the base `bert-base-uncased` checkpoint, they are initialized randomly and will be learned during fine-tuning.

---

## 6. Sanity-Checking One Forward Pass

```python
outputs = model(**batch)
print(outputs.loss, outputs.logits.shape)
```

**Output:**

```text
tensor(0.6218, grad_fn=<NllLossBackward0>) torch.Size([8, 2])
```

* `**batch` unpacks the dictionary into keyword arguments: `model(labels=..., input_ids=..., token_type_ids=..., attention_mask=...)`.
* Because `labels` is supplied, the model automatically computes **cross-entropy loss** internally (PyTorch's `CrossEntropyLoss` combines `log_softmax` and `NLLLoss`, which is why `grad_fn` displays `<NllLossBackward0>`).
* For a 2-class problem with an untrained random head, expected initial loss is roughly $-\ln(0.5) \approx 0.693$. Seeing `0.6218` confirms the forward pass and loss computation work properly before training starts.
* `outputs.logits.shape` is `torch.Size([8, 2])`: 8 sentence pairs in the batch, 2 raw class logits per pair.

---

## 7. Setting Up the Optimizer

```python
from torch.optim import AdamW

optimizer = AdamW(model.parameters(), lr=5e-5)
```

* **`AdamW`** (Adam with decoupled weight decay) is the standard optimizer for fine-tuning Transformer models—matching the default optimizer used internally by Hugging Face's `Trainer`.
* `model.parameters()` passes every trainable weight (both BERT's pretrained encoder weights and the newly initialized `classifier` head) to the optimizer.
* `lr=5e-5` (`0.00005`) sets a small initial learning rate appropriate for fine-tuning, large enough to adapt the classification head and encoder without destroying pretrained knowledge.

---

## 8. Setting Up the Learning Rate Scheduler

```python
from transformers import get_scheduler

num_epochs = 3
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)
print(num_training_steps)
```

**Output:**

```text
1377
```

* **Why `1377` steps:** The training split has `3,668` examples. With `batch_size = 8`, `3,668 / 8 = 458.5`, so there are `459` batches per epoch (the last batch holds the remaining 4 examples). Across `3` epochs: `3 × 459 = 1,377` total optimizer update steps.
* **`"linear"` schedule:** Decays the learning rate smoothly in a straight line from `5e-5` at step `0` down to `0` at step `1,377`, allowing larger adjustments early on and smaller, more stable refinements near the end of training.
* **`num_warmup_steps=0`:** Starts immediately at the peak learning rate (`5e-5`) without a ramp-up phase.

---

## 9. Moving the Model to GPU

```python
import torch

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)
device
```

**Output:**

```text
device(type='cuda')
```

* Checks whether a CUDA GPU is available and falls back to CPU only if not.
* `model.to(device)` moves all model parameters and buffers onto the GPU. Later inside the loops, every batch tensor must also be moved to this exact same `device`—PyTorch throws a runtime error if model weights live on CUDA while input tensors stay on CPU.

---

## 10. The Training Loop

```python
from tqdm.auto import tqdm

progress_bar = tqdm(range(num_training_steps))

model.train()
for epoch in range(num_epochs):
    for batch in train_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        progress_bar.update(1)
```

* **`tqdm.auto.tqdm(range(num_training_steps))`:** Displays a notebook-compatible progress bar tracking progress across all `1,377` steps.
* **`model.train()`:** Switches the model into training mode, which activates training-only behaviors like **dropout** (randomly zeroing a fraction of activations to reduce overfitting).
* **Outer loop (`for epoch in range(num_epochs)`):** Makes 3 full passes through the training dataset.
* **Inner loop (`for batch in train_dataloader`):** Executes the core PyTorch training cycle on every batch:
  1. `batch = {k: v.to(device) for k, v in batch.items()}` — moves `labels`, `input_ids`, `token_type_ids`, and `attention_mask` onto the GPU.
  2. `outputs = model(**batch)` — **forward pass**, running inputs through BERT and its classification head while building the autograd computation graph.
  3. `loss = outputs.loss` — extracts the scalar cross-entropy loss for this batch.
  4. `loss.backward()` — **backpropagation**, computing gradients of `loss` with respect to every trainable parameter and storing them in `.grad`.
  5. `optimizer.step()` — updates every weight using `AdamW` and the current learning rate.
  6. `lr_scheduler.step()` — advances the linear scheduler by one step, slightly lowering the learning rate for the next batch.
  7. `optimizer.zero_grad()` — clears `.grad` buffers. **Critical:** PyTorch *accumulates* (adds) gradients by default rather than overwriting them, so skipping this mixes gradients across batches.
  8. `progress_bar.update(1)` — ticks the progress bar forward by 1 step.

---

## 11. The Evaluation Loop

```python
import evaluate

metric = evaluate.load("glue", "mrpc")
model.eval()
for batch in eval_dataloader:
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        outputs = model(**batch)

    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    metric.add_batch(predictions=predictions, references=batch["labels"])

metric.compute()
```

**Output:**

```python
{'accuracy': 0.8480392156862745, 'f1': 0.8931034482758621}
```

* **`evaluate.load("glue", "mrpc")`:** Downloads the MRPC evaluation script from `evaluate`'s registry (using bare `"glue"`, not `"nyu-mll/glue"`).
* **`model.eval()`:** Switches the model into evaluation mode—disabling dropout so predictions are deterministic and use the full network.
* **`with torch.no_grad():`:** Disables gradient tracking during the forward pass. Because we are not calling `.backward()` during validation, PyTorch skips saving intermediate activations for autograd, reducing GPU memory usage and speeding up evaluation.
* **`torch.argmax(logits, dim=-1)`:** Converts each row's 2 raw class logits into the predicted class ID (`0` or `1`).
* **`metric.add_batch(...)`:** Stores the current batch's predictions and ground-truth `batch["labels"]` incrementally so the entire validation set does not need to be collected manually in memory.
* **`metric.compute()`:** Aggregates all accumulated validation batches (408 examples) and computes the final scores:
  * **Accuracy:** `0.8480` (**84.8%**)
  * **F1 score:** `0.8931` (**89.3%**)

---

## Side-by-Side: What the Manual Loop Replaced from `Trainer`

| Step | `Trainer` API (`03_fine_tuning_pretrained_model.ipynb`) | Manual PyTorch Loop (`full-training-loop.ipynb`) |
| :--- | :--- | :--- |
| Column & tensor prep | Handled automatically inside `Trainer` | Explicit `remove_columns`, `rename_column`, and `set_format("torch")` |
| Batching & shuffling | Built internally from `train_dataset` / `eval_dataset` | Explicit `DataLoader` objects with `shuffle`, `batch_size`, and `collate_fn` |
| GPU placement | Automatic | Explicit `model.to(device)` and `v.to(device)` per batch |
| Optimizer & LR schedule | Created from `TrainingArguments` | Explicit `AdamW` and `get_scheduler("linear", ...)` |
| Training mechanics | Hidden inside `trainer.train()` | Explicit `model.train()`, `backward()`, `step()`, `lr_scheduler.step()`, `zero_grad()` |
| Evaluation | `compute_metrics` callback + `eval_strategy="epoch"` | Explicit `model.eval()`, `torch.no_grad()`, `torch.argmax`, `metric.add_batch`, `metric.compute()` |