# Schema2SQL

### A compact text-to-SQL transformer built from first principles

Schema2SQL is an ML-systems project exploring how a small decoder-only language model can translate a database schema and a natural-language question into SQL. Instead of relying on a hosted model API, it implements the tokenizer, transformer, training pipeline, decoding, and evaluation harness in PyTorch.

**The honest status:** the code and tests are in place, but no completed benchmark results are available yet. Treat this as an experimental prototype—not a production SQL agent or a proven accuracy result.

## Why this project is interesting

Text-to-SQL is not just text generation: the model must use unfamiliar table and column names, produce syntactically valid SQL, and express the requested operation correctly. Schema2SQL makes those challenges inspectable in a compact codebase.

It is designed to investigate:

1. How a custom, small decoder-only transformer behaves on schema-conditioned SQL generation.
2. Whether optional next-token pretraining on SQL-related raw text is useful before supervised fine-tuning.
3. How exact-string accuracy differs from SQL validity and result-set agreement.

The implementation supports these experiments; their outcomes have **not** been measured in this repository yet.

## What is implemented

- **Tokenizer:** byte-level BPE with UTF-8 round-trip support and a serializable vocabulary.
- **Model:** tied-embedding decoder-only transformer with a modern RoPE/RMSNorm/SwiGLU configuration and a GPT-2-style architectural variant. The GPT-2-style option is implemented from scratch; it is **not** a pretrained GPT-2 checkpoint.
- **Training:** schema-held-out supervised fine-tuning, answer-only loss masking, and optional next-token pretraining on Gretel SQL-related text.
- **Decoding:** greedy inference with an optional per-layer key/value cache.
- **Evaluation:** normalized exact match, SQLite executability, and result-set comparison on a synthetic database.
- **Demo:** optional Gradio UI for entering a schema and question. It generates SQL but does not execute it against a database.
- **Tests:** four focused tests for tokenizer round-tripping, SFT masking, cached decoding equivalence, and tiny-batch overfitting.

## Quick start

Requires Python 3.10 or later. A CUDA GPU is recommended for the default model configuration.

```bash
cd Make_more_Transformer
python -m venv .venv
# Activate the virtual environment, then:
python -m pip install -e ".[dev,demo]"
pytest -q
```

Train the default supervised-from-scratch model:

```bash
python -m text2sql.train --output artifacts --seed 0 --steps 3000
```

Run a smaller model for a pipeline smoke run:

```bash
python -m text2sql.train --output artifacts --seed 0 \
  --d-model 128 --layers 2 --heads 4 --context-length 256 \
  --batch-size 4 --steps 100 --eval-examples 20
```

Enable the optional raw-text pretraining stage:

```bash
python -m text2sql.train --output artifacts-pretrained --seed 0 \
  --steps 3000 --pretrain-steps 3000
```

The training command downloads `b-mc2/sql-create-context`; the pretraining option also downloads `gretelai/synthetic_text_to_sql`. A successful run saves the tokenizer, model weights, model configuration, JSON metrics and failure examples, and plots in the selected output directory. Launch the demo after training with the default output path:

```bash
python demo.py
```

## Evaluation design

### Data split

Examples are deterministically assigned to train, validation, or test according to a CRC32 bucket of the exact schema text. This keeps identical schema strings in one partition and is stronger than a random row split. It does **not** guarantee that semantically equivalent schemas with different formatting are separated.

For optional pretraining, Gretel training rows whose normalized SQL matches a primary validation or test query are filtered out. This is a useful exact-query overlap check, not a proof that the pretraining corpus contains no semantically related examples.

### Metrics

| Metric | What it checks |
|---|---|
| Exact match | Normalized prediction equals the reference SQL text. |
| Valid SQL | The prediction executes in SQLite against the example schema. |
| Execution match | Prediction and reference return the same rows; row order is considered when the reference contains `ORDER BY`. |

The evaluator populates a **synthetic** SQLite database using literals from the reference query plus filler values. This makes evaluation repeatable and can expose obvious query mistakes, but it does not reproduce real database contents, distributions, or foreign-key relationships. Execution match should therefore be treated as a diagnostic—not proof of semantic correctness.

## Results

No experiment output was available when this README was written. Do not infer results from the model configuration or test suite.

| Condition | Parameters | Exact match | Valid SQL | Execution match |
|---|---:|---:|---:|---:|
| Custom transformer, supervised from scratch | Pending run | Pending run | Pending run | Pending run |
| Custom transformer, raw-text pretraining + supervised fine-tuning | Pending run | Pending run | Pending run | Pending run |

After training, inspect `artifacts/results.json` and update this table with the actual configuration, seed, sample size, and measured values. The code also generates `training_loss.png` and `test_metrics.png` in the output directory; these plots are not included until a run has produced them.

### Important comparison caveat

The current CLI uses different supervised fine-tuning learning rates for scratch and pretrained runs (`8e-4` and `8e-5`, respectively). Also, the pretrained run trains BPE using Gretel documents, while the scratch run currently trains BPE only on the supervised training examples. Consequently, the two commands do **not** isolate the effect of pretrained model weights. Treat their comparison as exploratory unless the tokenizer data and fine-tuning setup are matched or properly tuned and reported.

The suggested `T5-small` external baseline is **not implemented yet**. Do not include it in a results comparison until it has been trained and evaluated on the same held-out split with a clearly stated protocol.

## Failure analysis

Each successful run records up to 25 examples where predicted SQL is invalid or returns different rows from the reference in `results.json` under `metrics.failure_cases`. The current evaluator does not reliably distinguish wrong literals, aggregates, joins, or ordering clauses. Inspect the examples and add a careful taxonomy before claiming particular error patterns.

## Portfolio framing

**One-sentence pitch:**
> I built a compact text-to-SQL model end-to-end—from byte-level tokenization and transformer training to schema-held-out, execution-based evaluation—and designed experiments to study pretraining and SQL-generation failure modes.

**Resume bullet before benchmark results exist:**

> Built Schema2SQL, a PyTorch text-to-SQL research prototype with a custom byte-level BPE tokenizer, decoder-only transformer, prompt-masked fine-tuning, optional raw-text pretraining, KV-cached decoding, and a schema-held-out SQLite evaluation harness.

After running the experiments, strengthen the bullet with the actual parameter count, test set size, seed count, exact-match/validity/execution results, and a measured baseline. Avoid saying “improved accuracy” or quoting percentages until those numbers are reproducible.

## Safety and scope

The demo only generates SQL. It does not connect to, or execute queries against, a real database. Model output is untrusted; review and validate it before using it anywhere.
