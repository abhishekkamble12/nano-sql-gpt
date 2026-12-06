"""Dataset preparation, training, evaluation, and artifact generation."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ModelConfig, Text2SQLModel, generate
from .tokenizer import BPE


@dataclass
class Example:
    question: str
    schema: str
    sql: str


def normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").lower().replace('"', "'")
    sql = re.sub(r"\s+", " ", sql)
    return re.sub(r"\s*([(),=<>])\s*", r"\1", sql)


def schema_bucket(example: Example) -> int:
    return zlib.crc32(example.schema.encode("utf-8")) % 100


def split_by_schema(
    examples: Sequence[Example],
) -> tuple[list[Example], list[Example], list[Example]]:
    train = [example for example in examples if schema_bucket(example) < 90]
    validation = [example for example in examples if 90 <= schema_bucket(example) < 95]
    test = [example for example in examples if schema_bucket(example) >= 95]
    train_schemas = {example.schema for example in train}
    heldout_schemas = {example.schema for example in validation + test}
    if train_schemas & heldout_schemas:
        raise RuntimeError("schema-level split leaked schemas across partitions")
    return train, validation, test


def prompt_text(schema: str, question: str) -> str:
    return f"Schema: {schema}\nQuestion: {question}\nSQL:"


def encode_example(
    example: Example, tokenizer: BPE
) -> tuple[list[int], list[int]]:
    prompt = tokenizer.encode(prompt_text(example.schema, example.question))
    answer = tokenizer.encode(" " + example.sql.strip()) + [tokenizer.eos_id]
    return prompt, answer


class SFTData:
    """Tokenized examples and prompt-masked batches for supervised fine-tuning."""

    def __init__(
        self,
        examples: Sequence[Example],
        tokenizer: BPE,
        context_length: int,
        batch_size: int,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        encoded = [encode_example(example, tokenizer) for example in examples]
        self.examples = [
            item for item in encoded if len(item[0]) + len(item[1]) <= context_length + 1
        ]
        self.dropped = len(encoded) - len(self.examples)
        self.batch_size = batch_size
        self.random = random.Random(seed)
        self.order: list[int] = []

    @staticmethod
    def collate(
        items: Sequence[tuple[list[int], list[int]]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not items:
            raise ValueError("cannot collate an empty batch")
        if any(not prompt or not answer for prompt, answer in items):
            raise ValueError("each example must contain prompt and answer tokens")

        max_length = max(len(prompt) + len(answer) for prompt, answer in items) - 1
        inputs = torch.zeros((len(items), max_length), dtype=torch.long)
        labels = torch.full((len(items), max_length), -100, dtype=torch.long)
        for row, (prompt, answer) in enumerate(items):
            token_ids = prompt + answer
            token_labels = [-100] * len(prompt) + answer
            sequence_length = len(token_ids) - 1
            inputs[row, :sequence_length] = torch.tensor(token_ids[:-1])
            labels[row, :sequence_length] = torch.tensor(token_labels[1:])
        return inputs, labels

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.examples:
            raise ValueError("no examples fit in the configured context length")
        while len(self.order) < self.batch_size:
            self.order = list(range(len(self.examples)))
            self.random.shuffle(self.order)
            if len(self.examples) < self.batch_size:
                self.order *= (self.batch_size + len(self.examples) - 1) // len(self.examples)
        indices = [self.order.pop() for _ in range(self.batch_size)]
        return self.collate([self.examples[index] for index in indices])

    def sequential_batches(self, limit: int = 1000) -> list[tuple[torch.Tensor, torch.Tensor]]:
        selected = self.examples[:limit]
        return [
            self.collate(selected[index : index + self.batch_size])
            for index in range(0, len(selected), self.batch_size)
        ]


def window_batch(
    data: torch.Tensor, batch_size: int, context_length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(data) <= context_length:
        raise ValueError("training token stream must be longer than context_length")
    starts = torch.randint(
        0, len(data) - context_length, (batch_size,), generator=generator
    )
    inputs = torch.stack([data[start : start + context_length] for start in starts])
    targets = torch.stack(
        [data[start + 1 : start + context_length + 1] for start in starts]
    )
    return inputs, targets


def _learning_rate(step: int, total: int, peak: float, warmup: int = 100) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate_loss(
    model: Text2SQLModel,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    token_count = 0
    try:
        for inputs, labels in batches:
            logits, _ = model(inputs.to(device))
            total_loss += F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                labels.to(device).reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
            token_count += int((labels != -100).sum().item())
    finally:
        model.train(was_training)
    if not token_count:
        raise ValueError("validation batches contain no unmasked target tokens")
    return total_loss / token_count


def fit(
    model: Text2SQLModel,
    get_batch: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    learning_rate: float,
    validation_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    eval_every: int = 100,
) -> list[dict[str, float | int]]:
    if steps < 1 or eval_every < 1:
        raise ValueError("steps and eval_every must be positive")
    decay = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )
    history: list[dict[str, float | int]] = []
    validation_batches = list(validation_batches)
    interval_loss = 0.0
    interval_steps = 0
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, steps, learning_rate)
        inputs, labels = get_batch()
        logits, _ = model(inputs.to(device))
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.to(device).reshape(-1),
            ignore_index=-100,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        interval_loss += float(loss.item())
        interval_steps += 1
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            record = {
                "step": step + 1,
                "train_loss": interval_loss / interval_steps,
                "validation_loss": evaluate_loss(model, validation_batches, device),
            }
            history.append(record)
            print(
                f"step {step + 1}/{steps} "
                f"train={record['train_loss']:.4f} "
                f"val={record['validation_loss']:.4f}"
            )
            interval_loss = 0.0
            interval_steps = 0
    return history


def _make_synthetic_db(schema: str, gold_sql: str) -> sqlite3.Connection | None:
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(schema)
        rng = random.Random(zlib.crc32(gold_sql.encode("utf-8")))
        strings = re.findall(r"'([^']*)'", gold_sql) + ["a", "b", "c"]
        numbers = [
            float(value) if "." in value else int(value)
            for value in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", gold_sql)
        ]
        numbers += [value + delta for value in numbers for delta in (-1, 1)]
        numbers += [0, 1, 2, 3]
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        for (table_name,) in tables:
            quoted_name = table_name.replace('"', '""')
            columns = connection.execute(f'PRAGMA table_info("{quoted_name}")').fetchall()
            if not columns:
                continue
            placeholders = ",".join("?" for _ in columns)
            for _ in range(15):
                values = [
                    rng.choice(numbers)
                    if re.search(r"INT|REAL|FLOA|DOUB|NUM|DEC", (column[2] or "").upper())
                    else rng.choice(strings)
                    for column in columns
                ]
                connection.execute(
                    f'INSERT INTO "{quoted_name}" VALUES ({placeholders})', values
                )
        return connection
    except sqlite3.Error:
        connection.close()
        return None


def _run_sql(connection: sqlite3.Connection, sql: str) -> list[tuple] | None:
    try:
        return connection.execute(sql).fetchall()
    except sqlite3.Error:
        return None


def evaluate(
    model: Text2SQLModel,
    examples: Sequence[Example],
    tokenizer: BPE,
    limit: int = 500,
) -> dict[str, object]:
    selected = random.Random(0).sample(examples, min(limit, len(examples)))
    exact_matches = valid = execution_matches = evaluated = 0
    failures: list[dict[str, str]] = []
    for example in selected:
        prompt = tokenizer.encode(prompt_text(example.schema, example.question))
        prediction = tokenizer.decode(
            generate(model, prompt, tokenizer.eos_id, max_new_tokens=160)
        ).strip()
        exact_matches += normalize_sql(prediction) == normalize_sql(example.sql)

        connection = _make_synthetic_db(example.schema, example.sql)
        if connection is None:
            continue
        evaluated += 1
        gold_rows = _run_sql(connection, example.sql)
        predicted_rows = _run_sql(connection, prediction)
        valid += predicted_rows is not None
        failure_kind = None
        if gold_rows is not None and predicted_rows is not None:
            ordered = "order by" in example.sql.lower()
            left = [repr(row) for row in gold_rows]
            right = [repr(row) for row in predicted_rows]
            matches = left == right if ordered else sorted(left) == sorted(right)
            execution_matches += matches
            if not matches:
                failure_kind = "execution mismatch"
        elif predicted_rows is None:
            failure_kind = "invalid SQL"
        if failure_kind and len(failures) < 25:
            failures.append(
                {
                    "kind": failure_kind,
                    "question": example.question,
                    "schema": example.schema,
                    "gold_sql": example.sql,
                    "prediction": prediction,
                }
            )
        connection.close()

    denominator = max(1, evaluated)
    return {
        "examples": len(selected),
        "evaluated": evaluated,
        "exact_match": 100.0 * exact_matches / max(1, len(selected)),
        "valid_sql": 100.0 * valid / denominator,
        "execution_match": 100.0 * execution_matches / denominator,
        "failure_cases": failures,
    }


def _load_dataset() -> list[Example]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install the training dependencies with `pip install -e .[dev]`."
        ) from error
    dataset = load_dataset("b-mc2/sql-create-context")["train"]
    return [
        Example(question=row["question"], schema=row["context"], sql=row["answer"])
        for row in dataset
    ]


def _load_pretraining_docs(
    heldout: Sequence[Example], limit: int
) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install the training dependencies with `pip install -e .[dev]`."
        ) from error
    banned_sql = {normalize_sql(example.sql) for example in heldout}
    docs: list[str] = []
    for row in load_dataset("gretelai/synthetic_text_to_sql")["train"]:
        if normalize_sql(row["sql"]) in banned_sql:
            continue
        docs.append(
            f'{row["sql_context"].strip()}\n-- {row["sql_prompt"].strip()}\n'
            f'{row["sql"].strip()}'
        )
        if len(docs) >= limit:
            break
    if not docs:
        raise RuntimeError("no non-overlapping documents were available for pretraining")
    return docs


def _write_plots(history: list[dict[str, float | int]], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install matplotlib to generate training plots.") from error
    steps = [int(row["step"]) for row in history]
    plt.figure(figsize=(7, 4))
    plt.plot(steps, [float(row["train_loss"]) for row in history], label="train")
    plt.plot(steps, [float(row["validation_loss"]) for row in history], label="validation")
    plt.xlabel("Training step")
    plt.ylabel("Loss (SQL answer tokens)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "training_loss.png", dpi=160)
    plt.close()


def _write_metric_plot(metrics: dict[str, object], output: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Install matplotlib to generate training plots.") from error
    names = ["Exact match", "Valid SQL", "Execution match"]
    values = [
        float(metrics["exact_match"]),
        float(metrics["valid_sql"]),
        float(metrics["execution_match"]),
    ]
    plt.figure(figsize=(7, 4))
    plt.bar(names, values, color=["#4169e1", "#2e8b57", "#d18b27"])
    plt.ylim(0, 100)
    plt.ylabel("Test examples (%)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "test_metrics.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=384)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--architecture", choices=("modern", "gpt2"), default="modern")
    parser.add_argument(
        "--pretrain-steps",
        type=int,
        default=0,
        help="optional next-token pretraining steps on raw Gretel SQL documents",
    )
    parser.add_argument("--pretrain-docs", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-examples", type=int, default=500)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)

    examples = _load_dataset()
    training, validation, test = split_by_schema(examples)
    if args.pretrain_steps < 0 or args.pretrain_docs < 1:
        raise ValueError("pretrain steps must be non-negative and document count positive")
    pretraining_docs = (
        _load_pretraining_docs(validation + test, args.pretrain_docs)
        if args.pretrain_steps
        else []
    )
    tokenizer = BPE()
    tokenizer_texts = pretraining_docs + [
        f"{example.schema}\n{example.question}\n{example.sql}"
        for example in training
    ]
    tokenizer.train(tokenizer_texts, args.vocab_size)
    tokenizer.save(args.output / "bpe.json")

    config = ModelConfig(
        vocab_size=tokenizer.n_vocab,
        context_length=args.context_length,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        architecture=args.architecture,
    )
    model = Text2SQLModel(config).to(device)
    pretraining_history: list[dict[str, float | int]] = []
    if pretraining_docs:
        stream: list[int] = []
        for document in pretraining_docs:
            stream.extend(tokenizer.encode(document))
            stream.append(tokenizer.eos_id)
        token_stream = torch.tensor(stream, dtype=torch.long)
        validation_length = max(1, len(token_stream) // 50)
        pretraining_tokens = token_stream[:-validation_length]
        validation_tokens = token_stream[-validation_length:]
        generator = torch.Generator().manual_seed(args.seed)
        validation_generator = torch.Generator().manual_seed(123)
        pretraining_validation = [
            window_batch(
                validation_tokens,
                min(args.batch_size, 16),
                args.context_length,
                validation_generator,
            )
            for _ in range(20)
        ]
        pretraining_history = fit(
            model,
            lambda: window_batch(
                pretraining_tokens,
                min(args.batch_size, 16),
                args.context_length,
                generator,
            ),
            args.pretrain_steps,
            8e-4,
            pretraining_validation,
            device,
            eval_every=max(1, min(500, args.pretrain_steps)),
        )
    train_data = SFTData(training, tokenizer, args.context_length, args.batch_size, args.seed)
    validation_data = SFTData(validation, tokenizer, args.context_length, args.batch_size)
    if not train_data.examples or not validation_data.examples:
        raise RuntimeError("training or validation split has no examples within the context limit")

    history = fit(
        model,
        train_data.next_batch,
        args.steps,
        8e-5 if pretraining_docs else 8e-4,
        validation_data.sequential_batches(),
        device,
        eval_every=max(1, min(500, args.steps)),
    )
    metrics = evaluate(model, test, tokenizer, args.eval_examples)
    print("test:", json.dumps(metrics, indent=2))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    torch.save(model.state_dict(), args.output / "model.pt")
    with (args.output / "model_config.json").open("w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, indent=2)
    with (args.output / "results.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "config": config.to_dict(),
                "parameter_count": parameter_count,
                "metrics": metrics,
                "pretraining_history": pretraining_history,
                "sft_history": history,
                "pretraining_steps": args.pretrain_steps,
            },
            file,
            indent=2,
        )
    _write_plots(history, args.output)
    _write_metric_plot(metrics, args.output)


if __name__ == "__main__":
    main()
