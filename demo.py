"""Local Gradio interface for a trained text-to-SQL checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import torch

from text2sql.model import ModelConfig, Text2SQLModel, generate
from text2sql.tokenizer import BPE
from text2sql.train import prompt_text


ARTIFACTS = Path("artifacts")
_loaded: tuple[BPE, Text2SQLModel] | None = None


def load_model() -> tuple[BPE, Text2SQLModel]:
    tokenizer = BPE.load(ARTIFACTS / "bpe.json")
    with (ARTIFACTS / "model_config.json").open(encoding="utf-8") as file:
        config = ModelConfig(**json.load(file))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Text2SQLModel(config).to(device)
    model.load_state_dict(torch.load(ARTIFACTS / "model.pt", map_location=device))
    model.eval()
    return tokenizer, model


def predict(schema: str, question: str) -> str:
    if not schema.strip() or not question.strip():
        raise gr.Error("Enter both a schema and a question.")
    global _loaded
    if _loaded is None:
        _loaded = load_model()
    tokenizer, model = _loaded
    prompt = tokenizer.encode(prompt_text(schema.strip(), question.strip()))
    if len(prompt) >= model.config.context_length:
        raise gr.Error("The schema and question exceed the model's context length.")
    sql = tokenizer.decode(
        generate(model, prompt, tokenizer.eos_id, max_new_tokens=160)
    ).strip()
    return sql


with gr.Blocks(title="Text-to-SQL") as app:
    gr.Markdown("# Text-to-SQL demo\nGenerated SQL is a suggestion; review it before execution.")
    schema_input = gr.Textbox(
        label="Database schema", lines=8, placeholder="CREATE TABLE ..."
    )
    question_input = gr.Textbox(label="Question", lines=2)
    run_button = gr.Button("Generate SQL", variant="primary")
    sql_output = gr.Code(label="Generated SQL", language="sql")
    run_button.click(predict, [schema_input, question_input], sql_output)


if __name__ == "__main__":
    app.launch()
