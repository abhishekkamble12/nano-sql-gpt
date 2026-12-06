import torch
import torch.nn.functional as F

from text2sql.model import ModelConfig, Text2SQLModel, generate
from text2sql.tokenizer import BPE
from text2sql.train import SFTData


def test_tokenizer_roundtrip() -> None:
    texts = [
        "SELECT name FROM users WHERE age >= 21;",
        "héllo 日本語\n\t spaces  ",
        "SELECT name FROM users WHERE age >= 21;",
    ]
    tokenizer = BPE()
    tokenizer.train(texts, vocab_size=300)
    assert tokenizer.n_vocab > 257
    for text in texts:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_sft_mask_covers_answer_only() -> None:
    prompt, answer = [3, 4, 5], [6, 7, 8]
    inputs, labels = SFTData.collate([(prompt, answer)])

    assert inputs.tolist() == [[3, 4, 5, 6, 7]]
    assert labels.tolist() == [[-100, -100, 6, 7, 8]]


def test_cached_and_uncached_decoding_match() -> None:
    torch.manual_seed(4)
    model = Text2SQLModel(
        ModelConfig(
            vocab_size=32,
            context_length=24,
            d_model=16,
            n_layers=1,
            n_heads=2,
        )
    )
    prompt = [1, 2, 3, 4]
    cached = generate(model, prompt, eos_id=31, max_new_tokens=8, cached=True)
    uncached = generate(model, prompt, eos_id=31, max_new_tokens=8, cached=False)
    assert cached == uncached


def test_tiny_model_can_overfit_one_batch() -> None:
    torch.manual_seed(0)
    model = Text2SQLModel(
        ModelConfig(
            vocab_size=16,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=2,
        )
    )
    inputs = torch.tensor([[1, 2, 3, 1, 2, 3]])
    targets = torch.tensor([[2, 3, 1, 2, 3, 4]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)

    with torch.no_grad():
        initial = F.cross_entropy(model(inputs)[0].reshape(-1, 16), targets.reshape(-1))
    for _ in range(100):
        logits, _ = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, 16), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    assert loss.item() < initial.item() / 4
