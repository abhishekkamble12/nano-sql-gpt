"""Byte-level BPE tokenizer used by the text-to-SQL model."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


_PRETOKEN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z_]+| ?[0-9]+| ?[^\sA-Za-z_0-9]+|\s+(?!\S)|\s+"""
)


class BPE:
    """A small byte-level BPE implementation with an explicit end-of-text token."""

    def __init__(self) -> None:
        self.merges: list[tuple[int, int]] = []
        self.rank: dict[tuple[int, int], int] = {}
        self.cache: dict[str, list[int]] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @property
    def eos_id(self) -> int:
        return 256 + len(self.merges)

    @property
    def n_vocab(self) -> int:
        return self.eos_id + 1

    def train(self, texts: Iterable[str], vocab_size: int) -> None:
        """Learn merges from text, counting repeated pre-tokens by frequency."""
        if vocab_size < 257:
            raise ValueError("vocab_size must include 256 bytes and the EOS token")

        self.__init__()
        frequencies: Counter[str] = Counter()
        for text in texts:
            frequencies.update(_PRETOKEN.findall(text))

        words = [list(word.encode("utf-8")) for word in frequencies]
        counts = list(frequencies.values())
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for index, (word, frequency) in enumerate(zip(words, counts)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += frequency
                pair_words[pair].add(index)

        for new_id in range(256, vocab_size - 1):
            if not pair_counts:
                break
            best, count = max(pair_counts.items(), key=lambda item: item[1])
            if count < 2:
                break

            self.merges.append(best)
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]

            for index in tuple(pair_words.get(best, ())):
                old_word = words[index]
                frequency = counts[index]
                old_pair_counts = Counter(zip(old_word, old_word[1:]))
                for pair, occurrences in old_pair_counts.items():
                    pair_counts[pair] -= occurrences * frequency
                    pair_words[pair].discard(index)
                    if pair_counts[pair] <= 0:
                        pair_counts.pop(pair, None)
                        pair_words.pop(pair, None)

                merged: list[int] = []
                cursor = 0
                while cursor < len(old_word):
                    if (
                        cursor + 1 < len(old_word)
                        and old_word[cursor] == best[0]
                        and old_word[cursor + 1] == best[1]
                    ):
                        merged.append(new_id)
                        cursor += 2
                    else:
                        merged.append(old_word[cursor])
                        cursor += 1
                words[index] = merged

                new_pair_counts = Counter(zip(merged, merged[1:]))
                for pair, occurrences in new_pair_counts.items():
                    pair_counts[pair] += occurrences * frequency
                    pair_words[pair].add(index)

            pair_counts.pop(best, None)
            pair_words.pop(best, None)

        self.rank = {pair: index for index, pair in enumerate(self.merges)}
        self.cache.clear()

    def _encode_pretoken(self, word: str) -> list[int]:
        cached = self.cache.get(word)
        if cached is not None:
            return cached

        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            ranked = (
                (self.rank.get(pair), index)
                for index, pair in enumerate(zip(ids, ids[1:]))
            )
            rank, index = min(
                ((rank, index) for rank, index in ranked if rank is not None),
                default=(None, -1),
            )
            if rank is None:
                break
            ids[index : index + 2] = [256 + rank]

        self.cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [token for word in _PRETOKEN.findall(text) for token in self._encode_pretoken(word)]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[token] for token in ids if token in self.vocab).decode(
            "utf-8", errors="replace"
        )

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(self.merges, file)

    @classmethod
    def load(cls, path: str | Path) -> BPE:
        with Path(path).open(encoding="utf-8") as file:
            merges = [tuple(pair) for pair in json.load(file)]
        tokenizer = cls()
        tokenizer.merges = merges
        for index, (left, right) in enumerate(merges):
            tokenizer.vocab[256 + index] = tokenizer.vocab[left] + tokenizer.vocab[right]
        tokenizer.rank = {pair: index for index, pair in enumerate(merges)}
        return tokenizer
