"""Multi30k de->en loading, train-only shared BPE and length-bucketed batching.

课程：当代人工智能  实验四：Seq2Seq 模型的设计与实现
学生：王宏伟（10245501488）
"""

import json
import os
import random
from pathlib import Path

import torch
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("LAB4_DATA", LAB_DIR / "data"))
OUT_DIR = Path(os.environ.get("LAB4_OUTPUTS", LAB_DIR / "outputs"))
DATASET = "bentrevett/multi30k"
SRC, TGT = "de", "en"
VOCAB_SIZE = 8000
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)
MAX_LEN = 128
SPLIT_SIZES = {"train": 29000, "validation": 1014, "test": 1000}
SPLIT_FILES = {"train": "train.jsonl", "validation": "val.jsonl", "test": "test.jsonl"}


def load_splits(root=None):
    """Read the official splits from a local snapshot of the HF dataset repo (no network)."""
    root = Path(root or DATA_DIR / "multi30k")
    files = {name: str(root / f) for name, f in SPLIT_FILES.items()}
    raw = load_dataset("json", data_files=files, cache_dir=str(DATA_DIR / "hf_cache"))
    splits = {name: raw[name] for name in SPLIT_SIZES}
    for name, size in SPLIT_SIZES.items():
        if len(splits[name]) != size:
            raise ValueError(f"{name} has {len(splits[name])} pairs, expected {size}")
    return splits


def build_tokenizer(train, path=None):
    """Fit one BPE over German and English sentences of the train split only."""
    path = Path(path or DATA_DIR / f"bpe{VOCAB_SIZE}.json")
    if path.exists():
        return Tokenizer.from_file(str(path))
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()]
    )
    tokenizer.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS, min_frequency=2)
    tokenizer.train_from_iterator((s for lang in (SRC, TGT) for s in train[lang]), trainer)
    for token_id, token in enumerate(SPECIALS):
        if tokenizer.token_to_id(token) != token_id:
            raise ValueError(f"{token} must have id {token_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def encode(tokenizer, sentences):
    return [enc.ids[: MAX_LEN - 2] for enc in tokenizer.encode_batch(list(sentences))]


def decode(tokenizer, ids):
    ids = [i for i in ids if i not in (PAD, BOS, EOS)]
    return tokenizer.decode(ids, skip_special_tokens=False).replace("<unk>", "").strip()


class PairData:
    """Encoded (src, tgt) id lists of one split plus the raw reference sentences."""

    def __init__(self, split, tokenizer):
        self.src_text = list(split[SRC])
        self.tgt_text = list(split[TGT])
        self.src = encode(tokenizer, self.src_text)
        self.tgt = encode(tokenizer, self.tgt_text)

    def __len__(self):
        return len(self.src)


def pad_batch(seqs, *, wrap):
    rows = [[BOS, *s, EOS] if wrap else list(s) for s in seqs]
    out = torch.full((len(rows), max(map(len, rows))), PAD, dtype=torch.long)
    for i, row in enumerate(rows):
        out[i, : len(row)] = torch.tensor(row)
    return out


def batches(data, *, max_tokens, shuffle, seed=0, limit=None):
    """Yield (indices, src, tgt) with similar source lengths; tgt carries <bos>/<eos>."""
    order = list(range(len(data)))[:limit]
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    groups = []
    for start in range(0, len(order), 100 * 64):
        chunk = sorted(order[start : start + 100 * 64], key=lambda i: len(data.src[i]))
        batch, width = [], 0
        for i in chunk:
            need = max(len(data.src[i]), len(data.tgt[i])) + 2
            if batch and max(width, need) * (len(batch) + 1) > max_tokens:
                groups.append(batch)
                batch, width = [], 0
            batch.append(i)
            width = max(width, need)
        if batch:
            groups.append(batch)
    if shuffle:
        rng.shuffle(groups)
    for idx in groups:
        src = pad_batch([data.src[i] for i in idx], wrap=False)
        src = torch.cat([src, torch.full((len(idx), 1), PAD, dtype=torch.long)], 1)
        src[torch.arange(len(idx)), torch.tensor([len(data.src[i]) for i in idx])] = EOS
        yield idx, src, pad_batch([data.tgt[i] for i in idx], wrap=True)


def corpus_stats(splits, tokenizer):
    stats = {"dataset": DATASET, "direction": f"{SRC}->{TGT}", "vocab_size": tokenizer.get_vocab_size()}
    for name, split in splits.items():
        row = {"pairs": len(split)}
        for lang in (SRC, TGT):
            ids = encode(tokenizer, split[lang])
            lengths = sorted(map(len, ids))
            words = [len(s.split()) for s in split[lang]]
            row[lang] = {
                "words_mean": sum(words) / len(words),
                "bpe_mean": sum(lengths) / len(lengths),
                "bpe_median": lengths[len(lengths) // 2],
                "bpe_max": lengths[-1],
                "unk_rate": sum(i.count(UNK) for i in ids) / sum(lengths),
            }
        stats[name] = row
    return stats


if __name__ == "__main__":
    splits = load_splits()
    tokenizer = build_tokenizer(splits["train"])
    stats = corpus_stats(splits, tokenizer)
    out = OUT_DIR / "data_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    sample = splits["test"][0]
    for lang in (SRC, TGT):
        enc = tokenizer.encode(sample[lang])
        print(lang, enc.tokens, "->", decode(tokenizer, enc.ids))
