"""
One-time data preparation for enwik9 autoresearch experiments.
Extracts Wikipedia articles from enwik9, trains a BPE tokenizer on the first
PREFIX_BYTES, and writes train/val parquet shards.

Usage:
    python prepare.py
    ENWIK9_PATH=/data/enwik9 python prepare.py

Expects enwik9 at ENWIK9_PATH (default: ~/.cache/autoresearch_enwik9/data/enwik9).
Download: wget -O ~/.cache/autoresearch_enwik9/data/enwik9 http://mattmahoney.net/dc/enwik9.zip
(unzip first)

Data and tokenizer stored in ~/.cache/autoresearch_enwik9/.
"""

import os
import sys
import time
import math
import pickle

import pyarrow as pa
import pyarrow.parquet as pq
import rustbpe
import tiktoken
import torch

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048
TIME_BUDGET = 300        # 5-minute wall-clock training budget
EVAL_TOKENS = 20 * 524288  # ~10M tokens for val eval

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_enwik9")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")
ENWIK9_PATH = os.environ.get("ENWIK9_PATH", os.path.join(DATA_DIR, "enwik9"))

PREFIX_BYTES = 150 * 1024 * 1024   # first 150MB = training set
VAL_START    = 500 * 1024 * 1024   # val: bytes 500MB–700MB (well past training)
VAL_END      = 700 * 1024 * 1024

VOCAB_SIZE = 16384
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
SPECIAL_TOKENS = [f"<|reserved_{i}|>" for i in range(4)]
BOS_TOKEN = "<|reserved_0|>"

TRAIN_FILENAME = "enwik9_train.parquet"
VAL_FILENAME   = "enwik9_val.parquet"

# ---------------------------------------------------------------------------
# enwik9 article extraction
# ---------------------------------------------------------------------------

def _extract_articles(path, start_byte, end_byte, min_len=200):
    """Return list of wikitext strings from enwik9 in byte range."""
    with open(path, "rb") as f:
        f.seek(start_byte)
        raw = f.read(end_byte - start_byte)
    text = raw.decode("utf-8", errors="replace")

    articles = []
    idx = 0
    while True:
        ps = text.find("<page>", idx)
        if ps == -1:
            break
        pe = text.find("</page>", ps)
        if pe == -1:
            break
        page = text[ps : pe + 7]
        # Extract <text>...</text> content (the actual wikitext)
        ts = page.find("<text")
        if ts != -1:
            te = page.find(">", ts)
            tend = page.find("</text>", te) if te != -1 else -1
            if te != -1 and tend != -1:
                content = page[te + 1 : tend].strip()
                if len(content) >= min_len:
                    articles.append(content)
        idx = pe + 7

    return articles


def build_shards():
    """Extract enwik9 articles, write train.parquet and val.parquet."""
    if not os.path.exists(ENWIK9_PATH):
        print(f"ERROR: enwik9 not found at {ENWIK9_PATH}")
        print(f"  Set ENWIK9_PATH env var or symlink enwik9 there.")
        sys.exit(1)

    os.makedirs(DATA_DIR, exist_ok=True)
    train_path = os.path.join(DATA_DIR, TRAIN_FILENAME)
    val_path   = os.path.join(DATA_DIR, VAL_FILENAME)

    if os.path.exists(train_path) and os.path.exists(val_path):
        nt = pq.read_table(train_path).num_rows
        nv = pq.read_table(val_path).num_rows
        print(f"Data: train={nt} articles, val={nv} articles (already built)")
        return

    schema = pa.schema([pa.field("text", pa.string())])

    print(f"Extracting train articles (first {PREFIX_BYTES // 1024**2}MB)...")
    train_arts = _extract_articles(ENWIK9_PATH, 0, PREFIX_BYTES)
    pq.write_table(pa.table({"text": train_arts}, schema=schema), train_path)
    print(f"  {len(train_arts)} train articles → {train_path}")

    print(f"Extracting val articles ({VAL_START//1024**2}MB–{VAL_END//1024**2}MB)...")
    val_arts = _extract_articles(ENWIK9_PATH, VAL_START, VAL_END)
    pq.write_table(pa.table({"text": val_arts}, schema=schema), val_path)
    print(f"  {len(val_arts)} val articles → {val_path}")


# ---------------------------------------------------------------------------
# Tokenizer training
# ---------------------------------------------------------------------------

def text_iterator(max_chars=50_000_000):
    """Yield training articles for BPE fitting (first max_chars chars)."""
    train_path = os.path.join(DATA_DIR, TRAIN_FILENAME)
    pf = pq.ParquetFile(train_path)
    nchars = 0
    for rg_idx in range(pf.num_row_groups):
        for text in pf.read_row_group(rg_idx).column("text").to_pylist():
            nchars += len(text)
            yield text
            if nchars >= max_chars:
                return


def train_tokenizer():
    tokenizer_pkl   = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
    token_bytes_path = os.path.join(TOKENIZER_DIR, "token_bytes.pt")

    if os.path.exists(tokenizer_pkl) and os.path.exists(token_bytes_path):
        print(f"Tokenizer: already trained at {TOKENIZER_DIR}")
        return

    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    print("Tokenizer: training BPE...")
    t0 = time.time()
    tok = rustbpe.Tokenizer()
    tok.train_from_iterator(text_iterator(), VOCAB_SIZE - len(SPECIAL_TOKENS), pattern=SPLIT_PATTERN)

    mergeable_ranks = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
    special_tokens  = {name: len(mergeable_ranks) + i for i, name in enumerate(SPECIAL_TOKENS)}
    enc = tiktoken.Encoding(
        name="enwik9bpe",
        pat_str=tok.get_pattern(),
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )

    with open(tokenizer_pkl, "wb") as f:
        pickle.dump(enc, f)
    print(f"Tokenizer: trained in {time.time()-t0:.1f}s, vocab={enc.n_vocab}")

    # token byte lengths for bpb metric
    special_set = set(SPECIAL_TOKENS)
    byte_lens = []
    for token_id in range(enc.n_vocab):
        s = enc.decode([token_id])
        byte_lens.append(0 if s in special_set else len(s.encode("utf-8")))
    torch.save(torch.tensor(byte_lens, dtype=torch.int32), token_bytes_path)
    print(f"Tokenizer: saved token_bytes to {token_bytes_path}")

    test = "Hello world! Numbers: 42. Wikipedia: [[main page]]"
    assert enc.decode(enc.encode_ordinary(test)) == test, "Tokenizer roundtrip failed"
    print("Tokenizer: sanity check passed")


# ---------------------------------------------------------------------------
# Runtime utilities (imported by train.py)
# ---------------------------------------------------------------------------

class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_token_id = enc.encode_single_token(BOS_TOKEN)

    @classmethod
    def from_directory(cls, tokenizer_dir=TOKENIZER_DIR):
        with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
            enc = pickle.load(f)
        return cls(enc)

    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode(self, text, prepend=None, num_threads=8):
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.enc.encode_single_token(prepend)
        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id)
        elif isinstance(text, list):
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for row in ids:
                    row.insert(0, prepend_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")
        return ids

    def decode(self, ids):
        return self.enc.decode(ids)


def get_token_bytes(device="cpu"):
    path = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
    with open(path, "rb") as f:
        return torch.load(f, map_location=device, weights_only=True)


def _document_batches(split, tokenizer_batch_size=128):
    """Infinite iterator over document batches from parquet."""
    if split == "train":
        paths = [os.path.join(DATA_DIR, TRAIN_FILENAME)]
    else:
        paths = [os.path.join(DATA_DIR, VAL_FILENAME)]
    epoch = 1
    while True:
        for filepath in paths:
            pf = pq.ParquetFile(filepath)
            for rg_idx in range(pf.num_row_groups):
                batch = pf.read_row_group(rg_idx).column("text").to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i : i + tokenizer_batch_size], epoch
        epoch += 1


def make_dataloader(tokenizer, B, T, split, buffer_size=1000):
    """
    BOS-aligned dataloader with best-fit packing. 100% token utilization.
    Every row starts with BOS. Documents packed using best-fit; crops shortest
    doc when nothing fits.
    """
    assert split in ["train", "val"]
    row_capacity = T + 1
    batches = _document_batches(split)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    row_buffer  = torch.empty((B, row_capacity), dtype=torch.long)
    cpu_buffer  = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
    gpu_buffer  = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
    cpu_inputs  = cpu_buffer[: B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T :].view(B, T)
    inputs      = gpu_buffer[: B * T].view(B, T)
    targets     = gpu_buffer[B * T :].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()
                remaining = row_capacity - pos
                best_idx, best_len = -1, 0
                for i, doc in enumerate(doc_buffer):
                    dl = len(doc)
                    if dl <= remaining and dl > best_len:
                        best_idx, best_len = i, dl
                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos : pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos : pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, epoch


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_bpb(model, tokenizer, batch_size):
    """
    Bits per byte (BPB): vocab-size-independent evaluation metric.
    Evaluated on the fixed val shard (bytes 500-700MB of enwik9).
    Lower is better; maps directly to compression ratio.
    """
    token_bytes = get_token_bytes(device="cuda")
    val_loader  = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps       = EVAL_TOKENS // (batch_size * MAX_SEQ_LEN)
    total_nats  = 0.0
    total_bytes = 0
    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction="none").view(-1)
        y_flat    = y.view(-1)
        nbytes    = token_bytes[y_flat]
        mask      = nbytes > 0
        total_nats  += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()
    return total_nats / (math.log(2) * total_bytes)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Cache directory: {CACHE_DIR}")
    print()
    build_shards()
    print()
    train_tokenizer()
    print()
    print("Done! Ready to train.")
