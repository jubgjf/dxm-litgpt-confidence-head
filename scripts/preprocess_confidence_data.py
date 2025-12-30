#!/usr/bin/env python3
"""Preprocess the confidence dataset with streaming tokenization and binary output."""

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Iterator, List, Tuple

import numpy as np
from tqdm.auto import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from litgpt.tokenizer import Tokenizer

_WORKER_TOKENIZER = None
_WORKER_MAX_SEQ_LENGTH = -1
_WORKER_DTYPE = None


def _init_worker(tokenizer_path: Path, max_seq_length: int, dtype_name: str) -> None:
    """Initializer that loads the tokenizer once per worker."""
    global _WORKER_TOKENIZER, _WORKER_MAX_SEQ_LENGTH, _WORKER_DTYPE
    _WORKER_TOKENIZER = Tokenizer(tokenizer_path)
    _WORKER_MAX_SEQ_LENGTH = max_seq_length
    _WORKER_DTYPE = np.dtype(dtype_name)


def _process_grouped_line(line: str) -> Tuple[List[np.ndarray], List[float]]:
    """Tokenize one grouped JSON line and return list of (token_ids, label) tuples."""
    sample = json.loads(line)
    messages = sample["messages"]
    answers = sample["answers"]

    results_tokens = []
    results_scores = []

    for ans in answers:
        # Construct prompt for each answer
        # Logic: User Prompt + Answer Content
        # We assume messages contains the conversation history.
        # We need to append the answer as the assistant response.

        current_messages = messages.copy()
        current_messages.append({"role": "assistant", "content": ans["content"]})

        try:
            text = _WORKER_TOKENIZER.apply_chat_template(current_messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            text = "\n".join([f"{m['role']}: {m['content']}" for m in current_messages])

        tokens = _WORKER_TOKENIZER.encode(text, max_length=_WORKER_MAX_SEQ_LENGTH, eos=True)
        arr = tokens.numpy().astype(_WORKER_DTYPE, copy=False)

        results_tokens.append(arr)
        results_scores.append(float(ans["label"]))

    return results_tokens, results_scores


def _read_jsonl(path: Path) -> Iterator[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield stripped


def _count_samples_grouped(path: Path) -> Tuple[int, int]:
    """Count total questions and total answers in grouped JSONL."""
    n_questions = 0
    n_answers = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                n_questions += 1
                n_answers += len(data.get("answers", []))
    return n_questions, n_answers


class SequenceStats:
    def __init__(self) -> None:
        self.count = 0
        self.total = 0
        self.min_len = None
        self.max_len = 0

    def update(self, length: int) -> None:
        self.count += 1
        self.total += length
        if self.min_len is None or length < self.min_len:
            self.min_len = length
        if length > self.max_len:
            self.max_len = length

    def summary(self) -> Tuple[float, int, int]:
        avg = self.total / self.count if self.count else 0.0
        return avg, self.min_len or 0, self.max_len


class ConfidenceDatasetWriter:
    def __init__(self, destination_path: Path, num_samples: int, dtype: np.dtype, num_questions: int = 0) -> None:
        self.destination_path = destination_path
        self.num_samples = num_samples  # This is total answers (samples)
        self.num_questions = num_questions
        self.dtype = np.dtype(dtype)

        self.tokens_path = self.destination_path / "tokens.bin"
        self.offsets_path = self.destination_path / "offsets.npy"
        self.lengths_path = self.destination_path / "lengths.npy"
        self.scores_path = self.destination_path / "scores.npy"
        self.question_offsets_path = self.destination_path / "question_offsets.npy"

        self.tokens_file = open(self.tokens_path, "wb")

        # Answer-level arrays
        self.offsets = np.lib.format.open_memmap(self.offsets_path, mode="w+", dtype=np.int64, shape=(num_samples,))
        self.lengths = np.lib.format.open_memmap(self.lengths_path, mode="w+", dtype=np.int32, shape=(num_samples,))
        self.scores = np.lib.format.open_memmap(self.scores_path, mode="w+", dtype=np.float32, shape=(num_samples,))

        # Question-level array (only if num_questions > 0)
        if num_questions > 0:
            # We store N+1 offsets to easily calculate range for last question
            # However, standard practice often just stores N and we infer end from next or total
            # With memmap, resizing is hard. Let's store N_questions. The dataset can handle the logic.
            # Actually, to make lookup O(1) without dependency on next item, storing just start index is standard.
            # The Dataset can look at [i+1] to find end. So we need N+1 slots.
            self.question_offsets = np.lib.format.open_memmap(
                self.question_offsets_path, mode="w+", dtype=np.int64, shape=(num_questions + 1,)
            )
        else:
            self.question_offsets = None

        self.total_tokens = 0
        self.samples_written = 0
        self.questions_written = 0

        # Initialize first question offset
        if self.question_offsets is not None:
            self.question_offsets[0] = 0

    def add_sample(self, tokens: np.ndarray, score: float) -> None:
        if self.samples_written >= self.num_samples:
            raise RuntimeError("Tried to write more samples than allocated")

        if tokens.dtype != self.dtype:
            tokens = tokens.astype(self.dtype, copy=False)
        if not tokens.flags.c_contiguous:
            tokens = np.ascontiguousarray(tokens)

        self.tokens_file.write(tokens.tobytes(order="C"))
        start = self.total_tokens
        length = int(tokens.shape[0])
        self.offsets[self.samples_written] = start
        self.lengths[self.samples_written] = length
        self.scores[self.samples_written] = score
        self.total_tokens += length
        self.samples_written += 1

    def end_question(self) -> None:
        """Mark end of a question group by updating the offset for the NEXT question."""
        if self.question_offsets is not None:
            self.questions_written += 1
            if self.questions_written < self.question_offsets.shape[0]:
                self.question_offsets[self.questions_written] = self.samples_written

    def finalize(self) -> None:
        self.tokens_file.close()
        self.offsets.flush()
        self.lengths.flush()
        self.scores.flush()
        self.offsets = None
        self.lengths = None
        self.scores = None
        if self.question_offsets is not None:
            self.question_offsets.flush()
            self.question_offsets = None


def preprocess_confidence_data(
    source_path: Path,
    tokenizer_path: Path,
    destination_path: Path,
    max_seq_length: int = 2048,
    num_workers: int = None,
    chunk_size: int = 1000,
    grouped: bool = False,
) -> None:
    """Preprocess confidence training data.

    Args:
        source_path: Path to source JSONL file
        tokenizer_path: Path to tokenizer directory
        destination_path: Path to save preprocessed data
        max_seq_length: Maximum sequence length
        num_workers: Number of parallel workers (default: CPU count)
        chunk_size: Number of samples to process in each chunk
        grouped: Whether the input file is in grouped (Listwise) format
    """

    source_path = Path(source_path)
    destination_path = Path(destination_path)
    tokenizer_path = Path(tokenizer_path)

    # Create destination directory
    destination_path.mkdir(parents=True, exist_ok=True)

    # Determine number of workers
    if num_workers is None:
        num_workers = cpu_count()

    print("=" * 60)
    print("Preprocessing Confidence Training Data")
    print("=" * 60)
    print(f"Source: {source_path}")
    print(f"Destination: {destination_path}")
    print(f"Tokenizer: {tokenizer_path}")
    print(f"Max sequence length: {max_seq_length}")
    print(f"Workers: {num_workers}")
    print(f"Grouped Format: {grouped}")
    print()

    main_tokenizer = Tokenizer(tokenizer_path)
    vocab_size = main_tokenizer.vocab_size
    if vocab_size <= np.iinfo(np.uint16).max:
        dtype = np.uint16
    elif vocab_size <= np.iinfo(np.int32).max:
        dtype = np.int32
    else:
        dtype = np.int64

    # Count samples
    if grouped:
        print("Counting questions and answers in grouped file...")
        n_questions, total_samples = _count_samples_grouped(source_path)
        print(f"Detected {n_questions} questions containing {total_samples} total answers")
    else:
        total_samples = _count_samples(source_path)
        n_questions = 0
        print(f"Detected {total_samples} samples")

    if total_samples == 0:
        raise RuntimeError(f"No samples found in {source_path}")

    print(f"Using dtype {np.dtype(dtype).name} for token storage (vocab size {vocab_size})")
    print()

    stats = SequenceStats()
    writer = ConfidenceDatasetWriter(destination_path, total_samples, dtype, num_questions=n_questions)

    print("Tokenizing and writing data...")
    with Pool(
        processes=num_workers,
        initializer=_init_worker,
        initargs=(tokenizer_path, max_seq_length, np.dtype(dtype).name),
    ) as pool:
        if grouped:
            iterator = pool.imap(
                _process_grouped_line, _read_jsonl(source_path), chunksize=chunk_size // 10 or 1
            )  # smaller chunk size for heavier items
            for token_list, score_list in tqdm(iterator, total=n_questions, desc="Processing Questions"):
                for tokens, score in zip(token_list, score_list):
                    writer.add_sample(tokens, score)
                    stats.update(len(tokens))
                writer.end_question()
        else:
            iterator = pool.imap(_process_line, _read_jsonl(source_path), chunksize=chunk_size)
            for tokens, score in tqdm(iterator, total=total_samples, desc="Processing Samples"):
                writer.add_sample(tokens, score)
                stats.update(len(tokens))

    writer.finalize()
    avg_len, min_len, max_len = stats.summary()

    metadata = {
        "format_version": 2,
        "dtype": np.dtype(dtype).name,
        "num_samples": writer.samples_written,
        "num_questions": n_questions,  # Record question count
        "grouped": grouped,
        "total_tokens": writer.total_tokens,
        "max_seq_length": max_seq_length,
        "source_file": str(source_path),
        "tokenizer_path": str(tokenizer_path),
        "files": {
            "tokens": "tokens.bin",
            "offsets": "offsets.npy",
            "lengths": "lengths.npy",
            "scores": "scores.npy",
        },
        "stats": {
            "avg_seq_length": avg_len,
            "min_seq_length": min_len,
            "max_seq_length": max_len,
        },
    }

    if grouped:
        metadata["files"]["question_offsets"] = "question_offsets.npy"

    metadata_file = destination_path / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Saved preprocessed data to {destination_path}")
    print(f"  Tokens: {writer.tokens_path}")
    print(f"  Offsets: {writer.offsets_path}")
    print(f"  Lengths: {writer.lengths_path}")
    print(f"  Scores: {writer.scores_path}")
    if grouped:
        print(f"  Question Offsets: {writer.question_offsets_path}")
    print(f"  Metadata: {metadata_file}")
    print()

    print("Statistics:")
    print(f"  Total samples (answers): {writer.samples_written}")
    if grouped:
        print(f"  Total questions: {n_questions}")
    print(f"  Avg sequence length: {avg_len:.1f}")
    print(f"  Min sequence length: {min_len}")
    print(f"  Max sequence length: {max_len}")
    print(f"  Total tokens: {writer.total_tokens:,}")
    print()

    original_size = source_path.stat().st_size / (1024 * 1024)
    binary_total = (
        writer.tokens_path.stat().st_size
        + writer.offsets_path.stat().st_size
        + writer.lengths_path.stat().st_size
        + writer.scores_path.stat().st_size
    ) / (1024 * 1024)
    if grouped:
        binary_total += writer.question_offsets_path.stat().st_size / (1024 * 1024)

    print("File sizes:")
    print(f"  Original JSONL: {original_size:.2f} MB")
    print(f"  Binary total: {binary_total:.2f} MB")
    print(f"  Ratio: {binary_total / original_size:.2f}x")
    print()

    print("✓ Preprocessing complete!")
    print()
    print("To use preprocessed data in training:")
    print(f"  --data_path {destination_path}")


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(preprocess_confidence_data)
