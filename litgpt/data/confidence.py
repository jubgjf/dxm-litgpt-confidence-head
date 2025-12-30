# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
"""Dataset for confidence head training (regression task)."""

import json
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

# Optional pandas import for parquet support
try:
    import pandas as pd

    HAS_PANDAS = True
    import pyarrow.parquet as pq
except ImportError:
    HAS_PANDAS = False


class PairwiseParquetDataset(Dataset):
    """Dataset for pairwise BT loss training, loading directly from parquet files.

    OpenRLHF style: loads (chosen, rejected) pairs where chosen=label_0, rejected=label_1.
    Input is only Prompt (no model response).

    Args:
        parquet_path: Path to parquet file
        tokenizer: Tokenizer with apply_chat_template and encode methods
        max_seq_length: Maximum sequence length for tokenization
        prompt_key: Column name for prompt data (default: "prompt")
        label_key: Column name for label (default: "reward_model")
        label_subkey: Sub-key for nested label dict (default: "ground_truth")
        reverse_label: If True, swap chosen/rejected (default: False)
        seed: Random seed for shuffling
    """

    def __init__(
        self,
        parquet_path: Union[str, Path],
        tokenizer: Callable,
        max_seq_length: int = 2048,
        prompt_key: str = "prompt",
        label_key: str = "reward_model",
        label_subkey: str = "ground_truth",
        reverse_label: bool = False,
        seed: int = 42,
    ) -> None:
        if not HAS_PANDAS:
            raise ImportError("pandas is required for PairwiseParquetDataset. Install with: pip install pandas pyarrow")

        self.parquet_path = Path(parquet_path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.prompt_key = prompt_key
        self.label_key = label_key
        self.label_subkey = label_subkey
        self.reverse_label = reverse_label
        self.seed = seed

        # Load parquet
        print(f"Loading parquet from {self.parquet_path}...")
        df = pd.read_parquet(self.parquet_path)

        # Extract labels
        if label_subkey:
            # Nested dict: df["reward_model"]["ground_truth"]
            labels = df[label_key].apply(lambda x: x.get(label_subkey) if isinstance(x, dict) else x)
        else:
            labels = df[label_key]

        # Convert to int (handle string labels like "0", "1")
        labels = labels.apply(lambda x: int(float(x)) if isinstance(x, str) else int(x))

        # Split by label
        df["_label"] = labels

        if reverse_label:
            # chosen=1, rejected=0
            self.chosen_df = df[df["_label"] == 1].reset_index(drop=True)
            self.rejected_df = df[df["_label"] == 0].reset_index(drop=True)
        else:
            # chosen=0 (好样本), rejected=1 (坏样本)
            self.chosen_df = df[df["_label"] == 0].reset_index(drop=True)
            self.rejected_df = df[df["_label"] == 1].reset_index(drop=True)

        print(f"  Chosen samples (label={0 if not reverse_label else 1}): {len(self.chosen_df)}")
        print(f"  Rejected samples (label={1 if not reverse_label else 0}): {len(self.rejected_df)}")

        # Calculate number of pairs (min of both sets)
        self._num_pairs = min(len(self.chosen_df), len(self.rejected_df))

        if self._num_pairs == 0:
            raise ValueError("No pairs can be formed. Check your label distribution.")

        # Shuffle indices
        self._rng = np.random.default_rng(seed)
        self._chosen_indices = self._rng.permutation(len(self.chosen_df))
        self._rejected_indices = self._rng.permutation(len(self.rejected_df))

        print(f"  Total pairs: {self._num_pairs}")

    def __len__(self) -> int:
        return self._num_pairs

    def _tokenize_prompt(self, prompt) -> torch.Tensor:
        """Tokenize a prompt (list of messages or string)."""
        # Handle numpy array (parquet stores as ndarray)
        if isinstance(prompt, np.ndarray):
            prompt = prompt.tolist()

        # Apply chat template if prompt is messages list
        if isinstance(prompt, list) and len(prompt) > 0 and isinstance(prompt[0], dict):
            try:
                text = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
            except Exception:
                # Fallback: join messages
                text = "\n".join([f"{m.get('role', '')}: {m.get('content', '')}" for m in prompt])
        else:
            text = str(prompt)

        # Tokenize
        tokens = self.tokenizer.encode(text, max_length=self.max_seq_length, eos=True)
        return tokens

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, int]]:
        # Get shuffled indices (with wraparound for the smaller set)
        chosen_idx = self._chosen_indices[idx % len(self._chosen_indices)]
        rejected_idx = self._rejected_indices[idx % len(self._rejected_indices)]

        chosen_row = self.chosen_df.iloc[chosen_idx]
        rejected_row = self.rejected_df.iloc[rejected_idx]

        # Tokenize
        chosen_tokens = self._tokenize_prompt(chosen_row[self.prompt_key])
        rejected_tokens = self._tokenize_prompt(rejected_row[self.prompt_key])

        return {
            "chosen_input_ids": chosen_tokens,
            "chosen_length": len(chosen_tokens),
            "reject_input_ids": rejected_tokens,
            "reject_length": len(rejected_tokens),
        }

    def reshuffle(self, epoch: int = 0) -> None:
        """Reshuffle indices for a new epoch."""
        rng = np.random.default_rng(self.seed + epoch)
        self._chosen_indices = rng.permutation(len(self.chosen_df))
        self._rejected_indices = rng.permutation(len(self.rejected_df))


class SameQuestionPairwiseDataset(Dataset):
    """Dataset for pairwise BT loss training with pre-paired same-question data.

    This dataset loads parquet files where each row already contains a (chosen, rejected) pair
    from the SAME question. No random pairing needed.

    Expected parquet format:
        - chosen_prompt: list of messages [system, user, assistant_correct]
        - rejected_prompt: list of messages [system, user, assistant_incorrect]
        - question_idx: (optional) question index for debugging

    Args:
        parquet_path: Path to parquet file with pre-paired data
        tokenizer: Tokenizer with apply_chat_template and encode methods
        max_seq_length: Maximum sequence length for tokenization
        seed: Random seed for shuffling
    """

    def __init__(
        self,
        parquet_path: Union[str, Path],
        tokenizer: Callable,
        max_seq_length: int = 2048,
        seed: int = 42,
    ) -> None:
        if not HAS_PANDAS:
            raise ImportError("pandas/pyarrow is required for SameQuestionPairwiseDataset.")

        self.parquet_path = Path(parquet_path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.seed = seed

        # Load parquet using pyarrow.ParquetFile to iterate over batches.
        # This avoids "Nested data conversions not implemented for chunked array outputs"
        # which can happen when read_table() tries to create a large Table with ChunkedArrays for nested data.
        print(f"Loading same-question paired parquet from {self.parquet_path}...")

        self.data = {"chosen_prompt": [], "rejected_prompt": []}

        try:
            parquet_file = pq.ParquetFile(self.parquet_path)
            # Iterate in batches to keep memory usage managed and avoid complex chunked array conversions
            for batch in parquet_file.iter_batches(columns=["chosen_prompt", "rejected_prompt"]):
                batch_dict = batch.to_pydict()
                self.data["chosen_prompt"].extend(batch_dict["chosen_prompt"])
                self.data["rejected_prompt"].extend(batch_dict["rejected_prompt"])

        except Exception as e:
            print(f"Error reading parquet file: {e}")
            raise e

        # Check if we got data
        if not self.data["chosen_prompt"]:
            raise ValueError(f"No data loaded from {self.parquet_path}")

        self._num_pairs = len(self.data["chosen_prompt"])
        print(f"  Total pre-paired samples: {self._num_pairs}")

        # Shuffle indices
        self._rng = np.random.default_rng(seed)
        self._indices = self._rng.permutation(self._num_pairs)

    def __len__(self) -> int:
        return self._num_pairs

    def _tokenize_prompt(self, prompt) -> torch.Tensor:
        """Tokenize a prompt (list of messages or string)."""
        # Handle numpy array (parquet stores as ndarray)
        if isinstance(prompt, np.ndarray):
            prompt = prompt.tolist()

        # Apply chat template if prompt is messages list
        if isinstance(prompt, list) and len(prompt) > 0 and isinstance(prompt[0], dict):
            try:
                text = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
            except Exception:
                # Fallback: join messages
                text = "\n".join([f"{m.get('role', '')}: {m.get('content', '')}" for m in prompt])
        else:
            text = str(prompt)

        # Tokenize
        tokens = self.tokenizer.encode(text, max_length=self.max_seq_length, eos=True)
        return tokens

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, int]]:
        # Get shuffled index
        real_idx = self._indices[idx]

        # Access data from dict
        chosen_prompt = self.data["chosen_prompt"][real_idx]
        rejected_prompt = self.data["rejected_prompt"][real_idx]

        # Tokenize
        chosen_tokens = self._tokenize_prompt(chosen_prompt)
        rejected_tokens = self._tokenize_prompt(rejected_prompt)

        return {
            "chosen_input_ids": chosen_tokens,
            "chosen_length": len(chosen_tokens),
            "reject_input_ids": rejected_tokens,
            "reject_length": len(rejected_tokens),
        }

    def reshuffle(self, epoch: int = 0) -> None:
        """Reshuffle indices for a new epoch."""
        rng = np.random.default_rng(self.seed + epoch)
        self._indices = rng.permutation(self._num_pairs)


def get_pairwise_collate_fn(max_seq_length: int = -1, pad_id: int = 0):
    """Returns collate function for pairwise dataset."""
    return partial(_pairwise_collate_fn, max_seq_length=max_seq_length, pad_id=pad_id)


def _pairwise_collate_fn(
    samples: List[Dict[str, Union[Tensor, int]]], max_seq_length: int = -1, pad_id: int = 0
) -> Dict[str, Tensor]:
    """Collate function for pairwise (chosen, rejected) samples.

    Returns concatenated batch: chosen samples followed by rejected samples.
    This allows single forward pass through the model.
    """
    chosen_seqs = [sample["chosen_input_ids"] for sample in samples]
    reject_seqs = [sample["reject_input_ids"] for sample in samples]

    chosen_lengths = torch.tensor([sample["chosen_length"] for sample in samples], dtype=torch.long)
    reject_lengths = torch.tensor([sample["reject_length"] for sample in samples], dtype=torch.long)

    # Pad chosen and rejected separately, then concatenate
    all_seqs = chosen_seqs + reject_seqs
    all_lengths = torch.cat([chosen_lengths, reject_lengths], dim=0)

    input_ids = torch.nn.utils.rnn.pad_sequence(all_seqs, batch_first=True, padding_value=pad_id)

    # Truncate if needed
    if max_seq_length > 0:
        input_ids = input_ids[:, :max_seq_length]
        all_lengths = torch.clamp(all_lengths, max=max_seq_length)

    batch_size = len(samples)

    return {
        "input_ids": input_ids,  # (2B, L) - first B are chosen, last B are rejected
        "lengths": all_lengths,  # (2B,)
        "batch_size": batch_size,  # Original batch size (B, not 2B)
    }


class ConfidenceDataset(Dataset):
    """Dataset for confidence regression task.

    Loads the binary dataset written by scripts/preprocess_confidence_data.py (preferred) or
    falls back to the legacy Torch serialized file for backward compatibility.

        Args:
            data_path: Path to preprocessed data directory (containing metadata.json + binary files or preprocessed_data.pt)
        max_seq_length: Maximum sequence length for truncation. Default: -1 (no truncation)

        Returns:
            Dict with keys:
                - input_ids: Tokenized message sequence (Tensor)
                - confidence_score: Target confidence score (float)
                - length: Number of non-padding tokens in `input_ids`
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        max_seq_length: int = -1,
    ) -> None:
        self.data_path = Path(data_path)
        self.max_seq_length = max_seq_length

        self.samples = None
        self.metadata = {}
        self._binary_tokens = None
        self._binary_offsets = None
        self._binary_lengths = None
        self._binary_scores = None
        self._binary_dtype = None
        self._num_samples = 0

        metadata_file = self.data_path / "metadata.json"
        tokens_file = self.data_path / "tokens.bin"
        preprocessed_file = self.data_path / "preprocessed_data.pt"

        if metadata_file.exists() and tokens_file.exists():
            self._load_binary_format(metadata_file)
            print(f"✓ Loaded {self._num_samples} preprocessed samples (binary format)")
        elif preprocessed_file.exists():
            print(f"Loading preprocessed data from {preprocessed_file}")
            data = torch.load(preprocessed_file, map_location="cpu", weights_only=False)
            self.samples = data["samples"]
            self.metadata = data.get("metadata", {})
            self._num_samples = len(self.samples)
            print(f"✓ Loaded {len(self.samples)} preprocessed samples")
        else:
            raise FileNotFoundError(
                f"Preprocessed data not found in {self.data_path}\n"
                f"Please run scripts/preprocess_confidence_data.py to create the dataset."
            )

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, float]]:
        if self.samples is not None:
            sample = self.samples[idx]
            input_ids = torch.from_numpy(sample["input_ids"]).long()
            confidence_score = sample["confidence_score"]
            length = int(input_ids.shape[0])
        else:
            start = int(self._binary_offsets[idx])
            length = int(self._binary_lengths[idx])
            end = start + length
            np_tokens = np.asarray(self._binary_tokens[start:end], dtype=np.int64)
            input_ids = torch.from_numpy(np_tokens)
            confidence_score = float(self._binary_scores[idx])

        if self.max_seq_length > 0 and len(input_ids) > self.max_seq_length:
            input_ids = input_ids[: self.max_seq_length]
            length = min(length, self.max_seq_length)

        return {
            "input_ids": input_ids,
            "confidence_score": confidence_score,
            "length": length,
        }

    def _load_binary_format(self, metadata_file: Path) -> None:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        files = metadata.get("files", {})
        dtype = np.dtype(metadata.get("dtype", "int32"))
        total_tokens = metadata.get("total_tokens")
        num_samples = int(metadata.get("num_samples"))

        tokens_path = self.data_path / files.get("tokens", "tokens.bin")
        offsets_path = self.data_path / files.get("offsets", "offsets.npy")
        lengths_path = self.data_path / files.get("lengths", "lengths.npy")
        scores_path = self.data_path / files.get("scores", "scores.npy")

        for required in (tokens_path, offsets_path, lengths_path, scores_path):
            if not required.exists():
                raise FileNotFoundError(f"Required dataset file not found: {required}")

        if total_tokens is None:
            file_size = tokens_path.stat().st_size
            total_tokens = file_size // dtype.itemsize
        else:
            total_tokens = int(total_tokens)

        self._binary_tokens = np.memmap(tokens_path, mode="r", dtype=dtype, shape=(total_tokens,))
        self._binary_offsets = np.load(offsets_path, mmap_mode="r")
        self._binary_lengths = np.load(lengths_path, mmap_mode="r")
        self._binary_scores = np.load(scores_path, mmap_mode="r")
        self._binary_dtype = dtype
        self.metadata = metadata
        self._num_samples = num_samples


def get_confidence_collate_fn(max_seq_length: int = -1, pad_id: int = 0):
    """Returns the collate function for confidence dataset (needed in DataLoader).

    The collate function gets a list of dicts with keys `input_ids` and `confidence_score`.
    It returns a dict with batched `input_ids` and `confidence_scores`.
    """
    return partial(_confidence_collate_fn, max_seq_length=max_seq_length, pad_id=pad_id)


def _confidence_collate_fn(
    samples: List[Dict[str, Union[Tensor, float]]], max_seq_length: int = -1, pad_id: int = 0
) -> Dict[str, Tensor]:
    """Collate function for confidence dataset."""
    # Pad input_ids
    seq_tensors = [sample["input_ids"] for sample in samples]
    lengths = torch.tensor(
        [int(sample.get("length", len(sample["input_ids"]))) for sample in samples], dtype=torch.long
    )
    input_ids = torch.nn.utils.rnn.pad_sequence(seq_tensors, batch_first=True, padding_value=pad_id)

    # Truncate if needed
    if max_seq_length > 0:
        input_ids = input_ids[:, :max_seq_length]
        lengths = torch.clamp(lengths, max=max_seq_length)

    # Stack confidence scores
    confidence_scores = torch.tensor([sample["confidence_score"] for sample in samples], dtype=torch.float32)

    return {
        "input_ids": input_ids,
        "labels": confidence_scores,  # Use 'labels' key for consistency with training loop
        "lengths": lengths,
    }


class ListwiseConfidenceDataset(Dataset):
    """Dataset for listwise confidence ranking task.

    Loads binary data created by scripts/preprocess_confidence_data.py with --grouped.

    Data structure (binary):
    - tokens.bin: All tokens flattened
    - offsets.npy: Start index of each answer in tokens.bin
    - lengths.npy: Length of each answer
    - scores.npy: Label/Score of each answer
    - question_offsets.npy: Start index of each question in the *answers* arrays.
      (i.e., question[i] has answers from question_offsets[i] to question_offsets[i+1])
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer,
        max_seq_length: int = -1,
        max_list_size: int = 32,  # Max number of answers per question to load
        pad_id: int = 0,
    ) -> None:
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_list_size = max_list_size
        self.pad_id = pad_id

        self.metadata = {}
        self._binary_tokens = None
        self._binary_offsets = None
        self._binary_lengths = None
        self._binary_scores = None
        self._question_offsets = None
        self._num_questions = 0

        metadata_file = self.data_path / "metadata.json"

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Metadata not found in {self.data_path}. Please run preprocess_confidence_data.py --grouped."
            )

        self._load_binary_format(metadata_file)
        print(f"✓ Loaded {self._num_questions} questions (binary format)")

    def _load_binary_format(self, metadata_file: Path) -> None:
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        files = metadata.get("files", {})
        dtype = np.dtype(metadata.get("dtype", "int32"))
        total_tokens = metadata.get("total_tokens")
        num_samples = int(metadata.get("num_samples"))  # Total answers

        # New field for grouped data
        num_questions = metadata.get("num_questions")
        is_grouped = metadata.get("grouped", False)

        if not is_grouped or num_questions is None:
            raise ValueError("Dataset at {self.data_path} is not in grouped/listwise format.")

        tokens_path = self.data_path / files.get("tokens", "tokens.bin")
        offsets_path = self.data_path / files.get("offsets", "offsets.npy")
        lengths_path = self.data_path / files.get("lengths", "lengths.npy")
        scores_path = self.data_path / files.get("scores", "scores.npy")
        q_offsets_path = self.data_path / files.get("question_offsets", "question_offsets.npy")

        for required in (tokens_path, offsets_path, lengths_path, scores_path, q_offsets_path):
            if not required.exists():
                raise FileNotFoundError(f"Required dataset file not found: {required}")

        if total_tokens is None:
            file_size = tokens_path.stat().st_size
            total_tokens = file_size // dtype.itemsize
        else:
            total_tokens = int(total_tokens)

        # Load Memmaps
        self._binary_tokens = np.memmap(tokens_path, mode="r", dtype=dtype, shape=(total_tokens,))
        self._binary_offsets = np.load(offsets_path, mmap_mode="r")
        self._binary_lengths = np.load(lengths_path, mmap_mode="r")
        self._binary_scores = np.load(scores_path, mmap_mode="r")

        # Question offsets: Shape (N_questions + 1,)
        # It maps question_idx -> start_answer_idx
        # The number of answers for question i is q_offsets[i+1] - q_offsets[i]
        # We need to ensure we can safely read i+1.
        # If the file stores N+1 items, we can read straight.
        # If the file stores N items, we need to infer the last one from total_samples.
        # Our preprocess script writes N+1 items if logic is correct, or we check shape.

        self._question_offsets = np.load(q_offsets_path, mmap_mode="r")

        # Verify shape
        if self._question_offsets.shape[0] < num_questions:
            # Fallback logic if needed, but erroring is safer
            raise ValueError("Question offsets file seems truncated.")

        self._binary_dtype = dtype
        self.metadata = metadata
        self._num_questions = num_questions

    def __len__(self) -> int:
        return self._num_questions

    def __getitem__(self, idx: int) -> Dict[str, Union[Tensor, float]]:
        # 1. Determine range of answers for this question
        start_ans_idx = self._question_offsets[idx]

        # Valid next index check
        if idx + 1 < self._question_offsets.shape[0]:
            end_ans_idx = self._question_offsets[idx + 1]
        else:
            # Should not happen if we stored N+1, but as fallback:
            end_ans_idx = len(self._binary_scores)

        # Number of available answers
        num_answers = end_ans_idx - start_ans_idx

        # 2. Select indices (Sampling if too many)
        answer_indices = np.arange(start_ans_idx, end_ans_idx)

        if num_answers > self.max_list_size:
            # Shuffle and pick max_list_size
            # We want to pick relative indices then map back to absolute
            rel_indices = np.random.permutation(num_answers)[: self.max_list_size]
            selected_absolute_indices = answer_indices[rel_indices]
        else:
            # Shuffle all
            np.random.shuffle(answer_indices)
            selected_absolute_indices = answer_indices

        # 3. Load data for selected answers
        input_ids_list = []
        labels_list = []
        lengths_list = []

        for ans_idx in selected_absolute_indices:
            token_start = self._binary_offsets[ans_idx]
            token_len = self._binary_lengths[ans_idx]
            token_end = token_start + token_len

            np_tokens = np.asarray(self._binary_tokens[token_start:token_end], dtype=np.int64)
            input_ids = torch.from_numpy(np_tokens)
            label = float(self._binary_scores[ans_idx])

            # Truncate if needed (though preprocessing usually handles it, but good to be safe)
            if self.max_seq_length > 0 and len(input_ids) > self.max_seq_length:
                input_ids = input_ids[: self.max_seq_length]
                token_len = self.max_seq_length

            input_ids_list.append(input_ids)
            labels_list.append(label)
            lengths_list.append(int(token_len))

        return {
            "input_ids_list": input_ids_list,  # List[Tensor]
            "labels_list": labels_list,  # List[float]
            "lengths_list": lengths_list,  # List[int]
        }


def get_listwise_collate_fn(max_seq_length: int = -1, pad_id: int = 0):
    return partial(_listwise_collate_fn, max_seq_length=max_seq_length, pad_id=pad_id)


def _listwise_collate_fn(samples: List[Dict], max_seq_length: int = -1, pad_id: int = 0) -> Dict[str, Tensor]:
    """
    Collate function for listwise data.
    Input: List of dicts, each containing lists of tensors/values.
    Output: Flattened batch (B*K, L) with an index mapping or just (B, K, L) if K is fixed?
    Since K can vary (some questions have < 32 answers), and for efficiency,
    it's often better to just flatten everything and keep track of "batch_index" or group boundaries.

    However, standard InfoNCE implementations often expect (B, K, L).
    Let's pad to max K in the batch.
    """

    batch_input_ids = []
    batch_labels = []
    batch_lengths = []

    # Flatten everything first to pad sequence
    all_input_ids = []
    for sample in samples:
        all_input_ids.extend(sample["input_ids_list"])

    # Pad all sequences in the batch
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(all_input_ids, batch_first=True, padding_value=pad_id)

    if max_seq_length > 0:
        padded_input_ids = padded_input_ids[:, :max_seq_length]

    # Re-structure into (B, max_K, L)
    # We need to pad along the K dimension as well
    batch_size = len(samples)
    max_k = max(len(s["input_ids_list"]) for s in samples)
    seq_len = padded_input_ids.shape[1]

    final_input_ids = torch.full((batch_size, max_k, seq_len), pad_id, dtype=torch.long)
    final_labels = torch.full((batch_size, max_k), -1.0, dtype=torch.float)  # -1 for padding/masking
    final_lengths = torch.zeros((batch_size, max_k), dtype=torch.long)
    mask = torch.zeros((batch_size, max_k), dtype=torch.bool)

    current_idx = 0
    for i, sample in enumerate(samples):
        k = len(sample["input_ids_list"])

        # Copy tokens
        final_input_ids[i, :k, :] = padded_input_ids[current_idx : current_idx + k, :]

        # Copy labels
        final_labels[i, :k] = torch.tensor(sample["labels_list"], dtype=torch.float)

        # Copy lengths
        # Truncate lengths if they exceed max_seq_length (due to padding above)
        lens = torch.tensor(sample["lengths_list"], dtype=torch.long)
        if max_seq_length > 0:
            lens = torch.clamp(lens, max=max_seq_length)
        final_lengths[i, :k] = lens

        mask[i, :k] = True
        current_idx += k

    return {
        "input_ids": final_input_ids,  # (B, K, L)
        "labels": final_labels,  # (B, K)
        "lengths": final_lengths,  # (B, K)
        "mask": mask,  # (B, K) - True for valid items
    }
