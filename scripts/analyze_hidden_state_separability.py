#!/usr/bin/env python3
"""
Hidden State Separability Analysis (8-GPU Data Parallel)

Uses Lightning Fabric for 8-GPU data parallel inference.
Each GPU processes 1/8 of the data, then results are gathered.

Usage (via torchrun for 8 GPUs):
    torchrun --nproc_per_node 8 scripts/analyze_hidden_state_separability.py \
        --checkpoint_dir /path/to/checkpoint \
        --tokenizer_dir /path/to/tokenizer \
        --dataset1 data/validation_2000_qr.parquet \
        --dataset2 data/validation_2000_paired_qr.parquet \
        --max_samples 2000 \
        --output_dir ./separability_analysis
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import lightning as L
import matplotlib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from litgpt import Config, Tokenizer
from litgpt.model import GPT


def load_model_with_fabric(
    checkpoint_dir: Path,
    tokenizer_dir: Path = None,
    precision: str = "bf16-true",
    devices: int = 8,
    use_fsdp: bool = True,
) -> Tuple[L.Fabric, GPT, Tokenizer, Config]:
    """Load model using Lightning Fabric with multi-GPU support.

    Args:
        use_fsdp: If True, use FSDP for model sharding (required for large models).
                  If False, use DDP (model must fit on single GPU).
    """
    from litgpt.model import Block

    # Initialize strategy
    if devices > 1:
        if use_fsdp:
            from lightning.fabric.strategies import FSDPStrategy

            strategy = FSDPStrategy(
                auto_wrap_policy={Block},  # Shard at Block level
                activation_checkpointing_policy={Block},  # Trade compute for memory
                state_dict_type="full",
                limit_all_gathers=True,
                cpu_offload=True,  # Offload params to CPU when not in use
            )
        else:
            strategy = "ddp"
    else:
        strategy = "auto"

    fabric = L.Fabric(
        devices=devices,
        precision=precision,
        strategy=strategy,
        accelerator="cpu" if devices == 1 and not torch.cuda.is_available() else "auto",
    )
    fabric.launch()

    config = Config.from_file(checkpoint_dir / "model_config.yaml")

    tok_path = tokenizer_dir if tokenizer_dir else checkpoint_dir
    tokenizer = Tokenizer(tok_path)

    if fabric.global_rank == 0:
        print(f"Loaded tokenizer from {tok_path}")
        print(f"Loading model from {checkpoint_dir}...")
        strategy_name = "FSDP" if (devices > 1 and use_fsdp) else ("DDP" if devices > 1 else "single")
        print(f"Using {fabric.world_size} GPUs with {strategy_name} strategy")

    checkpoint_path = checkpoint_dir / "lit_model.pth"

    # For both FSDP and DDP: use empty_init=True for multi-GPU, then load with Fabric
    # This is the correct pattern used in confidence.py - FSDP shards the empty model first,
    # then load_checkpoint handles distributing weights properly
    with fabric.init_module(empty_init=(devices > 1)):
        model = GPT(config)

    model.eval()
    model = fabric.setup_module(model)

    # Use Fabric-aware checkpoint loading (handles FSDP correctly)
    if fabric.global_rank == 0:
        print("Loading checkpoint weights...")

    from litgpt.utils import load_checkpoint

    load_checkpoint(fabric, model, checkpoint_path, strict=False)

    if fabric.global_rank == 0:
        print(f"Model loaded on {fabric.world_size} GPUs")

    return fabric, model, tokenizer, config


def extract_hidden_states_batch(
    fabric: L.Fabric,
    model: GPT,
    tokenizer: Tokenizer,
    prompts: List[List[dict]],
    max_seq_length: int = 4096,
    pooling: str = "last",
) -> np.ndarray:
    """Extract hidden states for a batch of prompts.

    Uses the model's forward pass properly to be FSDP-compatible.
    Captures the hidden states from the final layer norm (ln_f) output.
    """

    if len(prompts) == 0:
        return np.array([])

    # Format and tokenize all prompts
    all_input_ids = []
    all_lengths = []

    for prompt in prompts:
        text = ""
        for msg in prompt:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"

        input_ids = tokenizer.encode(text, max_length=max_seq_length)
        all_input_ids.append(input_ids)
        all_lengths.append(len(input_ids))

    # Pad to same length
    max_len = min(max(all_lengths), max_seq_length)
    batch_size = len(prompts)

    padded_batch = torch.zeros(batch_size, max_len, dtype=torch.long, device=fabric.device)
    for i, ids in enumerate(all_input_ids):
        seq_len = min(len(ids), max_len)
        padded_batch[i, :seq_len] = ids[:seq_len]

    # Use hook to capture hidden states from ln_f (final layer norm)
    captured_hidden_states = {}

    def capture_hook(module, input, output):
        # output is the hidden states after ln_f
        captured_hidden_states["ln_f_output"] = output.detach()

    # Get the underlying model (unwrap FSDP if needed)
    # For FSDP, we need to access the original module structure
    if hasattr(model, "_forward_module"):
        # FSDP wrapped model
        base_model = model._forward_module
    elif hasattr(model, "module"):
        # DDP wrapped model
        base_model = model.module
    else:
        base_model = model

    # Register hook on ln_f
    handle = base_model.transformer.ln_f.register_forward_hook(capture_hook)

    try:
        # Forward pass through the wrapped model (this triggers FSDP param gathering)
        with torch.no_grad():
            # Use the model's forward which handles all internals properly
            # We just need the hidden states, so we pass through and capture via hook
            _ = model(padded_batch)  # This will trigger our hook on ln_f
    finally:
        # Always remove the hook
        handle.remove()

    # Get captured hidden states
    x = captured_hidden_states["ln_f_output"]

    # Pooling (with float() for bfloat16 compatibility)
    hidden_states = []
    for i, length in enumerate(all_lengths):
        actual_len = min(length, max_len)
        if pooling == "mean":
            hidden_states.append(x[i, :actual_len, :].float().mean(dim=0).cpu().numpy())
        else:  # "last"
            hidden_states.append(x[i, actual_len - 1, :].float().cpu().numpy())

    return np.array(hidden_states)


def extract_all_layer_hidden_states_batch(
    fabric: L.Fabric,
    model: GPT,
    tokenizer: Tokenizer,
    prompts: List[List[dict]],
    max_seq_length: int = 4096,
    pooling: str = "last",
) -> np.ndarray:
    """Extract hidden states from ALL layers for a batch of prompts.

    Uses forward hooks to be FSDP-compatible.

    Returns: np.ndarray of shape (batch_size, n_layers+1, hidden_dim)
             Index 0 is embedding layer output, indices 1..n_layers are transformer block outputs
    """
    if len(prompts) == 0:
        return np.array([])

    # Format and tokenize
    all_input_ids = []
    all_lengths = []

    for prompt in prompts:
        text = ""
        for msg in prompt:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"

        input_ids = tokenizer.encode(text, max_length=max_seq_length)
        all_input_ids.append(input_ids)
        all_lengths.append(len(input_ids))

    max_len = min(max(all_lengths), max_seq_length)
    batch_size = len(prompts)

    padded_batch = torch.zeros(batch_size, max_len, dtype=torch.long, device=fabric.device)
    for i, ids in enumerate(all_input_ids):
        seq_len = min(len(ids), max_len)
        padded_batch[i, :seq_len] = ids[:seq_len]

    # Get the underlying model (unwrap FSDP/DDP if needed)
    if hasattr(model, "_forward_module"):
        base_model = model._forward_module
    elif hasattr(model, "module"):
        base_model = model.module
    else:
        base_model = model

    n_layers = len(base_model.transformer.h)

    # Storage for captured hidden states
    captured_outputs = {}

    # Hook for embedding layer output (wte)
    def wte_hook(module, input, output):
        captured_outputs["wte"] = output.detach()

    # Hooks for each transformer block
    def make_block_hook(layer_idx):
        def block_hook(module, input, output):
            captured_outputs[f"block_{layer_idx}"] = output.detach()

        return block_hook

    # Register all hooks
    handles = []

    # Hook on wte (embedding layer)
    handles.append(base_model.transformer.wte.register_forward_hook(wte_hook))

    # Hook on each block
    for idx, block in enumerate(base_model.transformer.h):
        handles.append(block.register_forward_hook(make_block_hook(idx)))

    try:
        # Forward pass through the wrapped model
        with torch.no_grad():
            _ = model(padded_batch)
    finally:
        # Always remove all hooks
        for handle in handles:
            handle.remove()

    # Process captured outputs into layer_hidden_states
    layer_hidden_states = []

    # Embedding layer (apply scaling if needed)
    x_emb = captured_outputs["wte"]
    if base_model.config.scale_embeddings:
        x_emb = x_emb * (base_model.config.n_embd**0.5)

    # Pool embedding layer
    emb_pooled = []
    for i, length in enumerate(all_lengths):
        actual_len = min(length, max_len)
        if pooling == "mean":
            emb_pooled.append(x_emb[i, :actual_len, :].float().mean(dim=0).cpu().numpy())
        else:
            emb_pooled.append(x_emb[i, actual_len - 1, :].float().cpu().numpy())
    layer_hidden_states.append(np.array(emb_pooled))

    # Transformer block outputs
    for layer_idx in range(n_layers):
        x_layer = captured_outputs[f"block_{layer_idx}"]

        layer_pooled = []
        for i, length in enumerate(all_lengths):
            actual_len = min(length, max_len)
            if pooling == "mean":
                layer_pooled.append(x_layer[i, :actual_len, :].float().mean(dim=0).cpu().numpy())
            else:
                layer_pooled.append(x_layer[i, actual_len - 1, :].float().cpu().numpy())
        layer_hidden_states.append(np.array(layer_pooled))

    # Stack: [n_layers+1, batch_size, hidden_dim] -> transpose to [batch_size, n_layers+1, hidden_dim]
    all_layers = np.stack(layer_hidden_states, axis=1)  # [batch_size, n_layers+1, hidden_dim]
    return all_layers


def load_dataset_label(parquet_path: Path, max_samples: int = 100) -> Tuple[List, List[int]]:
    """Load label-based dataset (sys_extra_str.parquet format with ground_truth 0/1)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    prompts, labels = [], []

    for batch in pf.iter_batches(columns=["prompt", "reward_model"]):
        batch_dict = batch.to_pydict()
        for prompt, rm in zip(batch_dict["prompt"], batch_dict["reward_model"]):
            gt = rm.get("ground_truth", "0")
            label = int(gt) if gt in ("0", "1") else (1 if gt.lower() == "true" else 0)
            prompts.append(prompt)
            labels.append(label)
            if len(prompts) >= max_samples:
                break
        if len(prompts) >= max_samples:
            break

    return prompts, labels


def load_dataset_paired(parquet_path: Path, max_samples: int = 100) -> Tuple[List, List[int]]:
    """Load correctness-based paired dataset."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    prompts, labels = [], []
    count = 0

    for batch in pf.iter_batches(columns=["chosen_prompt", "rejected_prompt"]):
        batch_dict = batch.to_pydict()
        for chosen, rejected in zip(batch_dict["chosen_prompt"], batch_dict["rejected_prompt"]):
            prompts.append(chosen)
            labels.append(1)
            prompts.append(rejected)
            labels.append(0)
            count += 1
            if count >= max_samples // 2:
                break
        if count >= max_samples // 2:
            break

    return prompts, labels


def compute_cosine_similarity(pos_vectors: np.ndarray, neg_vectors: np.ndarray) -> float:
    """Compute cosine similarity between centroids."""
    pos_centroid = np.mean(pos_vectors, axis=0)
    neg_centroid = np.mean(neg_vectors, axis=0)
    pos_norm = pos_centroid / (np.linalg.norm(pos_centroid) + 1e-8)
    neg_norm = neg_centroid / (np.linalg.norm(neg_centroid) + 1e-8)
    return float(np.dot(pos_norm, neg_norm))


def run_linear_probe(features: np.ndarray, labels: np.ndarray) -> Dict:
    """Run logistic regression and compute AUC."""
    n = len(labels)
    indices = np.random.permutation(n)
    split = int(0.8 * n)

    X_train, X_test = features[indices[:split]], features[indices[split:]]
    y_train, y_test = labels[indices[:split]], labels[indices[split:]]

    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(X_train, y_train)

    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except ValueError:
        auc = 0.5

    return {
        "auc": float(auc),
        "train_accuracy": float(clf.score(X_train, y_train)),
        "test_accuracy": float(clf.score(X_test, y_test)),
    }


def run_mlp_probe(features: np.ndarray, labels: np.ndarray) -> Dict:
    """Run MLP classifier (non-linear probe) and compute AUC.

    Uses a lightweight 2-layer MLP: hidden_layer_sizes=(256, 64)
    """
    from sklearn.preprocessing import StandardScaler

    n = len(labels)
    indices = np.random.permutation(n)
    split = int(0.8 * n)

    X_train, X_test = features[indices[:split]], features[indices[split:]]
    y_train, y_test = labels[indices[:split]], labels[indices[split:]]

    # Scale features for better MLP convergence
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = MLPClassifier(
        hidden_layer_sizes=(256, 64),  # 2-layer MLP
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=False,
    )
    clf.fit(X_train_scaled, y_train)

    y_pred_proba = clf.predict_proba(X_test_scaled)[:, 1]
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except ValueError:
        auc = 0.5

    return {
        "auc": float(auc),
        "train_accuracy": float(clf.score(X_train_scaled, y_train)),
        "test_accuracy": float(clf.score(X_test_scaled, y_test)),
    }


def run_layer_wise_probe(all_layer_features: np.ndarray, labels: np.ndarray) -> Dict:
    """Run linear probe on EACH layer separately.

    Args:
        all_layer_features: shape [n_samples, n_layers+1, hidden_dim]
        labels: shape [n_samples]

    Returns: dict with per-layer AUC values
    """
    n_samples, n_layers, hidden_dim = all_layer_features.shape
    layer_aucs = []
    layer_results = []

    # Split data once
    indices = np.random.permutation(n_samples)
    split = int(0.8 * n_samples)
    train_idx, test_idx = indices[:split], indices[split:]
    y_train, y_test = labels[train_idx], labels[test_idx]

    for layer_idx in range(n_layers):
        X = all_layer_features[:, layer_idx, :]
        X_train, X_test = X[train_idx], X[test_idx]

        clf = LogisticRegression(max_iter=500, solver="lbfgs", C=1.0)
        try:
            clf.fit(X_train, y_train)
            y_pred_proba = clf.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
        except Exception:
            auc = 0.5

        layer_aucs.append(float(auc))
        layer_results.append({"layer": layer_idx, "auc": float(auc)})

    best_layer = int(np.argmax(layer_aucs))
    return {
        "layer_aucs": layer_aucs,
        "best_layer": best_layer,
        "best_auc": layer_aucs[best_layer],
        "per_layer": layer_results,
    }


def run_gated_layer_probe(all_layer_features: np.ndarray, labels: np.ndarray) -> Dict:
    """Learn gating weights to combine all layers, then classify.

    Uses a simple 2-step approach:
    1. Concatenate all layers -> train MLP -> get gating weights from first layer
    2. Report weighted combination AUC

    Args:
        all_layer_features: shape [n_samples, n_layers+1, hidden_dim]
        labels: shape [n_samples]
    """
    from sklearn.preprocessing import StandardScaler

    n_samples, n_layers, hidden_dim = all_layer_features.shape

    # Split data
    indices = np.random.permutation(n_samples)
    split = int(0.8 * n_samples)
    train_idx, test_idx = indices[:split], indices[split:]
    y_train, y_test = labels[train_idx], labels[test_idx]

    # Method 1: Concatenate all layers
    X_concat = all_layer_features.reshape(n_samples, -1)  # [n_samples, n_layers * hidden_dim]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_concat[train_idx])
    X_test_scaled = scaler.transform(X_concat[test_idx])

    clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=42, verbose=False)
    clf.fit(X_train_scaled, y_train)

    y_pred_proba = clf.predict_proba(X_test_scaled)[:, 1]
    try:
        concat_auc = roc_auc_score(y_test, y_pred_proba)
    except ValueError:
        concat_auc = 0.5

    # Method 2: Mean across all layers
    X_mean = all_layer_features.mean(axis=1)  # [n_samples, hidden_dim]
    scaler2 = StandardScaler()
    X_train_mean = scaler2.fit_transform(X_mean[train_idx])
    X_test_mean = scaler2.transform(X_mean[test_idx])

    clf2 = LogisticRegression(max_iter=500, solver="lbfgs")
    clf2.fit(X_train_mean, y_train)
    y_pred_proba2 = clf2.predict_proba(X_test_mean)[:, 1]
    try:
        mean_auc = roc_auc_score(y_test, y_pred_proba2)
    except ValueError:
        mean_auc = 0.5

    return {
        "concat_all_layers_auc": float(concat_auc),
        "mean_all_layers_auc": float(mean_auc),
    }


def compute_layer_consistency(all_layer_features: np.ndarray, labels: np.ndarray) -> Dict:
    """Analyze consistency across layers.

    Computes:
    1. Average cosine similarity between adjacent layers
    2. Pos/Neg divergence by layer (cosine between pos and neg centroids per layer)
    """
    n_samples, n_layers, hidden_dim = all_layer_features.shape
    pos_mask = labels == 1
    neg_mask = labels == 0

    # Per-layer pos/neg cosine similarity
    layer_pos_neg_cosine = []
    for layer_idx in range(n_layers):
        pos_features = all_layer_features[pos_mask, layer_idx, :]
        neg_features = all_layer_features[neg_mask, layer_idx, :]

        pos_centroid = pos_features.mean(axis=0)
        neg_centroid = neg_features.mean(axis=0)

        pos_norm = pos_centroid / (np.linalg.norm(pos_centroid) + 1e-8)
        neg_norm = neg_centroid / (np.linalg.norm(neg_centroid) + 1e-8)

        cosine = float(np.dot(pos_norm, neg_norm))
        layer_pos_neg_cosine.append(cosine)

    # Adjacent layer similarity (how much representation changes between layers)
    adjacent_similarities = []
    for layer_idx in range(n_layers - 1):
        layer_a = all_layer_features[:, layer_idx, :].mean(axis=0)
        layer_b = all_layer_features[:, layer_idx + 1, :].mean(axis=0)

        a_norm = layer_a / (np.linalg.norm(layer_a) + 1e-8)
        b_norm = layer_b / (np.linalg.norm(layer_b) + 1e-8)

        sim = float(np.dot(a_norm, b_norm))
        adjacent_similarities.append(sim)

    return {
        "layer_pos_neg_cosine": layer_pos_neg_cosine,
        "adjacent_layer_similarity": adjacent_similarities,
        "min_pos_neg_cosine": min(layer_pos_neg_cosine),
        "min_pos_neg_cosine_layer": int(np.argmin(layer_pos_neg_cosine)),
    }


def create_layer_analysis_plot(
    layer_aucs: List[float],
    layer_pos_neg_cosine: List[float],
    output_path: Path,
    title: str = "Layer-wise Analysis",
) -> None:
    """Create a visualization with layer-wise AUC and pos/neg cosine curves."""
    n_layers = len(layer_aucs)
    layers = list(range(n_layers))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Layer-wise AUC
    ax1.plot(layers, layer_aucs, "b-o", linewidth=2, markersize=4)
    ax1.axhline(y=0.5, color="r", linestyle="--", label="Random (0.5)")
    ax1.set_xlabel("Layer Index")
    ax1.set_ylabel("Linear Probe AUC")
    ax1.set_title(f"{title}\nLayer-wise AUC")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.3, 0.9)

    # Plot 2: Pos/Neg Cosine Similarity by Layer
    ax2.plot(layers, layer_pos_neg_cosine, "g-o", linewidth=2, markersize=4)
    ax2.axhline(y=1.0, color="r", linestyle="--", label="Identical (1.0)")
    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel("Pos/Neg Centroid Cosine")
    ax2.set_title(f"{title}\nPos/Neg Separation by Layer")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0.9, 1.01)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def create_visualization(
    features: np.ndarray, labels: np.ndarray, title: str, output_dir: Path, name_prefix: str
) -> Tuple[str, str]:
    """Create both PCA and t-SNE 2D visualizations.

    Returns: (pca_path, tsne_path)
    """
    n_samples, n_features = features.shape
    pos_mask, neg_mask = labels == 1, labels == 0

    # 1. PCA to 2D directly
    pca_2d = PCA(n_components=2)
    features_pca_2d = pca_2d.fit_transform(features)
    explained_var = sum(pca_2d.explained_variance_ratio_) * 100

    pca_path = output_dir / f"{name_prefix}_pca.png"
    print(f"  Creating PCA visualization: {pca_path}")
    print(f"    PCA 2D explained variance: {explained_var:.1f}%")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        features_pca_2d[neg_mask, 0],
        features_pca_2d[neg_mask, 1],
        c="red",
        alpha=0.6,
        label=f"Negative (n={neg_mask.sum()})",
        s=30,
    )
    ax.scatter(
        features_pca_2d[pos_mask, 0],
        features_pca_2d[pos_mask, 1],
        c="green",
        alpha=0.6,
        label=f"Positive (n={pos_mask.sum()})",
        s=30,
    )
    ax.set_title(f"{title}\nPCA (explained variance: {explained_var:.1f}%)", fontsize=14)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(pca_path, dpi=150)
    plt.close()

    # 2. t-SNE (with PCA preprocessing to 50D first)
    pca_dim = min(50, n_features, n_samples - 1)
    pca_prep = PCA(n_components=pca_dim)
    features_pca_prep = pca_prep.fit_transform(features)

    tsne_perp = min(30, n_samples - 1)
    tsne = TSNE(n_components=2, perplexity=tsne_perp, random_state=42, max_iter=1000)
    features_tsne = tsne.fit_transform(features_pca_prep)

    tsne_path = output_dir / f"{name_prefix}_tsne.png"
    print(f"  Creating t-SNE visualization: {tsne_path}")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        features_tsne[neg_mask, 0],
        features_tsne[neg_mask, 1],
        c="red",
        alpha=0.6,
        label=f"Negative (n={neg_mask.sum()})",
        s=30,
    )
    ax.scatter(
        features_tsne[pos_mask, 0],
        features_tsne[pos_mask, 1],
        c="green",
        alpha=0.6,
        label=f"Positive (n={pos_mask.sum()})",
        s=30,
    )
    ax.set_title(f"{title}\nt-SNE", fontsize=14)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(tsne_path, dpi=150)
    plt.close()

    return str(pca_path), str(tsne_path)


def analyze_dataset_distributed(
    name: str,
    prompts: List,
    labels: List[int],
    fabric: L.Fabric,
    model: GPT,
    tokenizer: Tokenizer,
    output_dir: Path,
    batch_size: int = 8,
    pooling: str = "last",
) -> Dict:
    """Run distributed analysis across all GPUs."""

    if fabric.global_rank == 0:
        print(f"\n{'=' * 60}")
        print(f"Analyzing: {name}")
        print(f"{'=' * 60}")

    # Shard data across GPUs
    world_size = fabric.world_size
    rank = fabric.global_rank
    total_samples = len(prompts)

    # Calculate shard boundaries
    samples_per_gpu = total_samples // world_size
    start_idx = rank * samples_per_gpu
    end_idx = start_idx + samples_per_gpu if rank < world_size - 1 else total_samples

    local_prompts = prompts[start_idx:end_idx]
    local_labels = labels[start_idx:end_idx]

    if fabric.global_rank == 0:
        print(f"Total samples: {total_samples}, Per GPU: ~{samples_per_gpu}")
        print(f"Extracting hidden states (batch_size={batch_size})...")

    # Extract features for local shard
    local_features = []
    for i in tqdm(range(0, len(local_prompts), batch_size), desc=f"GPU {rank}", disable=(rank != 0)):
        batch_prompts = local_prompts[i : i + batch_size]
        batch_features = extract_hidden_states_batch(fabric, model, tokenizer, batch_prompts, pooling=pooling)
        if len(batch_features) > 0:
            local_features.append(batch_features)

    if local_features:
        local_features = np.vstack(local_features)
    else:
        local_features = np.array([])

    local_labels_arr = np.array(local_labels)

    # Gather all features to rank 0
    fabric.barrier()

    # Convert to tensors for gathering
    local_features_tensor = torch.tensor(local_features, device=fabric.device, dtype=torch.float32)
    local_labels_tensor = torch.tensor(local_labels_arr, device=fabric.device, dtype=torch.long)

    # Gather sizes first (for variable length gathering)
    local_size = torch.tensor([len(local_features)], device=fabric.device)
    all_sizes = fabric.all_gather(local_size)  # [world_size, 1]

    # Gather features and labels
    all_features_list = fabric.all_gather(local_features_tensor)  # [world_size, local_n, hidden_dim]
    all_labels_list = fabric.all_gather(local_labels_tensor)  # [world_size, local_n]

    # Only rank 0 does analysis
    if fabric.global_rank == 0:
        # Concatenate gathered data
        all_features = all_features_list.reshape(-1, all_features_list.shape[-1]).cpu().numpy()
        all_labels = all_labels_list.reshape(-1).cpu().numpy()

        # Remove any padding (if sizes were unequal)
        total_real_samples = all_sizes.sum().item()
        all_features = all_features[:total_real_samples]
        all_labels = all_labels[:total_real_samples]

        print(f"Gathered features shape: {all_features.shape}")
        print(f"Label distribution: pos={sum(all_labels == 1)}, neg={sum(all_labels == 0)}")

        # 1. Cosine Similarity
        pos_mask, neg_mask = all_labels == 1, all_labels == 0
        cosine_sim = compute_cosine_similarity(all_features[pos_mask], all_features[neg_mask])
        print(f"\n1. Cosine Similarity (centroids): {cosine_sim:.4f}")

        # 2. Linear Probe
        probe_results = run_linear_probe(all_features, all_labels)
        print(f"\n2. Linear Probe Results:")
        print(f"   AUC: {probe_results['auc']:.4f}")

        # 3. MLP Probe (non-linear)
        mlp_results = run_mlp_probe(all_features, all_labels)
        print(f"\n3. MLP Probe Results:")
        print(f"   AUC: {mlp_results['auc']:.4f}")

        # 4. Visualization (both PCA and t-SNE)
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").lower()
        output_dir.mkdir(parents=True, exist_ok=True)
        pca_path, tsne_path = create_visualization(
            all_features,
            all_labels,
            f"{name}\nLinear AUC={probe_results['auc']:.3f}, MLP AUC={mlp_results['auc']:.3f}",
            output_dir,
            safe_name,
        )

        return {
            "name": name,
            "n_samples": len(all_labels),
            "cosine_similarity": cosine_sim,
            "linear_probe": probe_results,
            "mlp_probe": mlp_results,
            "pca_path": pca_path,
            "tsne_path": tsne_path,
        }
        return None


def analyze_layers_distributed(
    name: str,
    prompts: List,
    labels: List[int],
    fabric: L.Fabric,
    model: GPT,
    tokenizer: Tokenizer,
    output_dir: Path,
    batch_size: int = 8,
    pooling: str = "last",
) -> Dict:
    """Run multi-layer analysis across all GPUs."""
    if fabric.global_rank == 0:
        print(f"\n{'=' * 60}")
        print(f"Layer-wise Analysis: {name}")
        print(f"{'=' * 60}")

    # Shard data across GPUs
    world_size = fabric.world_size
    rank = fabric.global_rank
    total_samples = len(prompts)
    samples_per_gpu = total_samples // world_size
    start_idx = rank * samples_per_gpu
    end_idx = start_idx + samples_per_gpu if rank < world_size - 1 else total_samples

    local_prompts = prompts[start_idx:end_idx]
    local_labels = labels[start_idx:end_idx]

    if fabric.global_rank == 0:
        print(f"Total samples: {total_samples}, Per GPU: ~{samples_per_gpu}")
        print(f"Extracting hidden states from ALL layers (batch_size={batch_size})...")

    # Extract all layer features
    local_features = []
    for i in tqdm(range(0, len(local_prompts), batch_size), desc=f"GPU {rank}", disable=(rank != 0)):
        batch_prompts = local_prompts[i : i + batch_size]
        batch_features = extract_all_layer_hidden_states_batch(fabric, model, tokenizer, batch_prompts, pooling=pooling)
        if len(batch_features) > 0:
            local_features.append(batch_features)

    if local_features:
        local_features = np.vstack(local_features)  # [local_n, n_layers+1, hidden_dim]
    else:
        local_features = np.array([])

    local_labels_arr = np.array(local_labels)

    # Gather to rank 0
    fabric.barrier()

    n_layers = local_features.shape[1] if len(local_features) > 0 else 0
    hidden_dim = local_features.shape[2] if len(local_features) > 0 else 0

    # Flatten for gathering, then reshape
    local_flat = local_features.reshape(-1) if len(local_features) > 0 else np.array([])
    local_flat_tensor = torch.tensor(local_flat, device=fabric.device, dtype=torch.float32)
    local_labels_tensor = torch.tensor(local_labels_arr, device=fabric.device, dtype=torch.long)
    local_size = torch.tensor([len(local_features)], device=fabric.device)

    all_sizes = fabric.all_gather(local_size)
    all_flat_list = fabric.all_gather(local_flat_tensor)
    all_labels_list = fabric.all_gather(local_labels_tensor)

    # Only rank 0 does analysis
    if fabric.global_rank == 0:
        # Reconstruct
        total_real = all_sizes.sum().item()
        all_flat = all_flat_list.reshape(-1).cpu().numpy()
        all_labels = all_labels_list.reshape(-1).cpu().numpy()[:total_real]
        all_features = all_flat[: total_real * n_layers * hidden_dim].reshape(total_real, n_layers, hidden_dim)

        print(f"Gathered features shape: {all_features.shape}")

        # Layer-wise probe
        print("\n--- Layer-wise Linear Probe ---")
        layer_results = run_layer_wise_probe(all_features, all_labels)
        print(f"Best layer: {layer_results['best_layer']} with AUC: {layer_results['best_auc']:.4f}")

        # Gated layer probe
        print("\n--- Gated/Combined Layer Probe ---")
        gated_results = run_gated_layer_probe(all_features, all_labels)
        print(f"Concat all layers AUC: {gated_results['concat_all_layers_auc']:.4f}")
        print(f"Mean all layers AUC: {gated_results['mean_all_layers_auc']:.4f}")

        # Layer consistency
        print("\n--- Layer Consistency Analysis ---")
        consistency = compute_layer_consistency(all_features, all_labels)
        print(
            f"Min pos/neg cosine at layer {consistency['min_pos_neg_cosine_layer']}: {consistency['min_pos_neg_cosine']:.4f}"
        )

        # Create layer analysis plot
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").lower()
        output_dir.mkdir(parents=True, exist_ok=True)
        layer_plot_path = output_dir / f"{safe_name}_layer_analysis.png"
        create_layer_analysis_plot(
            layer_results["layer_aucs"], consistency["layer_pos_neg_cosine"], layer_plot_path, name
        )

        return {
            "name": name,
            "n_samples": total_real,
            "n_layers": n_layers,
            "layer_wise_probe": layer_results,
            "gated_probe": gated_results,
            "layer_consistency": consistency,
            "layer_plot_path": str(layer_plot_path),
        }
    else:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_dir", type=Path, default=None)
    parser.add_argument("--dataset1", type=Path)
    parser.add_argument("--dataset2", type=Path)
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--output_dir", type=Path, default=Path("./separability_analysis"))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--pooling", type=str, default="last", choices=["last", "mean"])
    parser.add_argument("--precision", type=str, default="bf16-true")
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument(
        "--use_fsdp",
        action="store_true",
        help="Use FSDP for model sharding (required for large models that don't fit on single GPU)",
    )
    parser.add_argument(
        "--analysis_mode",
        type=str,
        default="single",
        choices=["single", "layer_probe"],
        help="single: last layer only; layer_probe: analyze all layers",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load model with multi-GPU Fabric
    fabric, model, tokenizer, config = load_model_with_fabric(
        args.checkpoint_dir,
        tokenizer_dir=args.tokenizer_dir,
        precision=args.precision,
        devices=args.devices,
        use_fsdp=args.use_fsdp,
    )

    results = []

    if args.analysis_mode == "single":
        # Original single-layer analysis
        if args.dataset1 and args.dataset1.exists():
            prompts, labels = load_dataset_label(args.dataset1, max_samples=args.max_samples)
            result = analyze_dataset_distributed(
                "Label-Based (0/1)",
                prompts,
                labels,
                fabric,
                model,
                tokenizer,
                args.output_dir,
                args.batch_size,
                args.pooling,
            )
            if result:
                results.append(result)

        if args.dataset2 and args.dataset2.exists():
            prompts, labels = load_dataset_paired(args.dataset2, max_samples=args.max_samples)
            result = analyze_dataset_distributed(
                "Correctness-Based (Correct/Incorrect)",
                prompts,
                labels,
                fabric,
                model,
                tokenizer,
                args.output_dir,
                args.batch_size,
                args.pooling,
            )
            if result:
                results.append(result)

        # Summary (rank 0 only)
        if fabric.global_rank == 0 and results:
            print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
            for r in results:
                print(f"\n{r['name']}:")
                print(f"  Cosine Similarity: {r['cosine_similarity']:.4f}", end="")
                print(" ⚠️ HIGH" if r["cosine_similarity"] > 0.98 else " ✓ OK")
                print(f"  Linear Probe AUC: {r['linear_probe']['auc']:.4f}", end="")
                print(" ⚠️ NEAR RANDOM" if r["linear_probe"]["auc"] < 0.55 else " ✓ OK")
                print(f"  MLP Probe AUC:    {r['mlp_probe']['auc']:.4f}", end="")
                print(" ⚠️ NEAR RANDOM" if r["mlp_probe"]["auc"] < 0.55 else " ✓ OK")

    elif args.analysis_mode == "layer_probe":
        # Multi-layer analysis
        if args.dataset1 and args.dataset1.exists():
            prompts, labels = load_dataset_label(args.dataset1, max_samples=args.max_samples)
            result = analyze_layers_distributed(
                "Label-Based (0/1)",
                prompts,
                labels,
                fabric,
                model,
                tokenizer,
                args.output_dir,
                args.batch_size,
                args.pooling,
            )
            if result:
                results.append(result)

        if args.dataset2 and args.dataset2.exists():
            prompts, labels = load_dataset_paired(args.dataset2, max_samples=args.max_samples)
            result = analyze_layers_distributed(
                "Correctness-Based (Correct/Incorrect)",
                prompts,
                labels,
                fabric,
                model,
                tokenizer,
                args.output_dir,
                args.batch_size,
                args.pooling,
            )
            if result:
                results.append(result)

        # Summary (rank 0 only)
        if fabric.global_rank == 0 and results:
            print(f"\n{'=' * 60}\nLAYER ANALYSIS SUMMARY\n{'=' * 60}")
            for r in results:
                print(f"\n{r['name']}:")
                print(
                    f"  Best Layer: {r['layer_wise_probe']['best_layer']} (AUC: {r['layer_wise_probe']['best_auc']:.4f})"
                )
                print(f"  Concat All Layers AUC: {r['gated_probe']['concat_all_layers_auc']:.4f}")
                print(f"  Mean All Layers AUC: {r['gated_probe']['mean_all_layers_auc']:.4f}")
                print(
                    f"  Min Pos/Neg Cosine: {r['layer_consistency']['min_pos_neg_cosine']:.4f} (layer {r['layer_consistency']['min_pos_neg_cosine_layer']})"
                )

    # Save results
    if fabric.global_rank == 0 and results:
        results_path = args.output_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
