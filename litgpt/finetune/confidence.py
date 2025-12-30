# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
"""Finetune confidence head on regression task with frozen backbone."""

import copy
import dataclasses
import os
import time
from pathlib import Path
from pprint import pprint
from typing import Dict, Optional, Union

import lightning as L
import numpy as np
import torch
from lightning.fabric.utilities import ThroughputMonitor
from lightning.pytorch.loggers import WandbLogger
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchmetrics import RunningMean

from litgpt.args import EvalArgs, LogArgs, TrainArgs
from litgpt.config import Config
from litgpt.data.confidence import (
    ConfidenceDataset,
    ListwiseConfidenceDataset,
    PairwiseParquetDataset,
    SameQuestionPairwiseDataset,
    get_confidence_collate_fn,
    get_listwise_collate_fn,
    get_pairwise_collate_fn,
)
from litgpt.model import GPT
from litgpt.tokenizer import Tokenizer
from litgpt.utils import (
    CycleIterator,
    auto_download_checkpoint,
    check_valid_checkpoint_dir,
    choose_logger,
    copy_config_files,
    get_default_supported_precision,
    init_out_dir,
    instantiate_torch_optimizer,
    load_checkpoint,
    num_parameters,
    parse_devices,
)

# Monkey patch for A800 GPU support
# A800 has identical FP performance to A100, so we map A800 to A100 at the source
try:
    import torch.cuda

    # Get the original get_device_name function
    _original_get_device_name = torch.cuda.get_device_name

    def patched_get_device_name(device=None):
        """Patched version that replaces A800 with A100."""
        original_name = _original_get_device_name(device)
        # Replace A800 with A100 for FLOPs compatibility
        return original_name.replace("A800", "A100")

    # Replace the function with our patched version
    torch.cuda.get_device_name = patched_get_device_name

except (ImportError, AttributeError):
    # If torch.cuda doesn't exist or doesn't have get_device_name, skip the patch
    pass


def setup(
    checkpoint_dir: Path,
    data_path: Path,
    val_data_path: Optional[Path] = None,
    tokenizer_dir: Optional[Path] = None,
    out_dir: Path = Path("out/finetune/confidence"),
    precision: Optional[str] = None,
    devices: Union[int, str] = 1,
    num_nodes: int = 1,
    train: TrainArgs = TrainArgs(
        save_interval=1000,
        log_interval=10,
        global_batch_size=8,
        micro_batch_size=2,
        lr_warmup_steps=None,
        lr_warmup_fraction=0.1,
        epochs=5,
        max_seq_length=2048,
    ),
    log: LogArgs = LogArgs(),
    eval: EvalArgs = EvalArgs(interval=500, max_iters=100),
    optimizer: Union[str, Dict] = "AdamW",
    logger_name: str = "csv",
    seed: int = 0,
    loss_type: str = "mse",  # Options: "mse", "bce", "bce_ranking"
    ranking_lambda: float = 0.1,  # Weight for ranking loss (only used when loss_type="bce_ranking")
    ranking_margin: float = 0.1,  # Margin for ranking loss
    resume: Union[bool, Path] = False,  # Resume from checkpoint (True=auto-detect latest, or provide path)
    validation_before_train: bool = False,
    max_list_size: int = 32,
    temperature: float = 1.0,
    pooling_mode: str = "last",  # Options: "last", "mean", "gated"
    # Pairwise training mode (OpenRLHF style)
    pairwise: bool = False,  # Enable pairwise BT loss training
    pairwise_prompt_key: str = "prompt",  # Column name for prompt in parquet
    pairwise_label_key: str = "reward_model",  # Column name for label dict
    pairwise_label_subkey: str = "ground_truth",  # Sub-key within label dict
    pairwise_reverse_label: bool = False,  # Swap chosen/rejected labels
    use_raw_scores: bool = True,  # Use raw scores for BT loss (recommended for pairwise)
    same_question_pairs: bool = False,  # Use pre-paired same-question data (requires paired parquet)
) -> None:
    """Finetune confidence head with frozen backbone.

    Arguments:
        checkpoint_dir: Path to base model checkpoint
        data_path: Path to confidence training data (preprocessed format)
        val_data_path: Optional path to separate validation data. If None, uses 10% split from data_path
        tokenizer_dir: Optional path to tokenizer directory. If None, uses checkpoint_dir
        out_dir: Directory to save checkpoints and logs
        precision: Training precision
        devices: Number of GPUs
        num_nodes: Number of nodes
        train: Training arguments
        log: Logging arguments
        eval: Evaluation arguments
        optimizer: Optimizer name or config
        logger_name: Logger type
        seed: Random seed
        loss_type: Loss function type - "mse", "bce", or "bce_ranking"
        ranking_lambda: Weight for ranking loss component (only for bce_ranking)
        ranking_margin: Margin for pairwise ranking loss
        resume: Resume training from checkpoint (True=auto-detect latest, or provide specific path)
        validation_before_train: If True, run a validation epoch before starting updates
    """
    checkpoint_dir = auto_download_checkpoint(
        model_name=checkpoint_dir, ignore_tokenizer_files=(tokenizer_dir is not None)
    )
    pprint(locals())
    devices = parse_devices(devices)
    out_dir = init_out_dir(out_dir)

    # Skip tokenizer validation if using separate tokenizer_dir
    check_valid_checkpoint_dir(checkpoint_dir, ignore_tokenizer_files=(tokenizer_dir is not None))

    # Load config and enable confidence head
    config = Config.from_file(checkpoint_dir / "model_config.yaml", use_confidence_head=True)

    precision = precision or get_default_supported_precision(training=True)

    # Multi-GPU/Multi-node strategy with aggressive memory optimization
    if devices * num_nodes > 1:
        from lightning.fabric.strategies import FSDPStrategy

        from litgpt.model import Block

        strategy = FSDPStrategy(
            auto_wrap_policy={Block},  # Wrap at Block level for finer-grained sharding
            activation_checkpointing_policy={Block},  # Trade compute for memory
            state_dict_type="full",
            limit_all_gathers=True,  # Reduce memory spikes during all-gather
            cpu_offload=True,  # Offload parameters to CPU when not in use
        )
    else:
        strategy = "auto"

    # Set up loggers using choose_logger
    logger = choose_logger(
        logger_name,
        out_dir,
        name="litgpt-confidence-head",
        log_interval=train.log_interval,
        log_args=dataclasses.asdict(log),
        resume=resume is True or resume,
    )

    # Create Fabric with logger
    fabric = L.Fabric(
        devices=devices,
        num_nodes=num_nodes,
        strategy=strategy,
        precision=precision,
        loggers=logger,
    )

    # Check NVLink for multi-GPU
    if torch.cuda.is_available() and devices > 1:
        from litgpt.utils import check_nvlink_connectivity

        check_nvlink_connectivity(fabric)

    # Handle resume logic
    resume_checkpoint_path = None
    if resume is True:
        # Auto-detect latest checkpoint
        checkpoints = sorted(out_dir.glob("step-*/lit_model.pth"))
        if checkpoints:
            resume_checkpoint_path = checkpoints[-1]
            fabric.print(f"Auto-detected checkpoint to resume: {resume_checkpoint_path}")
        else:
            fabric.print("Warning: resume=True but no checkpoints found in out_dir")
    elif resume:
        # Use provided path
        resume_checkpoint_path = Path(resume)
        if not resume_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint_path}")

    fabric.launch(
        main,
        data_path,
        val_data_path,
        tokenizer_dir,
        devices,
        seed,
        config,
        checkpoint_dir,
        out_dir,
        train,
        eval,
        optimizer,
        num_nodes,
        loss_type,
        ranking_lambda,
        ranking_margin,
        resume_checkpoint_path,
        validation_before_train,
        max_list_size,
        temperature,
        pooling_mode,
        pairwise,
        pairwise_prompt_key,
        pairwise_label_key,
        pairwise_label_subkey,
        pairwise_reverse_label,
        use_raw_scores,
        same_question_pairs,
    )


def main(
    fabric: L.Fabric,
    data_path: Path,
    val_data_path: Optional[Path],
    tokenizer_dir: Optional[Path],
    devices: int,
    seed: int,
    config: Config,
    checkpoint_dir: Path,
    out_dir: Path,
    train: TrainArgs,
    eval: EvalArgs,
    optimizer: Union[str, Dict],
    num_nodes: int,
    loss_type: str,
    ranking_lambda: float,
    ranking_margin: float,
    resume_checkpoint_path: Optional[Path] = None,
    validation_before_train: bool = False,
    max_list_size: int = 32,
    temperature: float = 1.0,
    pooling_mode: str = "last",
    # Pairwise mode parameters
    pairwise: bool = False,
    pairwise_prompt_key: str = "prompt",
    pairwise_label_key: str = "reward_model",
    pairwise_label_subkey: str = "ground_truth",
    pairwise_reverse_label: bool = False,
    use_raw_scores: bool = True,
    same_question_pairs: bool = False,
) -> None:
    """Main training loop."""

    # Use tokenizer_dir if provided, otherwise use checkpoint_dir
    tokenizer_path = tokenizer_dir if tokenizer_dir is not None else checkpoint_dir
    tokenizer = Tokenizer(tokenizer_path)
    train_dataloader, val_dataloader = get_dataloaders(
        fabric,
        data_path,
        val_data_path,
        train,
        tokenizer,
        loss_type,
        max_list_size=max_list_size,
        pairwise=pairwise,
        pairwise_prompt_key=pairwise_prompt_key,
        pairwise_label_key=pairwise_label_key,
        pairwise_label_subkey=pairwise_label_subkey,
        pairwise_reverse_label=pairwise_reverse_label,
        same_question_pairs=same_question_pairs,
        seed=seed,
    )
    steps_per_epoch = len(train_dataloader) // train.gradient_accumulation_iters(devices, num_nodes)
    lr_max_steps = min(train.epochs * steps_per_epoch, (train.max_steps or float("inf")))

    # Calculate total iterations and steps for progress tracking
    total_steps = int(min(train.epochs * steps_per_epoch, train.max_steps or float("inf")))
    total_iters = total_steps * train.gradient_accumulation_iters(devices, num_nodes)
    fabric.print(f"Training plan: {total_iters} iterations = {total_steps} steps over {train.epochs} epochs")
    fabric.print(
        f"  (steps_per_epoch={steps_per_epoch}, gradient_accumulation={train.gradient_accumulation_iters(devices, num_nodes)})"
    )

    fabric.seed_everything(seed)

    if fabric.global_rank == 0:
        os.makedirs(out_dir, exist_ok=True)

    # Load model with confidence head
    checkpoint_path = checkpoint_dir / "lit_model.pth"
    # Set pooling mode on config for model to read
    config.confidence_pooling_mode = pooling_mode
    # Set raw scores mode for pairwise BT loss training
    config.use_raw_scores = use_raw_scores
    with fabric.init_module(empty_init=(fabric.world_size > 1)):
        model = GPT(config)

    # Freeze all parameters except confidence head and gated pooling
    for name, param in model.named_parameters():
        if "confidence_head" in name or "gated_pooling" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    fabric.print(f"Number of trainable parameters: {num_parameters(model, requires_grad=True):,}")
    fabric.print(f"Number of frozen parameters: {num_parameters(model, requires_grad=False):,}")

    model = fabric.setup_module(model)

    # IMPORTANT: Only pass trainable parameters to optimizer to save memory
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    # Initialize optimizer with trainable parameters only
    # Save original optimizer config before conversion for hyperparameter logging
    # IMPORTANT: Use deepcopy because instantiate_torch_optimizer modifies nested dicts (init_args)
    optimizer_config = copy.deepcopy(optimizer)
    optimizer = instantiate_torch_optimizer(optimizer, trainable_params)
    optimizer = fabric.setup_optimizers(optimizer)

    # Calculate warmup iterations
    # Note: train.warmup_iters() with lr_warmup_fraction uses len(train_dataloader) (one epoch),
    # which is often too short. For confidence training, we want fraction of TOTAL training.
    if train.lr_warmup_fraction:
        # Calculate warmup as fraction of total iterations
        warmup_iters = int(train.lr_warmup_fraction * total_iters)
        fabric.print(f"  (Using lr_warmup_fraction={train.lr_warmup_fraction} of total_iters={total_iters})")
    elif train.lr_warmup_steps:
        warmup_iters = train.lr_warmup_steps * train.gradient_accumulation_iters(devices, num_nodes)
    else:
        warmup_iters = 0
    # Convert iterations to optimizer steps for the scheduler
    warmup_steps = warmup_iters // train.gradient_accumulation_iters(devices, num_nodes)
    fabric.print(f"  Learning rate warmup: {warmup_iters} iterations = {warmup_steps} steps")
    scheduler = get_lr_scheduler(optimizer, warmup_steps=warmup_steps, max_steps=lr_max_steps)

    # Load pretrained weights (strict=False to allow missing confidence_head)
    load_checkpoint(fabric, model, checkpoint_path, strict=False)

    # Log hyperparameters to WandB/logger
    if fabric.loggers:
        # Collect all hyperparameters
        hparams = {
            # Training configuration
            "train/global_batch_size": train.global_batch_size,
            "train/micro_batch_size": train.micro_batch_size,
            "train/gradient_accumulation": train.gradient_accumulation_iters(devices, num_nodes),
            "train/epochs": train.epochs,
            "train/max_steps": train.max_steps,
            "train/max_seq_length": train.max_seq_length,
            "train/lr_warmup_steps": train.lr_warmup_steps,
            "train/lr_warmup_fraction": train.lr_warmup_fraction,
            "train/log_interval": train.log_interval,
            "train/save_interval": train.save_interval,
            "train/max_norm": train.max_norm,
            "train/min_lr": train.min_lr,
            # Evaluation configuration
            "eval/interval": eval.interval,
            "eval/max_iters": eval.max_iters,
            "eval/initial_validation": eval.initial_validation,
            "eval/final_validation": eval.final_validation,
            # Model configuration
            "model/name": config.name,
            "model/checkpoint_dir": str(checkpoint_dir),
            "model/trainable_params": num_parameters(model, requires_grad=True),
            "model/frozen_params": num_parameters(model, requires_grad=False),
            "model/block_size": config.block_size,
            "model/n_layer": config.n_layer,
            "model/n_head": config.n_head,
            "model/n_embd": config.n_embd,
            "model/confidence_head_type": config.confidence_head_type,
            # Custom confidence training parameters
            "loss_type": loss_type,
            "ranking_lambda": ranking_lambda,
            "ranking_margin": ranking_margin,
            "temperature": temperature,
            "max_list_size": max_list_size,
            "pooling_mode": pooling_mode,
            # System configuration
            "system/devices": devices,
            "system/num_nodes": num_nodes,
            "system/world_size": fabric.world_size,
            "system/seed": seed,
            # Data configuration
            "data/data_path": str(data_path),
            "data/val_data_path": str(val_data_path) if val_data_path else "split_from_train",
            "data/tokenizer_dir": str(tokenizer_dir) if tokenizer_dir else str(checkpoint_dir),
            # Output configuration
            "output/out_dir": str(out_dir),
        }

        # Enhanced optimizer logging - extract key parameters for better visibility
        if isinstance(optimizer_config, dict):
            # Dictionary format (e.g., from jsonargparse)
            hparams["optimizer/type"] = optimizer_config.get("class_path", "unknown")
            if "init_args" in optimizer_config:
                init_args = optimizer_config["init_args"]
                hparams["optimizer/lr"] = float(init_args.get("lr", 0.001))
                hparams["optimizer/weight_decay"] = float(init_args.get("weight_decay", 0.01))
                if "betas" in init_args:
                    hparams["optimizer/beta1"] = float(init_args["betas"][0])
                    hparams["optimizer/beta2"] = float(init_args["betas"][1])
        elif isinstance(optimizer_config, str):
            # String format (e.g., "AdamW") - use PyTorch AdamW defaults
            hparams["optimizer/type"] = optimizer_config
            hparams["optimizer/lr"] = 0.001  # PyTorch AdamW default
            hparams["optimizer/weight_decay"] = 0.01  # PyTorch AdamW default
            hparams["optimizer/beta1"] = 0.9  # PyTorch AdamW default
            hparams["optimizer/beta2"] = 0.999  # PyTorch AdamW default
        else:
            # Fallback for other formats
            hparams["optimizer/type"] = str(type(optimizer_config).__name__)

        # Log to all loggers
        for logger in fabric.loggers:
            if isinstance(logger, WandbLogger):
                logger.log_hyperparams(hparams)
                fabric.print(f"Logged {len(hparams)} hyperparameters to wandb logger")

    fabric.print(f"Loss type: {loss_type}")
    if loss_type == "bce_ranking":
        fabric.print(f"  Ranking lambda: {ranking_lambda}, margin: {ranking_margin}")

    # Create state dictionary for checkpoint saving
    state = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "iter_num": 0, "step_count": 0}

    # Load checkpoint if resuming
    if resume_checkpoint_path:
        fabric.print(f"Resuming training from {resume_checkpoint_path}")
        fabric.load(resume_checkpoint_path, state)
        fabric.print(f"Resumed at iteration {state['iter_num']}, step {state['step_count']}")

    train_time = time.perf_counter()
    fit(
        fabric=fabric,
        state=state,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        devices=devices,
        checkpoint_dir=checkpoint_dir,
        out_dir=out_dir,
        train=train,
        eval=eval,
        num_nodes=num_nodes,
        total_iters=total_iters,
        total_steps=total_steps,
        loss_type=loss_type,
        ranking_lambda=ranking_lambda,
        ranking_margin=ranking_margin,
        validation_before_train=validation_before_train,
        temperature=temperature,
    )

    training_time = time.perf_counter() - train_time
    fabric.print(f"Training time: {training_time:.2f}s")

    # Save final checkpoint
    save_path = out_dir / "final" / "lit_model.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fabric.save(save_path, {"model": state["model"]})

    # Save hyperparameters
    if fabric.global_rank == 0:
        from litgpt.utils import save_hyperparameters

        copy_config_files(checkpoint_dir, save_path.parent)
        save_hyperparameters(setup, save_path.parent)


class CalibrationLoss(torch.nn.Module):
    """Flexible loss for confidence calibration.

    Supports three modes:
    1. "mse": Mean Squared Error (Brier Score)
    2. "bce": Binary Cross Entropy with soft labels
    3. "bce_ranking": BCE + Pairwise Ranking Loss for better AUC
    """

    def __init__(self, loss_type="mse", lambda_rank=0.1, margin=0.1, use_logits=False, temperature=1.0):
        super().__init__()
        self.loss_type = loss_type
        self.lambda_rank = lambda_rank
        self.margin = margin
        self.use_logits = use_logits
        self.temperature = temperature

        if loss_type == "bce":
            if use_logits:
                self.bce_loss = torch.nn.BCEWithLogitsLoss()
            else:
                self.bce_loss = torch.nn.BCELoss()
        elif loss_type == "bce_ranking":
            if use_logits:
                self.bce_loss = torch.nn.BCEWithLogitsLoss()
            else:
                self.bce_loss = torch.nn.BCELoss()
            self.rank_loss = torch.nn.MarginRankingLoss(margin=margin)
        elif loss_type in ["info_nce", "listnet"]:
            # InfoNCE / ListNet Loss
            # We will use CrossEntropyLoss which combines LogSoftmax + NLLLoss
            # We assume targets are probability distributions (or one-hot)
            self.ce_loss = torch.nn.CrossEntropyLoss()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: Model outputs, shape [B] or [B, 1]
                        If use_logits=True, should be raw logits
                        If use_logits=False, should be probabilities [0, 1]
            targets: Ground truth confidence scores, shape [B] or [B, 1], range [0, 1]
                    For BT loss, targets can be None (pairwise mode) or (B, K) for listwise
        """
        # BT loss handles targets=None specially for pairwise mode
        if self.loss_type == "bt":
            return self._compute_bt_loss(predictions, targets)

        # Ensure shapes match for other loss types
        if predictions.dim() > 1:
            predictions = predictions.squeeze(-1)
        if targets is not None and targets.dim() > 1:
            targets = targets.squeeze(-1)

        if self.loss_type == "mse":
            # Standard MSE loss (Brier Score)
            return torch.nn.functional.mse_loss(predictions, targets)

        elif self.loss_type == "bce":
            # BCE with soft labels
            return self.bce_loss(predictions, targets)

        elif self.loss_type == "bce_ranking":
            # BCE + Pairwise Ranking Loss
            loss_cal = self.bce_loss(predictions, targets)

            # Ranking Loss: construct pairs
            B = predictions.size(0)
            if B < 2:
                return loss_cal  # Need at least 2 samples for pairwise loss

            # Convert to probabilities if using logits
            if self.use_logits:
                probs = torch.sigmoid(predictions)
            else:
                probs = predictions

            # Create random pairs by shuffling
            indices = torch.randperm(B, device=predictions.device)
            probs_shuffled = probs[indices]
            targets_shuffled = targets[indices]

            # Target: 1 if first > second, -1 if first < second
            target_rank = torch.sign(targets - targets_shuffled)

            # Only consider pairs with different targets
            mask = target_rank != 0
            if mask.sum() > 0:
                loss_rank = self.rank_loss(probs[mask], probs_shuffled[mask], target_rank[mask])
            else:
                loss_rank = torch.tensor(0.0, device=predictions.device)

            return loss_cal + self.lambda_rank * loss_rank

        elif self.loss_type in ["info_nce", "listnet"]:
            # InfoNCE (Listwise Ranking)
            # predictions: (B, K) - Logits
            # targets: (B, K) - Labels (0 or 1, or soft)

            # 1. Apply Softmax to predictions to get probabilities over the list
            # But CrossEntropyLoss takes logits, so we keep predictions as logits

            # 2. Normalize targets to be a valid probability distribution
            # If multiple correct answers, we distribute probability mass equally
            # If all are 0, this sample is invalid (should be filtered), but if present we mask it?
            # Creating a target distribution:

            if self.use_logits:
                # Predictions are already logits suitable for CrossEntropy
                logits = predictions / self.temperature
            else:
                # Need to convert back to logits? Or implementing manual Softmax Cross Entropy
                # Usually we just assume predictions are raw scores here for InfoNCE
                logits = predictions / self.temperature

            # Normalize targets
            target_sums = targets.sum(dim=1, keepdim=True)
            # Avoid division by zero
            target_probs = targets / (target_sums + 1e-8)

            # Check for non-varying targets (All 0 or All 1).
            # If targets have no variance, InfoNCE is undefined or degenerate (collapses to uniform).
            # We skip these "All Correct" or "All Wrong" samples to prevent feature collapse.
            is_varying = targets.amax(dim=1) > targets.amin(dim=1)
            # Original check was just target_sums > 0, now we require variance.
            valid_mask = is_varying

            if valid_mask.sum() == 0:
                # IMPORTANT: Must return a tensor connected to the graph to ensure FSDP hooks fire!
                # Otherwise, this rank skips backward synchronization, leading to NCCL timeout/deadlock.
                # Multiply by 0.0 * logits.sum() to attach to graph while keeping value 0.0
                return 0.0 * logits.sum()

            # Compute Cross Entropy: -Sum(p_target * log(p_model))
            # F.cross_entropy expects class indices for hard labels, but accept probs if supported?
            # PyTorch CrossEntropyLoss supports soft targets (probs) since 1.10

            # Just use valid samples
            logits_valid = logits[valid_mask]
            target_probs_valid = target_probs[valid_mask]

            return torch.nn.functional.cross_entropy(logits_valid, target_probs_valid)

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def _compute_bt_loss(self, predictions, targets):
        """Bradley-Terry Pairwise Loss (OpenRLHF style).

        For pairwise mode:
            predictions shape: (2B,) where first B are chosen, last B are rejected
            targets is None or unused

        For sampling from listwise:
            predictions shape: (B, K) - we sample pairs online
            targets shape: (B, K) - labels
        """
        if predictions.dim() == 1:
            # Pairwise mode: (2B,) input, first half chosen, second half rejected
            total = predictions.size(0)
            B = total // 2
            chosen_reward = predictions[:B]
            reject_reward = predictions[B:]
        else:
            # Listwise mode: (B, K) - sample pairs from each question
            B, K = predictions.shape
            # For each question, sample one positive and one negative
            chosen_rewards = []
            reject_rewards = []

            for i in range(B):
                preds_i = predictions[i]  # (K,)
                labels_i = targets[i]  # (K,)

                pos_mask = labels_i > 0.5
                neg_mask = labels_i <= 0.5

                if pos_mask.sum() > 0 and neg_mask.sum() > 0:
                    # Random sample one positive and one negative
                    pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                    neg_indices = neg_mask.nonzero(as_tuple=True)[0]

                    pos_idx = pos_indices[torch.randint(len(pos_indices), (1,))]
                    neg_idx = neg_indices[torch.randint(len(neg_indices), (1,))]

                    chosen_rewards.append(preds_i[pos_idx])
                    reject_rewards.append(preds_i[neg_idx])

            if len(chosen_rewards) == 0:
                # No valid pairs, return zero loss
                return 0.0 * predictions.sum()

            chosen_reward = torch.cat(chosen_rewards).squeeze()
            reject_reward = torch.cat(reject_rewards).squeeze()

        # BT Loss: -log(sigmoid(chosen - reject - margin))
        loss = -torch.nn.functional.logsigmoid(chosen_reward - reject_reward - self.margin).mean()
        return loss


def fit(
    fabric: L.Fabric,
    state: Dict,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    devices: int,
    checkpoint_dir: Path,
    out_dir: Path,
    train: TrainArgs,
    eval: EvalArgs,
    num_nodes: int,
    total_iters: int,
    total_steps: int,
    loss_type: str = "mse",
    ranking_lambda: float = 0.1,
    ranking_margin: float = 0.1,
    validation_before_train: bool = False,
    temperature: float = 1.0,
) -> None:
    """Training loop for confidence head."""
    model = state["model"]
    optimizer = state["optimizer"]
    scheduler = state["scheduler"]

    # Initialize loss function
    # Note: Model outputs probabilities (with sigmoid), so use_logits=False
    criterion = CalibrationLoss(
        loss_type=loss_type,
        lambda_rank=ranking_lambda,
        margin=ranking_margin,
        use_logits=False,  # Model already applies sigmoid
        temperature=temperature,
    )

    if validation_before_train:
        init_metrics = validate(fabric, model, val_dataloader, criterion, eval)
        init_bin_stats = init_metrics.pop("bin_stats", [])
        # Log pairwise metrics if available, otherwise standard ECE/AUC
        if "pairwise_acc" in init_metrics:
            fabric.print(
                f"Initial validation: val_loss {init_metrics['val_loss']:.4f} | "
                f"pairwise_acc {init_metrics['pairwise_acc']:.4f} | AUC {init_metrics['auc']:.4f} | KS {init_metrics.get('ks', 0.0):.4f} | "
                f"chosen {init_metrics['chosen_mean']:.4f} | reject {init_metrics['reject_mean']:.4f}"
            )
        else:
            fabric.print(
                f"Initial validation: val_loss {init_metrics['val_loss']:.4f} | "
                f"ECE {init_metrics['ece']:.4f} | AUC {init_metrics['auc']:.4f}"
            )
        if init_bin_stats:
            fabric.print(f"  (Computed {len(init_bin_stats)} calibration bins before training)")
        fabric.log_dict({f"val/{name}": value for name, value in init_metrics.items()}, step=state["iter_num"])

    train_iterator = CycleIterator(train_dataloader)
    throughput = ThroughputMonitor(fabric, window_size=50)
    running_loss = RunningMean(window=train.gradient_accumulation_iters(devices, num_nodes), sync_on_compute=False).to(
        fabric.device
    )

    max_steps = train.max_steps or float("inf")
    total_lengths = 0
    total_t0 = time.perf_counter()

    while state["step_count"] < max_steps:
        # Check epoch limit BEFORE fetching the next batch
        # CycleIterator.epoch increments when the iterator restarts (after exhausting all data)
        # So we must check before next() to avoid processing an extra epoch
        if train_iterator.epoch >= train.epochs:
            fabric.print(f"Number of epochs {train.epochs} reached, stopping...")
            break

        state["iter_num"] += 1
        iter_t0 = time.perf_counter()
        batch = next(train_iterator)

        input_ids = batch["input_ids"]
        labels = batch.get("labels")  # confidence scores (B,) or (B, K), None for pairwise
        lengths = batch["lengths"]

        # Determine data mode
        # Pairwise: batch has "batch_size" key (original B, not 2B)
        # Listwise: input_ids.dim() == 3 (B, K, L)
        # Pointwise: input_ids.dim() == 2 (B, L)
        is_pairwise = "batch_size" in batch
        is_listwise = not is_pairwise and input_ids.dim() == 3

        if is_pairwise:
            # Pairwise mode: input_ids shape (2B, L), first B chosen, last B rejected
            original_batch_size = batch["batch_size"]

            is_accumulating = state["iter_num"] % train.gradient_accumulation_iters(devices, num_nodes) != 0
            with fabric.no_backward_sync(model, enabled=is_accumulating):
                # Forward pass for all (chosen + rejected)
                outputs = model(input_ids, sequence_lengths=lengths)  # (2B,)

                # BT loss handles the split internally
                loss = criterion(outputs, None)
                fabric.backward(loss / train.gradient_accumulation_iters(devices, num_nodes))

            # Calculate accuracy: chosen > rejected
            B = original_batch_size
            chosen_reward = outputs[:B].detach()
            reject_reward = outputs[B:].detach()
            acc = (chosen_reward > reject_reward).float().mean()

            avg_batch_length = lengths.float().mean().item()
            total_lengths += input_ids.numel()

            # Log pairwise-specific metrics
            if state["iter_num"] % train.log_interval == 0:
                fabric.log_dict(
                    {
                        "train/pairwise_acc": acc.item(),
                        "train/chosen_mean": chosen_reward.mean().item(),
                        "train/reject_mean": reject_reward.mean().item(),
                    },
                    step=state["iter_num"],
                )

        elif is_listwise:
            # Flatten for model forward pass: (B, K, L) -> (B*K, L)
            B, K, L = input_ids.shape
            input_ids_flat = input_ids.view(B * K, L)
            lengths_flat = lengths.view(B * K)

            # Effective batch size is B*K for the model

            is_accumulating = state["iter_num"] % train.gradient_accumulation_iters(devices, num_nodes) != 0
            with fabric.no_backward_sync(model, enabled=is_accumulating):
                outputs_flat = model(input_ids_flat, sequence_lengths=lengths_flat)  # (B*K,)

                # Reshape back to (B, K) for loss
                outputs = outputs_flat.view(B, K)

                # Calculate loss
                # Note: labels are (B, K)
                loss = criterion(outputs, labels)
                fabric.backward(loss / train.gradient_accumulation_iters(devices, num_nodes))

            avg_batch_length = lengths_flat.float().mean().item()
            total_lengths += input_ids_flat.numel()

        else:
            # Standard Pointwise
            avg_batch_length = lengths.float().mean().item()

            is_accumulating = state["iter_num"] % train.gradient_accumulation_iters(devices, num_nodes) != 0
            with fabric.no_backward_sync(model, enabled=is_accumulating):
                outputs = model(input_ids, sequence_lengths=lengths)  # (B,) confidence scores
                loss = criterion(outputs, labels)
                fabric.backward(loss / train.gradient_accumulation_iters(devices, num_nodes))

            total_lengths += input_ids.numel()

        running_loss.update(loss.detach())

        total_norm = None
        if not is_accumulating:
            if train.max_norm is not None:
                total_norm = fabric.clip_gradients(model, optimizer, max_norm=train.max_norm)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            state["step_count"] += 1

        total_lengths += input_ids.numel()

        if state["iter_num"] % train.log_interval == 0:
            loss_val = running_loss.compute().item()
            t1 = time.perf_counter()
            throughput.update(
                time=t1 - total_t0,
                batches=state["iter_num"],
                samples=state["iter_num"] * train.micro_batch_size,
                lengths=total_lengths,
            )
            throughput.compute_and_log(step=state["iter_num"])

            # Calculate ETA (time remaining)
            elapsed_time = t1 - total_t0
            if state["iter_num"] > 0:
                iters_remaining = total_iters - state["iter_num"]
                eta_seconds = (elapsed_time / state["iter_num"]) * iters_remaining
                eta_hours = eta_seconds / 3600
                eta_days = eta_hours / 24
                eta_str = f" | ETA: {eta_hours:.2f}h ({eta_days:.2f}d)"
            else:
                eta_str = ""

            metrics = {
                "loss": loss_val,
                "iter": state["iter_num"],
                "step": state["step_count"],
                "epoch": train_iterator.epoch,
                "iter_time": t1 - iter_t0,
                "learning_rate": scheduler.get_last_lr()[0],
                "avg_length": avg_batch_length,
                "grad_norm": total_norm.item() if total_norm is not None else None,
            }
            fabric.print(
                f"Epoch {metrics['epoch'] + 1} |"
                f" iter {metrics['iter']}/{total_iters} step {metrics['step']}/{total_steps} |"
                f" loss: {metrics['loss']:.4f} |"
                f" lr: {metrics['learning_rate']:.2e} |"
                f" avg len: {metrics['avg_length']:.1f} |"
                f" iter time: {metrics['iter_time'] * 1000:.2f} ms"
                f"{eta_str}"
            )

            # Log metrics
            log_metrics = {f"train/{name}": value for name, value in metrics.items()}

            # Log positive ratio if in listwise mode
            if is_listwise and "labels" in locals():
                # labels is (B, K), containing 0s and 1s (and -1 for pad if applicable, but usually masked)
                # Assuming binary labels 0/1. If padding is present, we should probably mask it?
                # But in listwise collate, labels are -1.0 for padding.
                # Let's check for -1.
                valid_labels = labels[labels != -1.0]
                if valid_labels.numel() > 0:
                    pos_ratio = valid_labels.float().mean().item()
                    log_metrics["train/pos_ratio"] = pos_ratio

            fabric.log_dict(log_metrics, step=state["iter_num"])

        if not is_accumulating and state["step_count"] % eval.interval == 0:
            val_metrics = validate(fabric, model, val_dataloader, criterion, eval)

            # Extract bin stats for detailed logging
            bin_stats = val_metrics.pop("bin_stats", [])

            # Log pairwise metrics if available, otherwise standard ECE/AUC
            if "pairwise_acc" in val_metrics:
                fabric.print(
                    f"iter {state['iter_num']}: val_loss {val_metrics['val_loss']:.4f} | "
                    f"pairwise_acc {val_metrics['pairwise_acc']:.4f} | AUC {val_metrics['auc']:.4f} | KS {val_metrics.get('ks', 0.0):.4f} | "
                    f"chosen {val_metrics['chosen_mean']:.4f} | reject {val_metrics['reject_mean']:.4f}"
                )
            else:
                fabric.print(
                    f"iter {state['iter_num']}: val_loss {val_metrics['val_loss']:.4f} | "
                    f"ECE {val_metrics['ece']:.4f} | AUC {val_metrics['auc']:.4f}"
                )

            # Print detailed bin statistics
            # if bin_stats and fabric.global_rank == 0:
            #     fabric.print("\nCalibration Bin Analysis:")
            #     fabric.print(f"{'Bin':>4} {'Range':>15} {'Count':>7} {'Avg Conf':>10} {'Avg Target':>11} {'Gap':>8}")
            #     fabric.print("-" * 70)
            #     for stat in bin_stats:
            #         fabric.print(
            #             f"{stat['bin']:>4} {stat['range']:>15} {stat['count']:>7} "
            #             f"{stat['avg_conf']:>10.4f} {stat['avg_target']:>11.4f} {stat['gap']:>8.4f}"
            #         )
            #     fabric.print()

            fabric.log_dict({f"val/{name}": value for name, value in val_metrics.items()}, step=state["iter_num"])

        if train.save_interval is not None and not is_accumulating and state["step_count"] % train.save_interval == 0:
            checkpoint_file = out_dir / f"step-{state['step_count']:06d}" / "lit_model.pth"
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            fabric.print(f"Saving checkpoint to {str(checkpoint_file.parent)!r}")
            fabric.save(checkpoint_file, state)
            if fabric.global_rank == 0:
                copy_config_files(checkpoint_dir, checkpoint_file.parent)


@torch.no_grad()
def validate(
    fabric: L.Fabric,
    model: GPT,
    val_dataloader: DataLoader,
    criterion: torch.nn.Module,
    eval: EvalArgs,
) -> Dict[str, float]:
    """Validation loop with calibration metrics."""
    fabric.print("Validating...")
    model.eval()
    losses = []
    all_predictions = []
    all_targets = []
    total_lengths = 0
    total_count = 0

    # Pairwise-specific metrics
    pairwise_accuracies = []
    pairwise_chosen_rewards = []
    pairwise_reject_rewards = []
    is_pairwise_mode = False

    for k, batch in enumerate(val_dataloader):
        if k >= eval.max_iters:
            break
        input_ids = batch["input_ids"]
        labels = batch.get("labels")  # None for pairwise mode
        lengths = batch["lengths"]

        # Check data mode
        is_pairwise = "batch_size" in batch
        is_listwise = not is_pairwise and input_ids.dim() == 3

        if is_pairwise:
            is_pairwise_mode = True
            # Pairwise mode: compute chosen > rejected accuracy
            original_batch_size = batch["batch_size"]

            outputs = model(input_ids, sequence_lengths=lengths)  # (2B,)
            loss = criterion(outputs, None)
            losses.append(loss)

            # Compute pairwise accuracy
            B = original_batch_size
            chosen_reward = outputs[:B]
            reject_reward = outputs[B:]
            acc = (chosen_reward > reject_reward).float().mean()

            # Store pairwise metrics
            pairwise_accuracies.append(acc.item())
            pairwise_chosen_rewards.extend(chosen_reward.detach().cpu().tolist())
            pairwise_reject_rewards.extend(reject_reward.detach().cpu().tolist())

            total_lengths += lengths.sum().item()
            total_count += lengths.numel()

        elif is_listwise:
            B, K, L = input_ids.shape
            input_ids_flat = input_ids.view(B * K, L)
            lengths_flat = lengths.view(B * K)

            outputs_flat = model(input_ids_flat, sequence_lengths=lengths_flat)
            outputs = outputs_flat.view(B, K)

            loss = criterion(outputs, labels)
            losses.append(loss)

            # Collect predictions and targets for calibration metrics
            all_predictions.append(outputs.view(-1))
            all_targets.append(labels.view(-1))

            total_lengths += lengths.sum().item()
            total_count += lengths.numel()

        else:
            # Pointwise mode
            outputs = model(input_ids, sequence_lengths=lengths)

            loss = criterion(outputs, labels)
            losses.append(loss)

            # Collect predictions and targets for calibration metrics
            all_predictions.append(outputs.view(-1))
            all_targets.append(labels.view(-1))

            total_lengths += lengths.sum().item()
            total_count += lengths.numel()

    val_loss = torch.stack(losses).mean()

    # Compute metrics based on mode
    if is_pairwise_mode:
        # Pairwise-specific metrics
        avg_pairwise_acc = np.mean(pairwise_accuracies) if pairwise_accuracies else 0.0
        avg_chosen_reward = np.mean(pairwise_chosen_rewards) if pairwise_chosen_rewards else 0.0
        avg_reject_reward = np.mean(pairwise_reject_rewards) if pairwise_reject_rewards else 0.0

        # Compute AUC: treat chosen as positive class (label=1), rejected as negative (label=0)
        auc = 0.5
        ks = 0.0
        if len(pairwise_chosen_rewards) > 0 and len(pairwise_reject_rewards) > 0:
            try:
                all_rewards = pairwise_chosen_rewards + pairwise_reject_rewards
                all_labels = [1] * len(pairwise_chosen_rewards) + [0] * len(pairwise_reject_rewards)
                auc = roc_auc_score(all_labels, all_rewards)
                # KS statistic: measures max difference between CDFs of chosen and rejected
                ks_stat, _ = ks_2samp(pairwise_chosen_rewards, pairwise_reject_rewards)
                ks = ks_stat
            except Exception:
                auc = 0.5
                ks = 0.0

        calibration_metrics = {
            "ece": 0.0,  # Not applicable for pairwise
            "pairwise_acc": avg_pairwise_acc,
            "chosen_mean": avg_chosen_reward,
            "reject_mean": avg_reject_reward,
            "auc": auc,
            "ks": ks,
        }
    elif len(all_predictions) > 0:
        # Listwise/Pointwise calibration metrics
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        calibration_metrics = compute_calibration_metrics(predictions, targets)
    else:
        calibration_metrics = {"ece": 0.0, "mae": 0.0, "pearson": 0.0, "spearman": 0.0}

    model.train()

    avg_length = (total_lengths / total_count) if total_count > 0 else 0.0

    return {"val_loss": val_loss.item(), "avg_length": avg_length, **calibration_metrics}


def compute_calibration_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute calibration metrics: AUC and ECE.

    Args:
        predictions: Model confidence predictions [N]
        targets: Ground truth confidence scores [N]

    Returns:
        Dictionary with calibration metrics
    """

    predictions = predictions.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()

    # Debug: print ranges
    # print(
    #     f"\n[DEBUG] Predictions - min: {predictions.min():.4f}, max: {predictions.max():.4f}, mean: {predictions.mean():.4f}"
    # )
    # print(f"[DEBUG] Targets - min: {targets.min():.4f}, max: {targets.max():.4f}, mean: {targets.mean():.4f}")

    # AUC (treating as binary classification: convert continuous to binary)
    try:
        unique_targets = np.unique(targets)
        binary_targets = None

        # If the dataset already provides binary labels (e.g., 0/1), reuse them directly
        if unique_targets.size == 2 and np.all(np.isin(unique_targets, [0.0, 1.0])):
            binary_targets = targets.astype(int)
        elif unique_targets.size > 1:
            # General continuous case: split around the median
            threshold = np.median(targets)
            binary_targets = (targets > threshold).astype(int)

            # Median-based split can still degenerate (e.g., many repeated values)
            if len(np.unique(binary_targets)) < 2:
                alt_threshold = float(unique_targets.min() + unique_targets.max()) / 2.0
                binary_targets = (targets > alt_threshold).astype(int)

        if binary_targets is not None and len(np.unique(binary_targets)) > 1:
            auc = roc_auc_score(binary_targets, predictions)
        else:
            auc = 0.5  # Random performance when all same class
    except Exception:
        auc = 0.0

    # ECE with detailed bin analysis
    ece, bin_stats = compute_ece_with_details(predictions, targets, n_bins=10)

    return {
        "auc": auc,
        "ece": ece,
        "bin_stats": bin_stats,  # For detailed logging
    }


def compute_ece_with_details(predictions: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple:
    """Compute Expected Calibration Error (ECE) with detailed bin statistics.

    Args:
        predictions: Model confidence predictions [N]
        targets: Ground truth confidence scores [N]
        n_bins: Number of bins for calibration

    Returns:
        Tuple of (ECE score, bin_stats dict)
    """

    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_stats = []

    for i, (bin_lower, bin_upper) in enumerate(zip(bin_lowers, bin_uppers)):
        # Find samples in this bin
        in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
        n_samples = in_bin.sum()
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0 and n_samples > 0:
            # Average confidence and target in this bin
            avg_confidence = predictions[in_bin].mean()
            avg_target = targets[in_bin].mean()
            gap = abs(avg_confidence - avg_target)

            # Weighted absolute difference
            ece += prop_in_bin * gap

            bin_stats.append(
                {
                    "bin": i,
                    "range": f"[{bin_lower:.2f}, {bin_upper:.2f})",
                    "count": int(n_samples),
                    "avg_conf": float(avg_confidence),
                    "avg_target": float(avg_target),
                    "gap": float(gap),
                }
            )

    return float(ece), bin_stats


def get_lr_scheduler(optimizer, warmup_steps: int, max_steps: int):
    """Linear warmup + cosine annealing scheduler."""

    def lr_lambda(step):
        if step < warmup_steps:
            # Linear warmup
            return step / warmup_steps if warmup_steps > 0 else 1.0
        else:
            # Cosine decay
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            return 0.5 * (1.0 + np.cos(np.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_dataloaders(
    fabric: L.Fabric,
    data_path: Path,
    val_data_path: Optional[Path],
    train: TrainArgs,
    tokenizer: Tokenizer,
    loss_type: str = "mse",
    max_list_size: int = 32,
    # Pairwise mode parameters
    pairwise: bool = False,
    pairwise_prompt_key: str = "prompt",
    pairwise_label_key: str = "reward_model",
    pairwise_label_subkey: str = "ground_truth",
    pairwise_reverse_label: bool = False,
    same_question_pairs: bool = False,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create train and val dataloaders."""

    # Determine dataset type
    is_pairwise = pairwise or loss_type == "bt"
    is_listwise = loss_type in ["info_nce", "listnet"]

    if same_question_pairs:
        # Same-question paired mode: load pre-paired parquet
        fabric.print("Using SameQuestionPairwiseDataset (pre-paired same-question data)")

        train_dataset = SameQuestionPairwiseDataset(
            parquet_path=data_path,
            tokenizer=tokenizer,
            max_seq_length=train.max_seq_length or -1,
            seed=seed,
        )

        if val_data_path is not None:
            val_dataset = SameQuestionPairwiseDataset(
                parquet_path=val_data_path,
                tokenizer=tokenizer,
                max_seq_length=train.max_seq_length or -1,
                seed=seed + 1,
            )
        else:
            val_size = max(1, len(train_dataset) // 10)
            train_size = len(train_dataset) - val_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
            )

        collate_fn = get_pairwise_collate_fn(
            max_seq_length=train.max_seq_length or -1,
        )

    elif is_pairwise:
        # OpenRLHF-style pairwise training: load directly from parquet
        fabric.print(f"Using PairwiseParquetDataset for loss_type={loss_type}")
        fabric.print(f"  prompt_key={pairwise_prompt_key}, label_key={pairwise_label_key}.{pairwise_label_subkey}")
        fabric.print(f"  reverse_label={pairwise_reverse_label}")

        train_dataset = PairwiseParquetDataset(
            parquet_path=data_path,
            tokenizer=tokenizer,
            max_seq_length=train.max_seq_length or -1,
            prompt_key=pairwise_prompt_key,
            label_key=pairwise_label_key,
            label_subkey=pairwise_label_subkey,
            reverse_label=pairwise_reverse_label,
            seed=seed,
        )

        if val_data_path is not None:
            val_dataset = PairwiseParquetDataset(
                parquet_path=val_data_path,
                tokenizer=tokenizer,
                max_seq_length=train.max_seq_length or -1,
                prompt_key=pairwise_prompt_key,
                label_key=pairwise_label_key,
                label_subkey=pairwise_label_subkey,
                reverse_label=pairwise_reverse_label,
                seed=seed + 1,  # Different seed for val
            )
        else:
            # Split train dataset
            val_size = max(1, len(train_dataset) // 10)
            train_size = len(train_dataset) - val_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
            )

        collate_fn = get_pairwise_collate_fn(
            max_seq_length=train.max_seq_length or -1,
        )

    elif is_listwise:
        fabric.print(f"Using ListwiseConfidenceDataset for loss_type={loss_type}")

        train_dataset = ListwiseConfidenceDataset(
            data_path=data_path,
            tokenizer=tokenizer,
            max_seq_length=train.max_seq_length or -1,
            max_list_size=max_list_size,
        )

        if val_data_path is not None:
            val_dataset = ListwiseConfidenceDataset(
                data_path=val_data_path,
                tokenizer=tokenizer,
                max_seq_length=train.max_seq_length or -1,
                max_list_size=max_list_size,
            )
        else:
            # Split
            val_size = max(1, len(train_dataset) // 10)
            train_size = len(train_dataset) - val_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
            )

        collate_fn = get_listwise_collate_fn(
            max_seq_length=train.max_seq_length or -1,
        )

    else:
        # Standard Pointwise
        # Create training dataset (expects preprocessed data)
        train_dataset = ConfidenceDataset(data_path=data_path, max_seq_length=train.max_seq_length or -1)

        # Load validation dataset
        if val_data_path is not None:
            # Use separate validation file
            fabric.print(f"Using separate validation dataset from: {val_data_path}")
            val_dataset = ConfidenceDataset(data_path=val_data_path, max_seq_length=train.max_seq_length or -1)
        else:
            # Use 10% split from training data
            fabric.print("Using 10% split from training data for validation")
            val_size = max(1, len(train_dataset) // 10)
            train_size = len(train_dataset) - val_size
            train_dataset, val_dataset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
            )

        collate_fn = get_confidence_collate_fn(
            max_seq_length=train.max_seq_length or -1,
        )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=train.micro_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=train.micro_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
    )

    train_dataloader, val_dataloader = fabric.setup_dataloaders(train_dataloader, val_dataloader)
    return train_dataloader, val_dataloader


if __name__ == "__main__":
    from jsonargparse import CLI

    CLI(setup)
