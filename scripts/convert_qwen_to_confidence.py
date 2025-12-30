#!/usr/bin/env python
# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
"""Convert Qwen3-8B checkpoint to Qwen3-8B-conf (with confidence head)."""

import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

# Add parent directory to path to import litgpt
sys.path.append(str(Path(__file__).parent.parent))

from litgpt.config import Config
from litgpt.model import GPT
from litgpt.utils import CLI, incremental_save


def _init_confidence_head_parameters(head: nn.Module) -> None:
    """Initialize confidence head parameters depending on architecture."""
    for module in head.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            module.reset_parameters()


def convert_checkpoint(
    input_dir: Path,
    output_dir: Path,
    confidence_head_type: str = "linear",
    confidence_head_num_gates: int = 4,
    confidence_head_dropout: float = 0.0,
) -> None:
    """Convert a standard checkpoint to confidence head checkpoint.

    Args:
        input_dir: Path to input checkpoint directory
        output_dir: Path to output checkpoint directory
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    print(f"Converting checkpoint from {input_dir} to {output_dir}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load original config
    print("Loading original config...")
    config = Config.from_checkpoint(input_dir)

    # Enable confidence head with requested type
    config.use_confidence_head = True
    config.confidence_head_type = confidence_head_type
    config.confidence_head_num_gates = confidence_head_num_gates
    config.confidence_head_dropout = confidence_head_dropout

    # Create model with confidence head
    print("Creating model with confidence head...")
    model = GPT(config)

    # Load pretrained weights
    checkpoint_path = input_dir / "lit_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Load state dict (strict=False to skip confidence_head which doesn't exist yet)
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # Detect original dtype from checkpoint
    sample_tensor = next(iter(state_dict.values()))
    original_dtype = sample_tensor.dtype
    print(f"Original checkpoint dtype: {original_dtype}")

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    print(f"Missing keys (expected): {missing_keys}")
    print(f"Unexpected keys: {unexpected_keys}")

    # Initialize confidence head parameters before dtype conversion
    if hasattr(model, "confidence_head"):
        print("Initializing confidence head...")
        _init_confidence_head_parameters(model.confidence_head)
        params = list(model.confidence_head.parameters())
        if params:
            print(f"Confidence head dtype after init: {params[0].dtype}")
        else:
            print("Confidence head has no parameters.")

    # Convert entire model to original dtype
    print(f"Converting model to {original_dtype}...")
    model = model.to(dtype=original_dtype)

    # Save checkpoint using incremental_save (same as LitGPT's convert_hf_checkpoint.py)
    checkpoint_file = output_dir / "lit_model.pth"
    print(f"Saving checkpoint to {checkpoint_file}...")
    with incremental_save(checkpoint_file) as saver:
        saver.save(model.state_dict())

    # Save updated config using official LitGPT utility
    print("Saving config...")
    from litgpt.utils import save_config

    save_config(config, output_dir)

    # Copy tokenizer files
    print("Copying tokenizer files...")
    import shutil

    for file in ["tokenizer.json", "tokenizer_config.json", "generation_config.json"]:
        src = input_dir / file
        if src.exists():
            shutil.copy(src, output_dir / file)
            print(f"  Copied {file}")

    print(f"\n✅ Conversion complete!")
    print(f"Output directory: {output_dir}")
    print(f"\nTo use this checkpoint:")
    print(f"  python litgpt/finetune/confidence.py \\")
    print(f"    --checkpoint_dir {output_dir} \\")
    print(f"    --data_path data/confidence_train.jsonl")


if __name__ == "__main__":
    CLI(convert_checkpoint)
