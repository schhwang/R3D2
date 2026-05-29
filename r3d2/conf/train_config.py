from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    # Setup & Logging
    project_name: str = "R3D2"
    """Project name for wandb"""
    wandb_entity: Optional[str] = None
    """Wandb entity. If None, uses your default wandb entity."""
    experiment_name: Optional[str] = None
    """Experiment name for wandb. If None, the name will be set to the model name"""
    output_dir: str = "outputs"
    """Output directory for the model"""
    checkpointing_steps: int = 1000
    """Checkpointing steps before saving the model state"""
    max_num_checkpoints: int = 1
    """Maximum number of checkpoints to save"""
    seed: Optional[int] = 1337
    """Seed for the random number generator"""
    profile: bool = False
    """Whether to profile the training"""
    resume_from_checkpoint: Optional[str] = None
    """Whether to resume from a checkpoint"""

    # General training Params
    num_epochs: int = 15
    """Number of epochs to train the model"""
    batch_size: int = 1
    """Batch size for training per process."""
    learning_rate: float = 1e-4
    """Learning rate for the optimizer."""
    gradient_accumulation_steps: int = 1
    """Number of updates steps to accumulate before performing a backward/update pass."""
    num_workers: int = 0
    """Number of workers for the dataloader."""
    mixed_precision: Optional[str] = None
    """Mixed precision training. Can be one of: fp16, bf16, no. If None, it will be set to the default value of the accelerator."""
    vae_full_precision: bool = False
    """Whether to use full precision for the VAE. The vanilla SDXL 1.0 VAE can cause NaNs due to large activation values. Some custom models might already have a solution"""
    use_ema: bool = False
    """Use EMA for the unet"""
    train_max_frames: Optional[int] = None
    """Maximum number of frames to use for training. If None, all frames will be used."""
    compile: bool = False
    """Whether to compile the model"""

    # Validation
    validation_every: int = 500
    """Perform validation every n steps"""
    val_batch_size: int = 3
    """Batch size for validation"""
    val_save_num: int = 1
    """Number of validation images to save"""
    val_max_frames: Optional[int] = None
    """Maximum number of frames to use for validation"""

    # Learning rate scheduler
    lr_scheduler: str = "constant_with_warmup"
    """Learning rate scheduler type. Can be one of: constant, cosine, polynomial, constant_with_warmup, cosine_with_restarts, linear"""
    warmup_steps: int = 500
    """Number of warmup steps for the learning rate scheduler."""

    # Optimizer and very specific params
    adam_betas: tuple = (0.9, 0.999)
    adam_weight_decay: float = 1e-2
    adam_epsilon: float = 1e-08
    max_grad_norm: float = 1.0
    allow_tf32: bool = True  # faster in Ampere GPUs https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices

    scale_lr_with_num_processes: bool = True
    """Whether to scale the learning rate with the number of processes. If True, the learning rate will be multiplied by the number of processes. This is useful for distributed training."""

    export_only: bool = False
