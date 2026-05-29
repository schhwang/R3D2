from abc import ABCMeta, abstractmethod
from typing import Any, Optional

import torch


class BaseModel(torch.nn.Module, metaclass=ABCMeta):
    """Base class for all models"""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the model"""
        raise NotImplementedError("Missing name for model")

    @abstractmethod
    def sanity_check(self):
        """Sanity check for the model"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def config_dict(self) -> dict:
        """Returns the config of the model"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def get_pipeline(self, weight_dtype: Optional[torch.dtype] = None) -> Any:
        """Returns the HF pipeline initialized with the model"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def encode_prompt(self, prompt: str):
        """Encodes the prompt"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def forward(self, batch, *args, **kwargs):
        """Perform a training step and compute the loss"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def trainable_params(self):
        """Return all trainable parameters"""
        raise NotImplementedError("Subclasses must implement this method")

    @abstractmethod
    def compile(self, **kwargs):
        """Compile the model"""
        raise NotImplementedError("Subclasses must implement this method")

    @property
    def is_lora(self):
        """Check if the model has LoRA weights"""
        return any("lora" in n for n, _ in self.unet.named_parameters())

    @property
    def unet_lora_patterns(self):
        """Patterns to match for UNet LoRA weights"""
        return ("lora",)

    @property
    def vae_lora_patterns(self):
        """Patterns to match for VAE LoRA weights"""
        return ("lora",)
