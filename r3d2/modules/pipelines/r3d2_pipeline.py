"""This is an exportable r3d2 pipeline"""

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import PIL
import torch
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.image_processor import PipelineImageInput, VaeImageProcessor
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
from diffusers.utils import BaseOutput
from peft import LoraConfig
from safetensors.torch import load_file, save_file
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

from r3d2.modules.vae.r3d2_vae import R3D2VAE, TinyR3D2VAE

log = logging.getLogger("rich")


@dataclass
class R3D2PipelineOutput(BaseOutput):
    """
    Output class for R3D2 pipelines.

    Args:
        images (`List[PIL.Image.Image]`, `np.ndarray` or `torch.Tensor`)
            List of denoised PIL images of length `batch_size` or NumPy array / torch.Tensor of shape
            `(batch_size, height, width, num_channels)`.
    """

    images: Union[List[PIL.Image.Image], np.ndarray, torch.Tensor]


class R3D2Pipeline(StableDiffusionPipeline):
    """Pipeline for R3D2 image-to-image generation."""

    _lora_loadable_modules = ["unet", "vae"]

    def __init__(
        self,
        vae: Union[R3D2VAE, TinyR3D2VAE],
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        unet: UNet2DConditionModel,
        scheduler: DDPMScheduler,
        # safety_checker: StableDiffusionSafetyChecker,
        # feature_extractor: CLIPImageProcessor,
        image_encoder: CLIPVisionModelWithProjection = None,
        timestep: int = 200,
    ):
        # Skip over the immediate superclass init, but call all upstream init methods
        super(StableDiffusionPipeline, self).__init__()

        if "r3d2" not in vae.__class__.__name__.lower():
            raise ValueError(
                f"VAE must be a R3D2VAE or TinyR3D2VAE, got {vae.__class__.__name__}.\n"
                "When loading from a non-r3d2 checkpoint, you must initialize components separately. E.g.:\n"
                "    vae = R3D2VAE.from_pretrained('stabilityai/sd-turbo')\n"
                "    scheduler = DDPMScheduler.from_pretrained('stabilityai/sd-turbo')\n"
                "    pipeline = R3D2Pipeline.from_pretrained('stabilityai/sd-turbo', \n"
                "                            vae=vae,\n"
                "                            scheduler=scheduler,\n"
                "                            **kwargs)"
            )

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            # safety_checker=safety_checker,
            # feature_extractor=feature_extractor,
            image_encoder=image_encoder,
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.scheduler.set_timesteps(timesteps=[timestep])
        self.register_to_config(timestep=timestep)

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        output_type: str = "pil",
        generator=None,
        return_dict: bool = True,
        prompt: Optional[str | list[str]] = None,
    ) -> R3D2PipelineOutput:
        del prompt  # r3d2 is unconditional

        # Encode (distorted/ugly) image
        image = self.image_processor.preprocess(image)
        image = image.to(self.device)
        encoded, skip_activations = self.vae.encode(image, return_dict=False)
        encoded = encoded * self.vae.config.scaling_factor

        # Use null embedding for prompt, compute first time method is called
        if not hasattr(self, "null_embedding"):
            self.null_embedding = self.encode_prompt("", self.device, 1, False)[0][0]
        encoder_hidden_states = self.null_embedding.to(self.device).repeat(encoded.shape[0], 1, 1)

        # Treat the encoded image as the noisy latent at the given timestep
        timestep = self.scheduler.timesteps[0]
        self.scheduler.scale_model_input(encoded, timestep)
        timestep_unet = torch.tensor([timestep], device=self.device)
        model_pred = self.unet(encoded, timestep=timestep_unet, encoder_hidden_states=encoder_hidden_states).sample
        img_denoised = self.scheduler.step(model_pred, timestep, encoded, return_dict=True).prev_sample
        img_denoised = img_denoised.to(model_pred.dtype)

        # Standard pipeline decode stuff
        if not output_type == "latent":
            img_pred = self.vae.decode(img_denoised / self.vae.config.scaling_factor, skip_activations).sample.clamp(
                -1, 1
            )
        else:
            img_pred = img_denoised
        img_pred = self.image_processor.postprocess(img_pred, output_type=output_type)
        self.maybe_free_model_hooks()
        if not return_dict:
            return (img_pred,)
        return R3D2PipelineOutput(images=img_pred)

    def save_lora_weights(self, save_directory, unet_patterns=("lora",), vae_patterns=("lora",), **kwargs):
        """Save only LoRA weights and skip connection weights."""
        os.makedirs(save_directory, exist_ok=True)

        # Add PEFT configs if available. throw error if multiple configs are found
        for module_name, patterns in [("unet", unet_patterns), ("vae", vae_patterns)]:
            module = getattr(self, module_name)
            if hasattr(module, "peft_config"):
                if len(module.peft_config) > 1:
                    raise ValueError("Multiple PEFT configs found for UNet, behaviour undefined")
                lora_config = next(iter(module.peft_config.values()))
                lora_dir = os.path.join(save_directory, module_name)
                lora_config.save_pretrained(lora_dir)
                module_lora = {k: v for k, v in module.state_dict().items() if any(p in k for p in patterns)}
                save_file(module_lora, os.path.join(lora_dir, "lora.safetensors"))

        return save_directory

    def load_lora_weights(self, lora_weights_name_or_path, **kwargs):
        """Load R3D2 LoRA weights."""
        for module_name in ["unet", "vae"]:
            module = getattr(self, module_name)
            # Load module LoRA if available
            module_dir = os.path.join(lora_weights_name_or_path, module_name)
            if os.path.exists(module_dir):
                # Read config and create lora layers
                lora_config = LoraConfig.from_pretrained(module_dir)
                module.add_adapter(lora_config)
                # Load lora weights
                module_weights = load_file(os.path.join(module_dir, "lora.safetensors"))
                current_module_sd = module.state_dict()
                for k, v in module_weights.items():
                    if k in current_module_sd:
                        current_module_sd[k] = v
                    else:
                        log.warning(f"Key {k} not found in {module_name} state dict")
                module.load_state_dict(current_module_sd)
        return self

    # needed to override the default here to vae instead of text_encoder
    def fuse_lora(self, components: list[str] = ["unet", "vae"], **kwargs):
        super().fuse_lora(components=components, **kwargs)

    @classmethod
    def from_lora(cls, lora_weights_name_or_path, use_tiny: bool = True, **kwargs):
        if use_tiny:
            vae = TinyR3D2VAE.from_pretrained("madebyollin/taesd")
        else:
            vae = R3D2VAE.from_pretrained("stabilityai/sd-turbo", subfolder="vae")
        scheduler = DDPMScheduler.from_pretrained("stabilityai/sd-turbo", subfolder="scheduler")
        pipeline = cls.from_pretrained("stabilityai/sd-turbo", vae=vae, scheduler=scheduler)
        try:
            pipeline.load_lora_weights(lora_weights_name_or_path)
        except Exception as e:
            log.warning("Failed to load LoRA weights, if you are using a TinyVAE, try use_tiny=True.")
            raise e
        pipeline.fuse_lora()
        pipeline.unload_lora_weights()
        return pipeline
