import logging
from dataclasses import dataclass, field
from typing import Optional, Type

import lpips
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler
from peft import LoraConfig
from rich.logging import RichHandler

from r3d2.models.base import BaseModel
from r3d2.modules.vae.r3d2_vae import R3D2VAE, TinyR3D2VAE
from r3d2.modules.perceptual_loss import VGGPerceptualLoss
from r3d2.modules.pipelines.r3d2_pipeline import R3D2Pipeline
from r3d2.utils.config_utils import InstantiateConfig

log = logging.getLogger("rich")

VAE_LORA_LAYERS = [
    "conv1",
    "conv2",
    "conv_in",
    "conv_shortcut",
    "conv",
    "conv_out",
    # These are there in pix2pix-turbo but imo weird
    # "skip_conv_1", "skip_conv_2", "skip_conv_3", "skip_conv_4",
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
]

VAE_TINY_LORA_LAYERS = [
    # standalone conv layers
    "layers.0",
    "layers.6",
    "layers.16",
    # convs inside blocks
    ".conv.0",
    ".conv.2",
    ".conv.4",
]


@dataclass
class R3D2Settings:
    lora_rank_unet: int = 8
    lora_rank_vae: int = 4

    use_vae_skip: bool = True
    use_tiny_vae: bool = False
    timestep: int = 200

    lpips_lambda: float = 1.0
    mae_lambda: float = 1.0
    gram_lambda: float = 0.5


@dataclass
class R3D2Config(InstantiateConfig):
    _target: Type = field(default_factory=lambda: R3D2)
    checkpoint_path: Optional[str] = None
    config: R3D2Settings = field(default_factory=lambda: R3D2Settings())


class R3D2(BaseModel):
    """Diffusion-based model that restores 3D Gaussian Splatting renders."""

    name = "r3d2"
    hf_name = "stabilityai/sd-turbo"

    def __init__(self, checkpoint_path, config: R3D2Settings):
        super().__init__()
        self.config = config

        # Load initial model from checkpoint or base SD-Turbo
        if not checkpoint_path:  # init from sd-turbo
            if self.config.use_tiny_vae:
                vae = TinyR3D2VAE.from_pretrained("madebyollin/taesd", use_skip=self.config.use_vae_skip)
            else:
                vae = R3D2VAE.from_pretrained(self.hf_name, subfolder="vae", use_skip=self.config.use_vae_skip)
            scheduler = DDPMScheduler.from_pretrained(self.hf_name, subfolder="scheduler")
            pipe = R3D2Pipeline.from_pretrained(self.hf_name, vae=vae, scheduler=scheduler)
        else:
            pipe = R3D2Pipeline.from_pretrained(checkpoint_path)

        # Extract components
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer
        self.sched = pipe.scheduler

        # Configure scheduler for training
        self.sched.set_timesteps(timesteps=[config.timestep])
        self.timestep = config.timestep

        # Apply LoRA if needed (and if starting from base model)
        if not checkpoint_path and (config.lora_rank_unet > 0 or config.lora_rank_vae > 0):
            self._initialize_lora_adapters()  # TODO: what if resuming mid-lora training?

        # Configure parameters for training
        self._set_trainable_parameters()

        # For loss computations
        self.lpips = lpips.LPIPS(net="vgg", verbose=False)
        self.gram_loss = VGGPerceptualLoss(resize=False)
        self._null_embedding = None

    def _initialize_lora_adapters(self):
        """Initialize LoRA adapters for UNet and VAE."""

        # Initialize UNet LoRA
        if self.config.lora_rank_unet > 0:
            unet_lora_config = LoraConfig(
                r=self.config.lora_rank_unet,
                init_lora_weights="gaussian",
                target_modules=[
                    "to_k",
                    "to_q",
                    "to_v",
                    "to_out.0",
                    "conv",
                    "conv1",
                    "conv2",
                    "conv_shortcut",
                    "conv_out",
                    "proj_in",
                    "proj_out",
                    "ff.net.2",
                    "ff.net.0.proj",
                ],
            )
            self.unet.add_adapter(unet_lora_config)

        # Initialize VAE LoRA
        if self.config.lora_rank_vae > 0:
            vae_lora_config = LoraConfig(
                r=self.config.lora_rank_vae,
                init_lora_weights="gaussian",
                target_modules=VAE_TINY_LORA_LAYERS if self.config.use_tiny_vae else VAE_LORA_LAYERS,
                exclude_modules="encoder.*",
            )
            self.vae.add_adapter(vae_lora_config)

    def _set_trainable_parameters(self):
        """Configure which parameters should be trained."""
        # Freeze all parameters first
        self.text_encoder.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)

        # Enable LoRA parameters
        for n, _p in self.unet.named_parameters():
            if "lora" in n:
                _p.requires_grad = True

        for n, _p in self.vae.named_parameters():
            if "lora" in n:
                _p.requires_grad = True

        # Enable specific modules
        self.unet.conv_in.requires_grad_(True)
        if self.config.use_vae_skip:
            self.vae.decoder.skip_convs.requires_grad_(True)

    def _step(self, noisy_img, encoder_hidden_states):
        encoded, skip_acts = self.vae.encode(noisy_img, return_dict=False)
        encoded = encoded * self.vae.config.scaling_factor

        self.sched.scale_model_input(encoded, self.timestep)
        timestep_unet = torch.tensor([self.timestep] * encoded.shape[0], device=self.unet.device)
        model_pred = self.unet(encoded, timestep_unet, encoder_hidden_states=encoder_hidden_states).sample
        x_denoised = self.sched.step(model_pred, self.timestep, encoded, return_dict=True).prev_sample
        x_denoised = x_denoised.to(model_pred.dtype)
        x_pred = (self.vae.decode(x_denoised / self.vae.config.scaling_factor, skip_acts).sample).clamp(-1, 1)
        return x_pred

    def forward(self, batch, null_embedding, vae_dtype, weight_dtype):
        noisy_img = batch["pred"]

        encoder_hidden_states = null_embedding.detach().repeat(noisy_img.shape[0], 1, 1)
        x_pred = self._step(noisy_img, encoder_hidden_states)

        x_gt = batch["gt"]
        loss = torch.tensor(0.0, device=x_gt.device, dtype=x_gt.dtype)
        loss_dict = {}
        if self.config.mae_lambda > 0:
            loss_mae = F.mse_loss(x_pred.float(), x_gt.float(), reduction="mean")
            loss_dict["mae"] = loss_mae.detach()
            loss += self.config.mae_lambda * loss_mae
        if self.config.lpips_lambda > 0:
            loss_lpips = self.lpips(x_pred.float(), x_gt.float()).mean()
            loss_dict["lpips"] = loss_lpips.detach()
            loss += self.config.lpips_lambda * loss_lpips
        # use gram matrix to encourage the same style
        if self.config.gram_lambda > 0:
            loss_gram = self.gram_loss(x_pred.float(), x_gt.float()).mean()
            loss += self.config.gram_lambda * loss_gram
            loss_dict["gram"] = loss_gram.detach()

        return loss, loss_dict

    def compile(self, **kwargs):
        self.unet = torch.compile(self.unet, **kwargs)
        self.vae = torch.compile(self.vae, **kwargs)
        self.lpips = torch.compile(self.lpips, **kwargs)
        self.gram_loss = torch.compile(self.gram_loss, **kwargs)

    def trainable_params(self):
        params = [*self.unet.conv_in.parameters()]
        if self.config.use_vae_skip:
            params += [*self.vae.decoder.skip_convs.parameters()]

        for n, _p in self.unet.named_parameters():
            if "lora" in n:
                params.append(_p)
        for n, _p in self.vae.named_parameters():
            if "lora" in n:
                params.append(_p)
        return params

    def get_pipeline(self, weight_dtype=None):
        """Get pipeline with current weights for inference."""
        return R3D2Pipeline.from_pretrained(
            self.hf_name,
            unet=self.unet,
            vae=self.vae,
            scheduler=self.sched,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            safety_checker=None,
            torch_dtype=weight_dtype,
            timestep=self.timestep,
        )

    def encode_prompt(self, prompt):
        """Encode a text prompt into embeddings."""
        tokens = self.tokenizer(
            prompt,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        embeddings = self.text_encoder(tokens.input_ids.to(self.text_encoder.device))[0]
        return embeddings

    def config_dict(self) -> dict:
        return {
            "hf_name": self.hf_name,
            "lora_rank_unet": self.config.lora_rank_unet,
            "lora_rank_vae": self.config.lora_rank_vae,
            "use_vae_skip": self.config.use_vae_skip,
            "use_tiny_vae": self.config.use_tiny_vae,
            "timestep": self.config.timestep,
        }

    def sanity_check(self):
        return True

    @property
    def unet_lora_patterns(self):
        return ("lora", "conv_in")

    @property
    def vae_lora_patterns(self):
        return ("lora", "skip_conv")


if __name__ == "__main__":
    # Smoke test: build the model and an inference pipeline from base weights.
    logging.basicConfig(
        level="NOTSET", format="%(message)s", datefmt="[%X]", handlers=[RichHandler(level=logging.INFO)]
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = R3D2Config().instantiate().to(device)
    pipeline = model.get_pipeline()
    log.info("Built R3D2 model and pipeline successfully")
