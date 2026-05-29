from typing import Optional, Tuple, Union

import torch
from diffusers import AutoencoderKL, AutoencoderTiny
from diffusers.configuration_utils import register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.autoencoders.vae import DecoderOutput, DiagonalGaussianDistribution
from diffusers.utils import BaseOutput
from diffusers.utils.accelerate_utils import apply_forward_hook

TINY_VAE_SRC = "madebyollin/taesd"  # cqyan/hybrid-sd-tinyvae


class R3D2AutoencoderOutput(BaseOutput):
    latents: torch.Tensor
    skip_activations: list[torch.Tensor]


class R3D2VAE(AutoencoderKL):
    """VAE with skip connections from encoder to decoder for R3D2 models."""

    @register_to_config
    def __init__(
        self,
        # Parent params
        in_channels: int = 3,
        out_channels: int = 3,
        down_block_types: Tuple[str] = ("DownEncoderBlock2D",),
        up_block_types: Tuple[str] = ("UpDecoderBlock2D",),
        block_out_channels: Tuple[int] = (64,),
        layers_per_block: int = 1,
        act_fn: str = "silu",
        latent_channels: int = 4,
        norm_num_groups: int = 32,
        sample_size: int = 32,
        use_quant_conv: bool = True,
        use_post_quant_conv: bool = True,
        mid_block_add_attention: bool = True,
        # R3D2 params
        use_skip: bool = True,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            act_fn=act_fn,
            latent_channels=latent_channels,
            norm_num_groups=norm_num_groups,
            sample_size=sample_size,
            use_quant_conv=use_quant_conv,
            use_post_quant_conv=use_post_quant_conv,
            mid_block_add_attention=mid_block_add_attention,
        )
        self.decoder.skip_convs = torch.nn.ModuleList(
            [
                torch.nn.Conv2d(512, 512, kernel_size=(1, 1), stride=(1, 1), bias=False),
                torch.nn.Conv2d(256, 512, kernel_size=(1, 1), stride=(1, 1), bias=False),
                torch.nn.Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), bias=False),
            ]
        )
        # Initialize to zero-conv (ish)
        for conv in self.decoder.skip_convs:
            torch.nn.init.constant_(conv.weight, 1e-5)

        self.use_skip = use_skip

        def _patched_enc_fwd(self, sample: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
            if self.gradient_checkpointing:
                raise NotImplementedError("Gradient checkpointing not implemented, see super class")

            sample = self.conv_in(sample)
            skips = []
            for block in self.down_blocks:
                if use_skip and block.downsamplers is not None:  # last block doesn't downsample
                    for resnet in block.resnets:
                        sample = resnet(sample, temb=None)
                    skips.append(sample)
                    for downsampler in block.downsamplers:
                        sample = downsampler(sample)
                else:
                    sample = block(sample)

            # remaining from super
            sample = self.mid_block(sample)
            sample = self.conv_norm_out(sample)
            sample = self.conv_act(sample)
            sample = self.conv_out(sample)
            return sample, skips

        self.encoder.forward = _patched_enc_fwd.__get__(self.encoder, self.encoder.__class__)

        # Patch decoder
        def _patched_dec_fwd(
            self,
            sample: torch.Tensor,
            skip_activations: list[torch.Tensor],
        ):
            if self.gradient_checkpointing:
                raise NotImplementedError("Gradient checkpointing not implemented, see super class")

            # init stage (from super)
            sample = self.conv_in(sample)
            upscale_dtype = next(iter(self.up_blocks.parameters())).dtype
            sample = self.mid_block(sample)
            sample = sample.to(upscale_dtype)

            # reverse order from going down to going up
            if use_skip:
                skip_activations = skip_activations[::-1]
                skip_i = 0

            # up with skip connections
            for up_block in self.up_blocks:
                sample = up_block(sample)
                if use_skip and up_block.upsamplers is not None:
                    sample = sample + self.skip_convs[skip_i](skip_activations[skip_i])
                    skip_i += 1

            # post-process (from super)
            sample = self.conv_norm_out(sample)
            sample = self.conv_act(sample)
            sample = self.conv_out(sample)
            return sample

        self.decoder.forward = _patched_dec_fwd.__get__(self.decoder, self.decoder.__class__)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, subfolder=None, **kwargs):
        """Load pretrained VAE and convert to R3D2VAE if needed."""
        if pretrained_model_name_or_path == "stabilityai/sd-turbo":
            # load with settings that allow key mismatch
            kwargs["low_cpu_mem_usage"] = False
            kwargs["device_map"] = None
        return super().from_pretrained(pretrained_model_name_or_path, subfolder=subfolder, **kwargs)

    @apply_forward_hook
    def encode(
        self, x: torch.Tensor, return_dict: bool = True
    ) -> Union[R3D2AutoencoderOutput, Tuple[torch.Tensor, list[torch.Tensor]]]:
        if self.use_slicing or self.use_tiling:
            raise NotImplementedError("Slicing and tiling not supported for R3D2VAE")

        latents, skip_activations = self.encoder(x)
        if self.quant_conv is not None:
            latents = self.quant_conv(latents)

        # for r3d2 we don't care about the distribution, so just pick the mean
        latents = DiagonalGaussianDistribution(latents).mean
        if not return_dict:
            return (latents, skip_activations)
        return R3D2AutoencoderOutput(latents=latents, skip_activations=skip_activations)

    @apply_forward_hook
    def decode(
        self,
        z: torch.Tensor,
        skip_activations: Optional[list[torch.Tensor]] = None,
        return_dict: bool = True,
    ) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        if self.use_slicing or self.use_tiling:
            raise NotImplementedError("Slicing and tiling not supported for R3D2VAE")

        if self.post_quant_conv is not None:
            z = self.post_quant_conv(z)
        dec_out = self.decoder(z, skip_activations)

        if not return_dict:
            return (dec_out,)
        return DecoderOutput(sample=dec_out)


class TinyR3D2VAE(AutoencoderTiny, PeftAdapterMixin):
    """Tiny VAE with skip connections from encoder to decoder for R3D2 models."""

    @register_to_config
    def __init__(
        self,
        # Parent params
        in_channels: int = 3,
        out_channels: int = 3,
        encoder_block_out_channels: Tuple[int, ...] = (64, 64, 64, 64),
        decoder_block_out_channels: Tuple[int, ...] = (64, 64, 64, 64),
        act_fn: str = "relu",
        upsample_fn: str = "nearest",
        latent_channels: int = 4,
        upsampling_scaling_factor: int = 2,
        num_encoder_blocks: Tuple[int, ...] = (1, 3, 3, 3),
        num_decoder_blocks: Tuple[int, ...] = (3, 3, 3, 1),
        latent_magnitude: int = 3,
        latent_shift: float = 0.5,
        force_upcast: bool = False,
        scaling_factor: float = 1.0,
        shift_factor: float = 0.0,
        # R3D2 params
        use_skip: bool = True,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            encoder_block_out_channels=encoder_block_out_channels,
            decoder_block_out_channels=decoder_block_out_channels,
            act_fn=act_fn,
            upsample_fn=upsample_fn,
            latent_channels=latent_channels,
            upsampling_scaling_factor=upsampling_scaling_factor,
            num_encoder_blocks=num_encoder_blocks,
            num_decoder_blocks=num_decoder_blocks,
            latent_magnitude=latent_magnitude,
            latent_shift=latent_shift,
            force_upcast=force_upcast,
            scaling_factor=scaling_factor,
            shift_factor=shift_factor,
        )
        self.decoder.skip_convs = torch.nn.ModuleList(
            [
                torch.nn.Conv2d(64, 64, kernel_size=(1, 1), stride=(1, 1), bias=False),
                torch.nn.Conv2d(64, 64, kernel_size=(1, 1), stride=(1, 1), bias=False),
                torch.nn.Conv2d(64, 64, kernel_size=(1, 1), stride=(1, 1), bias=False),
            ]
        )
        # Initialize to zero-conv (ish)
        for conv in self.decoder.skip_convs:
            torch.nn.init.constant_(conv.weight, 1e-5)

        self.use_skip = use_skip

        # Patch encoder
        enc_indices = []
        for i, layer in enumerate(self.encoder.layers):
            if getattr(layer, "stride", (1, 1))[0] == 2:
                enc_indices.append(i)

        def _patched_enc_fwd(self, x):
            x = x.add(1).div(2)
            curr, skips = 0, []
            for skip_layer in enc_indices:
                x = self.layers[curr:skip_layer](x)
                if use_skip:
                    skips.append(x)
                curr = skip_layer
            return self.layers[curr:](x), skips

        self.encoder.forward = _patched_enc_fwd.__get__(self.encoder, self.encoder.__class__)

        # Patch decoder
        dec_indices = []
        for i, layer in enumerate(self.decoder.layers):
            if getattr(layer, "scale_factor", 1) >= 2:
                dec_indices.append(i + 1)

        def _patched_dec_fwd(self, x, skip_activations):
            x = torch.tanh(x / 3) * 3
            curr = 0
            for i, skip_layer in enumerate(dec_indices):
                x = self.layers[curr : skip_layer + 1](x)
                if use_skip:
                    x = x + self.skip_convs[i](skip_activations[::-1][i])
                curr = skip_layer + 1
            x = self.layers[curr:](x)
            return x.mul(2).sub(1)

        self.decoder.forward = _patched_dec_fwd.__get__(self.decoder, self.decoder.__class__)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, subfolder=None, **kwargs):
        """Load pretrained VAE and convert to R3D2VAE if needed."""
        if pretrained_model_name_or_path == "stabilityai/sd-turbo":
            pretrained_model_name_or_path = TINY_VAE_SRC  # patch so we can load pipeline from sd-turbo
        if pretrained_model_name_or_path == TINY_VAE_SRC:
            subfolder = None  # src only contains vae weights
            kwargs.pop("variant", None)
            # load with settings that allow key mismatch, due to no skip conns
            kwargs["low_cpu_mem_usage"] = False
            kwargs["device_map"] = None
        return super().from_pretrained(pretrained_model_name_or_path, subfolder=subfolder, **kwargs)

    @apply_forward_hook
    def encode(
        self, x: torch.Tensor, return_dict: bool = True
    ) -> Union[R3D2AutoencoderOutput, Tuple[torch.Tensor, list[torch.Tensor]]]:
        if self.use_slicing or self.use_tiling:
            raise NotImplementedError("Slicing and tiling not supported for TinyR3D2VAE")
        latents, skip_activations = self.encoder(x)
        if not return_dict:
            return (latents, skip_activations)
        return R3D2AutoencoderOutput(latents=latents, skip_activations=skip_activations)

    @apply_forward_hook
    def decode(
        self,
        x: torch.Tensor,
        skip_activations: Optional[list[torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> Union[DecoderOutput, Tuple[torch.Tensor]]:
        if self.use_slicing or self.use_tiling:
            raise NotImplementedError("Slicing and tiling not supported for TinyR3D2VAE")
        x = self.decoder(x, skip_activations)
        if not return_dict:
            return (x,)
        return DecoderOutput(sample=x)
