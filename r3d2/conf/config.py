from dataclasses import dataclass
from typing import Dict

import tyro

from r3d2.conf.train_config import TrainingConfig
from r3d2.data.r3d3 import R3D3DatasetConfig
from r3d2.models.r3d2 import R3D2Config, R3D2Settings
from r3d2.trainers.pix2pix_trainer import Pix2PixTrainerConfig
from r3d2.utils.config_utils import InstantiateConfig


@dataclass
class ConfigType:
    model: InstantiateConfig
    data: InstantiateConfig
    trainer: InstantiateConfig

    def instantiate(self):
        model = self.model.instantiate()
        data = self.data.instantiate()
        trainer = self.trainer.instantiate()

        return model, data, trainer


_configs: Dict[str, ConfigType] = {}

# mae_lambda is set to 0 as it is not good for this usecase.

# Main model from the paper: full resolution with the tiny VAE (fast inference).
_configs["R3D2"] = ConfigType(
    model=R3D2Config(config=R3D2Settings(use_tiny_vae=True, mae_lambda=0.0)),
    data=R3D3DatasetConfig(),
    trainer=Pix2PixTrainerConfig(
        train_cfg=TrainingConfig(
            batch_size=1,
            num_epochs=5,
            num_workers=8,
            learning_rate=1e-4,
            gradient_accumulation_steps=1,
            experiment_name="R3D2",
            checkpointing_steps=2000,
            val_batch_size=2,
            validation_every=1000,
            val_max_frames=500,
        )
    ),
)

# Full resolution with the regular (larger) VAE: higher quality, slower.
_configs["R3D2-big"] = ConfigType(
    model=R3D2Config(config=R3D2Settings(mae_lambda=0.0)),
    data=R3D3DatasetConfig(),
    trainer=Pix2PixTrainerConfig(
        train_cfg=TrainingConfig(
            batch_size=1,
            num_epochs=5,
            num_workers=8,
            learning_rate=1e-4,
            gradient_accumulation_steps=1,
            experiment_name="R3D2-big",
            checkpointing_steps=2000,
            val_batch_size=2,
            validation_every=1000,
            val_max_frames=500,
        )
    ),
)

# Low resolution (512x512) with the tiny VAE: quick experiments / lower compute.
_configs["R3D2-fast"] = ConfigType(
    model=R3D2Config(config=R3D2Settings(use_tiny_vae=True, mae_lambda=0.0)),
    data=R3D3DatasetConfig(image_size=(512, 512)),
    trainer=Pix2PixTrainerConfig(
        train_cfg=TrainingConfig(
            batch_size=8,
            num_epochs=5,
            num_workers=8,
            learning_rate=4e-4,
            gradient_accumulation_steps=1,
            experiment_name="R3D2-fast",
            val_batch_size=4,
            validation_every=500,
            val_max_frames=100,
        )
    ),
)

# Create a subcommand type from the list of configs.
ConfigList = tyro.conf.SuppressFixed[  # Don't show unparseable (fixed) arguments in helptext.
    tyro.extras.subcommand_type_from_defaults(defaults=_configs)
]
