import json
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import Optional, Tuple, Type

import torch
from PIL import Image as PILImage
from torchvision import transforms

from r3d2.utils.config_utils import InstantiateConfig

logger = getLogger("rich")

# Sequences excluded from training/validation (bad data).
BLACKLIST = [
    "15832924468527961_1564_160_1584_160",
    "11392401368700458296_1086_429_1106_429",
    "12161824480686739258_1813_380_1833_380",
    "13390791323468600062_6718_570_6738_570",
    "13823509240483976870_1514_190_1534_190",
    "14143054494855609923_4529_100_4549_100",
    "15265053588821562107_60_000_80_000",
    "15628918650068847391_8077_670_8097_670",
    "15787777881771177481_8820_000_8840_000",
    "16336545122307923741_486_637_506_637",
    "12820461091157089924_5202_916_5222_916",
    "14262448332225315249_1280_000_1300_000",
    "16767575238225610271_5185_000_5205_000",
    "17962792089966876718_2210_933_2230_933",
    "5372281728627437618_2005_000_2025_000",
    "5373876050695013404_3817_170_3837_170",
    "5832416115092350434_60_000_80_000",
    "2506799708748258165_6455_000_6475_000",
]


@dataclass
class R3D3DatasetConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: R3D3Dataset)
    data_path: str = "data/r3d3"
    """Path to the dataset directory containing metadata.json"""
    image_size: Tuple[int, int] = (1080, 1920)
    """Image size to center-crop to"""
    normalize: bool = True
    """Whether to normalize the images to [-1, 1]"""
    cams_to_use: Optional[Tuple[str, ...]] = ("FRONT",)
    """If set, keep only frames whose filename matches one of these camera tokens
    (e.g. ("FRONT",)). None means use every frame in the metadata."""


class R3D3Dataset:
    """Loads (pred, gt) image pairs for training R3D2.

    Expects a ``metadata.json`` in ``data_path`` of the form::

        {
          "root": "/path/to/render/root",
          "train": [{"seq": "...",
                     "gt": "rel/.../gt-rgb/FRONT_00000001.jpg",
                     "wo_shadow": "rel/.../rgb/FRONT_00000001.jpg"}, ...],
          "val":   [...]
        }

    ``gt`` is the ground-truth image and ``wo_shadow`` is the rendered prediction used
    as the model input. Both paths are relative to the top-level ``root``.
    """

    image_size: Tuple[int, int]
    data_path: Path

    def __init__(
        self,
        data_path: str,
        image_size: Tuple[int, int] = (1080, 1920),
        normalize: bool = True,
        cams_to_use: Optional[Tuple[str, ...]] = ("FRONT",),
    ):
        self.image_size = image_size
        self.data_path = Path(data_path)
        self.normalize = normalize
        self.cams_to_use = cams_to_use

        assert self.data_path.exists(), f"Path {self.data_path} does not exist"
        assert self.data_path.is_dir(), f"Path {self.data_path} is not a directory"
        assert Path.joinpath(self.data_path, "metadata.json").exists(), (
            f"Path {self.data_path} does not contain metadata.json"
        )

    def config_dict(self):
        return {
            "data_path": self.data_path,
            "image_size": self.image_size,
            "normalize": self.normalize,
            "cams_to_use": self.cams_to_use,
        }

    def get_dataloader(
        self,
        split: str,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 4,
        pin_memory: bool = True,
        max_samples: Optional[int] = None,
    ) -> torch.utils.data.DataLoader:
        """Get the dataloader for the dataset."""
        ds = FastR3D3Dataset(
            data_path=self.data_path,
            split=split,
            image_size=self.image_size,
            normalize=self.normalize,
            cams_to_use=self.cams_to_use,
        )
        logger.info(f"Loaded {len(ds)} samples from {split} split")

        # Truncate the dataset if max_samples is specified
        if max_samples is not None and max_samples < len(ds):
            logger.info(f"Truncated {split} dataset to {max_samples} samples from {len(ds)} samples")
            indices = torch.randperm(len(ds))[:max_samples].tolist()
            ds = torch.utils.data.Subset(ds, indices)

        return torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
        )


class FastR3D3Dataset(torch.utils.data.Dataset):
    """Loads (pred, gt) image pairs from a folder containing a metadata.json.

    See :class:`R3D3Dataset` for the expected metadata format.
    """

    def __init__(
        self,
        data_path: Path,
        split: str,
        image_size: Tuple[int, int] = (1080, 1920),
        normalize: bool = True,
        cams_to_use: Optional[Tuple[str, ...]] = ("FRONT",),
    ):
        self.image_size = image_size
        self.data_path = Path(data_path)
        assert self.data_path.exists(), f"Path {self.data_path} does not exist"
        assert self.data_path.is_dir(), f"Path {self.data_path} is not a directory"
        assert Path.joinpath(self.data_path, "metadata.json").exists(), (
            f"Path {self.data_path} does not contain metadata.json"
        )
        assert split in ["train", "val"], f"Split {split} not in train or val"

        with open(Path.joinpath(self.data_path, "metadata.json"), "r") as f:
            metadata = json.load(f)

        self._render_root = Path(metadata["root"])
        self.inputs = []
        self.targets = []

        for frame in metadata[split]:
            seq = frame["seq"].split("-")[-1]
            if seq in BLACKLIST:
                continue

            # Optionally keep only the requested cameras. We append "_0" so that e.g.
            # "FRONT" does not also match "FRONT_RIGHT" frames (filenames are
            # "<CAMERA>_<frame index>" with zero-padded indices).
            name = Path(frame["gt"]).name
            if cams_to_use is not None and not any(cam + "_0" in name for cam in cams_to_use):
                continue

            gt_path = Path.joinpath(self._render_root, Path(frame["gt"]))
            pred_path = Path.joinpath(self._render_root, Path(frame["wo_shadow"]))
            if gt_path.exists() and pred_path.exists():
                self.inputs.append(pred_path.as_posix())
                self.targets.append(gt_path.as_posix())
            else:
                logger.fatal(f"Skipping {frame} as it does not contain GT or pred files")

        logger.info(f"Loaded {len(self.inputs)} samples from {split} split")

        # Create the transform once during initialization
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.CenterCrop(self.image_size),  # Center crop to image_size
                transforms.Normalize([0.5], [0.5])
                if normalize
                else transforms.Lambda(lambda x: x),  # Normalize to [-1, 1]
            ]
        )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        """Get the item at index idx."""
        input_path = self.inputs[idx]
        target_path = self.targets[idx]

        input_image = PILImage.open(input_path).convert("RGB")
        target_image = PILImage.open(target_path).convert("RGB")
        input_image = self.transform(input_image)
        target_image = self.transform(target_image)

        return {"gt": target_image, "pred": input_image, "pred_path": input_path, "gt_path": target_path}
