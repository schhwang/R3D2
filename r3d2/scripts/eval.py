import tyro
from diffusers import DiffusionPipeline
from torchvision import transforms

from r3d2.utils.device_utils import get_device
from PIL import Image as PILImage
from pathlib import Path


def main(model_path: str, image_path: Path, output_path: Path = Path("output.png")) -> None:
    assert Path(model_path).exists(), f"Model path {model_path} does not exist"
    assert Path(image_path).exists(), f"Image path {image_path} does not exist"

    pipeline = DiffusionPipeline.from_pretrained(model_path, custom_pipeline=model_path)
    pipeline.to(get_device())

    image = PILImage.open(image_path).convert("RGB")
    # FIXME: Pipeline not casting the input to the right device automatically
    tensor = transforms.ToTensor()(image).to(get_device())
    # tensor = transforms.CenterCrop((1080, 1920))(tensor)

    output = pipeline(tensor)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.images[0].save(output_path)
    print(f"Image saved to {output_path}")


if __name__ == "__main__":
    tyro.cli(main)
