import argparse
import time

import torch
from diffusers import AutoencoderTiny, AutoPipelineForImage2Image
from diffusers.utils import USE_PEFT_BACKEND
from r3d2.utils.sfast import optimize_pipe
from r3d2.modules.pipelines.r3d2_pipeline import R3D2Pipeline

COMPILE_IMG_SIZE = (540, 960)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument(
        "--compile-type",
        type=str,
        default="sfast",
        choices=["sfast", "torch", "none"],
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="default",
        choices=["max-autotune", "default", "reduce-overhead", "max-autotune-no-cudagraphs"],
    )
    parser.add_argument("--no-r3d2", action="store_true")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to an exported R3D2 pipeline (required unless --no-r3d2).",
    )
    parser.add_argument("--tiny-vae", action="store_true")
    parser.add_argument("--no-use-skip", action="store_true")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--bs-multiplier", type=int, default=1)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    image_size, bs = COMPILE_IMG_SIZE, 2
    # synthetic test image (benchmark only needs correctly-shaped input)
    images = torch.rand(bs, 3, *image_size, device=device, dtype=torch.float16)

    # make pipe
    if args.no_r3d2:
        pipe = AutoPipelineForImage2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16,
            variant="fp16",
            safety_checker=None,
            requires_safety_checker=False,
            # tiny_vae=True,
        )
        if args.tiny_vae:
            pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float16)
    else:
        assert args.model_path is not None, "Provide --model-path to an exported R3D2 pipeline, or pass --no-r3d2."
        pipe = R3D2Pipeline.from_pretrained(
            args.model_path,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
        )
    pipe.to(device)
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)

    # time without compilation
    prompt_embeds = pipe.encode_prompt("", device, 1, False)[0]

    def genit(pipe, image, output_type="pil"):
        kwargs = {
            "image": image,
            "output_type": output_type,
            "return_dict": False,
        }
        if args.no_r3d2:
            kwargs["prompt_embeds"] = prompt_embeds.repeat(image.shape[0], 1, 1)
            kwargs["num_inference_steps"] = 1
            kwargs["strength"] = 1.0
        return pipe(**kwargs)[0]

    tm0 = time.time()
    genit(pipe, images)
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"Time without compilation: {time.time() - tm0:.2f} seconds")

    if args.quantize:

        def quantize_unet(m):
            assert USE_PEFT_BACKEND
            m = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            return m

        pipe.unet = quantize_unet(pipe.unet)

    if args.compile_type == "sfast":
        pipe = optimize_pipe(pipe)
        genit(pipe, images)
    elif args.compile_type == "torch":
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        pipe.unet = torch.compile(pipe.unet, mode=args.compile_mode)
        pipe.vae = torch.compile(pipe.vae, mode=args.compile_mode)
        genit(pipe, images)

    if args.plot:
        import matplotlib.pyplot as plt

        preds = genit(pipe, images)  # nchw
        # side by side concat images
        combined = torch.cat([images[0], preds[0]], dim=-1)
        plt.imshow(combined.cpu().permute(1, 2, 0).numpy())
        plt.savefig("pred.png")

    # image_sizes = [(256, 256), (512, 512), (768, 768), (1024, 1024), (1080, 1920)]
    # batch_sizes = [128, 32, 8, 4, 2]
    image_sizes = [(1080, 1920)]
    batch_sizes = [2]

    for image_size, bs in zip(image_sizes, batch_sizes):
        bs = bs * args.bs_multiplier
        images = torch.rand(bs, 3, *image_size, device=device, dtype=torch.float16)

        print(f"Running warmup for image size {image_size}, bs={bs}...", end="\r")
        tm0 = time.time()
        for i in range(args.warmup):
            genit(pipe, images)

        fps = []
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"Running inference for image size {image_size}, bs={bs}...", end="\r")
        tm0 = time.time()
        for i in range(args.iters):
            tm1 = time.time()
            out = genit(pipe, images)
            fps = 1 / (time.time() - tm1) * bs
            print(f"Running FPS({i:3d}): {fps:.3f}", end="\r")
        if device == "cuda":
            torch.cuda.synchronize()
        avg_fps = bs * args.iters / (time.time() - tm0)
        print(f"Average FPS for image size {image_size}, bs={bs}: {avg_fps:.3f}")
        out[0].save(f"pred_{image_size}_{bs}.png")

if __name__ == "__main__":
    main()
