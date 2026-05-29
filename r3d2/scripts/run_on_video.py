"""Run r3d2 on each frame of a video, and save the output as a video.
Uses FFmpeg directly for video processing via subprocess rather than requiring cv2 or av libraries."""

import argparse
import os
import sys
import subprocess
import tempfile
import torch
from PIL import Image
from tqdm import tqdm
import re

from r3d2.utils.get_pipeline import get_pipeline


def check_ffmpeg_installed():
    """Check if FFmpeg is installed and available in the system path."""
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


def get_video_info(video_path):
    """Get video information using FFmpeg."""
    cmd = ["ffmpeg", "-i", video_path, "-hide_banner"]

    result = subprocess.run(cmd, capture_output=True, text=True)
    error_output = result.stderr

    # Extract resolution
    resolution_match = re.search(r"Stream.*Video.* (\d+)x(\d+)", error_output)
    if resolution_match:
        width = int(resolution_match.group(1))
        height = int(resolution_match.group(2))
    else:
        raise ValueError("Could not determine video resolution")

    # Extract fps
    fps_match = re.search(r"(\d+(?:\.\d+)?) fps", error_output)
    if fps_match:
        fps = float(fps_match.group(1))
    else:
        # Try alternative pattern
        fps_match = re.search(r"(\d+)/(\d+) fps", error_output)
        if fps_match:
            fps = float(int(fps_match.group(1)) / int(fps_match.group(2)))
        else:
            # Default fallback
            fps = 30.0
            print("Warning: Could not determine video FPS, using 30.0 as default")

    # Try to get duration and calculate frames
    duration_match = re.search(r"Duration: (\d+):(\d+):(\d+)\.(\d+)", error_output)
    if duration_match:
        hours = int(duration_match.group(1))
        minutes = int(duration_match.group(2))
        seconds = int(duration_match.group(3))
        milliseconds = int(duration_match.group(4))
        total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 100
        estimated_frames = int(total_seconds * fps)
    else:
        estimated_frames = 0
        print("Warning: Could not determine video duration")

    return width, height, fps, estimated_frames


def extract_frames(video_path, output_dir, max_frames=None, skip_every_n_frames=1):
    """Extract frames from video using FFmpeg."""
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    # Extract frames
    cmd = [
        "ffmpeg",
        "-i",
        video_path,
        "-vsync",
        "0",
        "-q:v",
        "2",  # High quality JPEG
        f"{output_dir}/frame_%06d.jpg",
    ]

    subprocess.run(cmd, check=True)

    # Return sorted list of frame paths
    frames = sorted([os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.startswith("frame_")])
    return frames


def create_video_from_frames(input_dir, output_path, fps, width, height):
    """Create a video from a directory of frames using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-framerate",
        str(fps),
        "-pattern_type",
        "glob",
        "-i",
        f"{input_dir}/processed_*.jpg",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-crf",
        "23",  # Medium quality
        "-r",
        str(fps),
        "-s",
        f"{width}x{height}",
        "-y",  # Overwrite output file if it exists
        output_path,
    ]

    subprocess.run(cmd, check=True)


def main(
    model_path: str,
    video_path: str = "input.mp4",
    output_path: str = "output.mp4",
    from_lora: bool = False,
    max_frames: int = None,
    skip_every_n_frames: int = 1,
):
    # Check if FFmpeg is installed
    if not check_ffmpeg_installed():
        print("Error: FFmpeg is not installed or not in the system path", file=sys.stderr)
        print("Please install FFmpeg before running this script")
        return

    # Load the pipeline
    pipeline = get_pipeline(model_path, from_lora=from_lora)

    # Move pipeline to available device (CUDA, MPS, or CPU)
    device = get_device()
    pipeline = pipeline.to(device)  # , dtype=torch.float16)
    print(f"Using device: {device}")

    # Create output directory if needed
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    try:
        # Get video information
        width, height, fps, estimated_total_frames = get_video_info(video_path)
        # width, height, fps = 1920, 1280, 15.0

        # Ensure dimensions are multiples of 8
        width = (width // 8) * 8
        height = (height // 8) * 8

        # Create temporary directories
        with tempfile.TemporaryDirectory() as temp_input_dir, tempfile.TemporaryDirectory() as temp_output_dir:
            # Extract frames from video
            frame_paths = extract_frames(video_path, temp_input_dir, max_frames, skip_every_n_frames)

            # Filter frames according to skip_every_n_frames
            if skip_every_n_frames > 1:
                frame_paths = [frame_paths[i] for i in range(0, len(frame_paths), skip_every_n_frames)]

            # Limit to max_frames if specified
            if max_frames is not None and max_frames > 0:
                frame_paths = frame_paths[:max_frames]

            frames_to_process = len(frame_paths)
            print(f"Processing {frames_to_process} frames from {video_path}...")
            print(f"Video properties: {width}x{height}, {fps} FPS")

            # Process each frame
            with tqdm(total=frames_to_process, desc="Processing frames") as progress_bar:
                for i, frame_path in enumerate(frame_paths):
                    # Load frame as PIL Image
                    pil_image = Image.open(frame_path).convert("RGB").resize((width, height))

                    # Process with pipeline
                    processed_pil_image = pipeline(pil_image).images[0]

                    # Save processed frame
                    output_frame_path = os.path.join(temp_output_dir, f"processed_{i:06d}.jpg")
                    processed_pil_image.save(output_frame_path, quality=95)

                    progress_bar.update(1)

            # Create video from processed frames
            create_video_from_frames(temp_output_dir, output_path, fps, width, height)

    except Exception as e:
        print(f"Error processing video: {e}", file=sys.stderr)
        raise

    print(f"Video processing complete. Output saved to {output_path}")


def get_device():
    """Determine the appropriate device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process video frames using the R3D2 pipeline")
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to an exported R3D2 pipeline.",
    )
    parser.add_argument(
        "--from-lora",
        action="store_true",
        help="Load the pipeline from LoRA weights stored under model_path.",
    )
    parser.add_argument(
        "--video-path",
        type=str,
        default="input.mp4",
        help="Path to the input video",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="output.mp4",
        help="Path to save the output video",
    )
    parser.add_argument(
        "--max-frames", type=int, default=-1, help="Maximum number of frames to process (default: process all frames)"
    )
    parser.add_argument(
        "--skip-every-n-frames",
        type=int,
        default=1,
        help="Skip every n frames (default: 1)",
    )
    args = parser.parse_args()

    # Convert max_frames to None if it's negative
    max_frames = args.max_frames if args.max_frames > 0 else None

    main(
        model_path=args.model_path,
        video_path=args.video_path,
        output_path=args.output_path,
        from_lora=args.from_lora,
        max_frames=max_frames,
        skip_every_n_frames=args.skip_every_n_frames,
    )
