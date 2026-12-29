"""Chat with an ETCounts model about a video.

    python inference.py --model-path /path/to/checkpoint --video /path/to/video.mp4
"""
import argparse

import numpy as np
import torch
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from transformers import AutoTokenizer

from etcounts import ETCountsModel

IMAGE_SIZE = 448
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GENERATION_CONFIG = dict(do_sample=False, max_new_tokens=1024, num_beams=1)


def load_video(video_path, num_frames):
    """Sample frames uniformly. Returns a (num_frames, 3, 448, 448) tensor."""
    video = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    last_frame = len(video) - 1
    segment = last_frame / num_frames
    indices = [int(segment / 2 + np.round(segment * i)) for i in range(num_frames)]

    transform = T.Compose([T.ToTensor(), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])
    frames = []
    for index in indices:
        image = Image.fromarray(video[index].asnumpy()).convert("RGB")
        frames.append(transform(image.resize((IMAGE_SIZE, IMAGE_SIZE))))
    return torch.stack(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True, help="Checkpoint folder or Hugging Face model id.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--num-frames", type=int, default=128, help="Must be a multiple of 4.")
    args = parser.parse_args()
    if args.num_frames <= 0 or args.num_frames % 4:
        parser.error("--num-frames must be a positive multiple of 4")

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = ETCountsModel.from_pretrained(args.model_path).half().to(torch.bfloat16).cuda().eval()

    pixel_values = load_video(args.video, args.num_frames).to(torch.bfloat16).to(model.device)
    video_prefix = "".join(f"Frame{i + 1}: <image>\n" for i in range(args.num_frames))
    num_patches_list = [1] * args.num_frames

    print("Ask about the video. Type 'reset' to start over or 'exit' to quit.")
    history = None
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() == "exit":
            break
        if prompt.lower() == "reset":
            history = None
            continue
        if not prompt:
            continue
        # The frame placeholders belong to the first turn only.
        question = video_prefix + prompt if history is None else prompt
        response, history = model.chat(
            tokenizer, pixel_values, question, dict(GENERATION_CONFIG),
            num_patches_list=num_patches_list, history=history, return_history=True)
        print(f"Model: {response}")
        print(f"(residual gate: {model.last_gate:.4f})")


if __name__ == "__main__":
    main()
