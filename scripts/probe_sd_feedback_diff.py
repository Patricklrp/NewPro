from pathlib import Path
import sys

import torch
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1]))

from degf_utils.sd_feedback_scoring import (
    load_sd_pipeline_for_feedback,
    prepare_sd_feedback_context,
    score_prompts_with_sd_context,
)


IMAGE_PATH = Path("/home/ciram25-liurp/dataset/coco/val2014/COCO_val2014_000000525376.jpg")
PROMPTS = [
    "a photo of car",
    "a photo of trunk",
    "a photo of luggage",
    "a photo of suitcase",
    "a photo of backpack",
    "a photo of elephant",
]
MODELS = [
    ("sd1.5", "/home/ciram25-liurp/models/stable-diffusion-v1-5"),
    ("sd2.1", "/home/ciram25-liurp/models/stable-diffusion-2-1-base"),
]


def unet_checksum(pipe) -> float:
    first_param = next(pipe.unet.parameters()).detach().float().flatten()[:4096]
    return float(first_param.sum().cpu())


def main() -> None:
    image = Image.open(IMAGE_PATH).convert("RGB")
    for name, path in MODELS:
        pipe = load_sd_pipeline_for_feedback(model_path=path, device="cuda")
        print(f"MODEL {name} path={path}")
        print(f"  tokenizer={pipe.tokenizer.__class__.__name__} max_len={pipe.tokenizer.model_max_length}")
        print(f"  text_hidden={getattr(pipe.text_encoder.config, 'hidden_size', 'NA')}")
        print(f"  unet_cross_attention_dim={getattr(pipe.unet.config, 'cross_attention_dim', 'NA')}")
        print(f"  scheduler={pipe.scheduler.__class__.__name__}")
        print(f"  unet_checksum={unet_checksum(pipe):.6f}")

        context = prepare_sd_feedback_context(pipe, image, noise_timestep=800, seed=1234)
        rows = score_prompts_with_sd_context(pipe, context, PROMPTS, unet_batch_size=0)
        by_prompt = {row["prompt"]: row for row in rows}
        for prompt in PROMPTS:
            row = by_prompt[prompt]
            print(f"  {prompt}: mse={row['mse']:.8f} score={row['score']:.8f}")
        del pipe
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
