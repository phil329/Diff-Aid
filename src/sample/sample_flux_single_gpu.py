import argparse
import json
from pathlib import Path
import os

import torch
from torch.utils.data import DataLoader

from diffusers import FluxPipeline

from src.dataset.dataset import (
    PromptDatasetWithJsonFile,
    PromptDatasetWithTextFile,
    PromptDatasetWithCsvFile,
)
from src.models import ModulatorMLP


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Arguments: {args}")

    # Dataset
    if args.prompts_file.endswith(".json") or args.prompts_file.endswith(".jsonl"):
        dataset = PromptDatasetWithJsonFile(args.prompts_file, prompt_key=args.prompt_key)
    elif args.prompts_file.endswith(".csv"):
        dataset = PromptDatasetWithCsvFile(args.prompts_file, prompt_key=args.prompt_key)
    else:
        dataset = PromptDatasetWithTextFile(args.prompts_file)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pipeline
    pipe = FluxPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=torch.float16,
        use_safetensors=True
    ).to(device)

    # Load modulators
    if args.modulator_model_path:
        modulator_list = [
            ModulatorMLP(
                embed_dim=args.text_embedding_dim,
                mlp_hidden_dim=args.modulator_mlp_hidden,
            ).to(device=device, dtype=torch.float16)
            for _ in range(args.transformer_block_num)
        ]
        num_transformer_blocks = len(pipe.transformer.transformer_blocks)
        for i, modulator in enumerate(modulator_list):
            ckpt_path = os.path.join(args.modulator_model_path, f"modulator_{i:02d}.pt")
            modulator.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            modulator.eval()
            if i < num_transformer_blocks:
                pipe.transformer.transformer_blocks[i].modulator = modulator
            else:
                pipe.transformer.single_transformer_blocks[i - num_transformer_blocks].modulator = modulator
        print("Modulator models loaded.")

    # Inference loop
    meta_data = []
    for idx, prompt in enumerate(dataloader):
        prompt = prompt[0] if isinstance(prompt, (list, tuple)) else prompt
        generator = torch.Generator(device=device).manual_seed(args.seed + idx)
        save_path = output_dir / f"{idx}.png"

        if save_path.exists():
            continue

        try:
            image = pipe(
                prompt,
                height=1024,
                width=1024,
                num_inference_steps=args.total_sampling_steps,
                max_sequence_length=512,
                generator=generator
            ).images[0]
            image.save(save_path)
            meta_data.append({"image": str(save_path), "prompt": prompt})
            print(f"Saved {save_path.name}")
        except Exception as e:
            print(f"Error generating {save_path.name}: {e}")

    # Save metadata
    with open(args.output_json, "w") as f:
        json.dump(meta_data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--modulator_model_path", type=str, default=None)
    parser.add_argument("--text_embedding_dim", type=int, default=3072)
    parser.add_argument("--transformer_block_num", type=int, default=57)
    parser.add_argument("--modulator_mlp_hidden", type=int, default=768)
    parser.add_argument("--prompts_file", type=str, default="./data/prompts_test.txt")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--output_dir", type=str, default="./output_flux")
    parser.add_argument("--output_json", type=str, default="output_flux.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total_sampling_steps", type=int, default=28)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    main(args)
