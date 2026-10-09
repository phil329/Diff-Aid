

import argparse
import json
from pathlib import Path
from tqdm.auto import tqdm
import torch

from transformers import (
    CLIPTokenizer,
    T5TokenizerFast,
    CLIPTextModel,
    T5EncoderModel,
    PretrainedConfig,
)

from diffusers import FluxPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./cached_prompts")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--filename_key", type=str, default="filename")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no","fp16","bf16"])
    args = parser.parse_args()

    device = torch.device(args.device)
    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        
    # Load flux pipeline
    text_encoder = T5EncoderModel.from_pretrained(
        args.pretrained_model_name_or_path, 
        subfolder="text_encoder_2")
    
    pipeline = FluxPipeline.from_pretrained(
        args.pretrained_model_name_or_path,  
        text_encoder_2=text_encoder, 
        transformer=None, 
        vae=None, 
    )
    pipeline.to(device, dtype=weight_dtype)

    # Load dataset
    print("Loading prompts...")
    json_path = Path(args.json_path)
    if json_path.suffix == ".jsonl":
        records = [json.loads(l) for l in open(json_path, "r", encoding="utf-8") if l.strip()]
    else:
        records = json.load(open(json_path, "r", encoding="utf-8"))
    print(f"Loaded {len(records)} records.")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Batch process
    print("Encoding and saving prompt embeddings...")
    for i in tqdm(range(0, len(records))):
        
        prompt = records[i][args.prompt_key]
        filename = records[i][args.filename_key]
        
        prompt_embeds,pooled_prompt_embeds,text_ids = pipeline.encode_prompt(
            prompt=prompt,
            prompt_2=None,
            max_sequence_length=args.max_sequence_length
        )
        
        torch.save(
            {
                "prompt_embeds": prompt_embeds.detach().cpu(),
                "pooled_prompt_embeds": pooled_prompt_embeds.detach().cpu(),
                "text_ids": text_ids.detach().cpu(),
            },
            outdir / f"{filename[:-4]}.pt"
        )
    print(f"All prompt embeddings saved to {outdir}")


if __name__ == "__main__":
    main()
