
from typing import List, Optional, Union
import argparse
import json
import os
from pathlib import Path
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from PIL.ImageOps import exif_transpose

from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast
from transformers import CLIPTextModel, T5EncoderModel

import diffusers
from diffusers import AutoencoderKL

# ---------- helpers (import_model_class logic) ----------
def import_model_class_from_model_name_or_path(pretrained_model_name_or_path: str, revision: Optional[str], subfolder: str = "text_encoder"):
    cfg = PretrainedConfig.from_pretrained(pretrained_model_name_or_path, subfolder=subfolder, revision=revision)
    model_class = cfg.architectures[0]
    if model_class == "CLIPTextModel":
        return CLIPTextModel
    elif model_class == "T5EncoderModel":
        return T5EncoderModel
    else:
        raise ValueError(f"Unsupported text encoder architecture: {model_class}")

# ---------- Dataset ----------
class JsonImagePromptDataset(Dataset):
    def __init__(
        self,
        json_path: Union[str, Path],
        image_root: Optional[Union[str, Path]] = None,
        image_key: str = "image",
        prompt_key: str = "prompt",
        resolution: int = 512,
        center_crop: bool = False,
        random_flip: bool = False,
    ):
        self.json_path = Path(json_path)
        self.image_root = Path(image_root) if image_root is not None else None
        self.image_key = image_key
        self.prompt_key = prompt_key

        # load records
        if self.json_path.suffix.lower() == ".jsonl":
            records = []
            with open(self.json_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
        else:
            with open(self.json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON must be a list of dicts for .json files.")
            records = data
        if len(records) == 0:
            raise ValueError("No records found in json file.")
        self.records = records

        # transforms (match training script: resize, center/random crop, to tensor, normalize 0.5/0.5)
        tfms = []
        tfms.append(transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR))
        if center_crop:
            tfms.append(transforms.CenterCrop(resolution))
        else:
            tfms.append(transforms.RandomCrop(resolution))
        if random_flip:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        tfms.append(transforms.ToTensor())
        tfms.append(transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]))
        self.transform = transforms.Compose(tfms)

    def _resolve_image_path(self, rec):
        p = rec.get(self.image_key)
        if p is None:
            raise KeyError(f"Record missing image key '{self.image_key}': {rec}")
        p = Path(p)
        if self.image_root is not None and not p.is_absolute():
            p = self.image_root / p
        return p

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_path = self._resolve_image_path(rec)
        img = exif_transpose(Image.open(img_path).convert("RGB"))
        pixel_values = self.transform(img)  # tensor C,H,W in [-1,1]
        prompt = rec.get(self.prompt_key, "")
        return {"pixel_values": pixel_values, "prompt": prompt, "index": idx}

# ---------- text encoding helpers (mirrors your training script) ----------
def _encode_prompt_with_t5(text_encoder, tokenizer, prompt_list, max_sequence_length, device, text_input_ids=None):
    # prompt_list: list[str]
    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt_list,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids required when no tokenizer")
    prompt_embeds = text_encoder(text_input_ids.to(device))[0]  # last_hidden_state
    dtype = prompt_embeds.dtype
    prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
    _, seq_len, _ = prompt_embeds.shape
    return prompt_embeds, text_input_ids

def _encode_prompt_with_clip(text_encoder, tokenizer, prompt_list, device, text_input_ids=None):
    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt_list,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("text_input_ids required when no tokenizer")
    outputs = text_encoder(text_input_ids.to(device), output_hidden_states=False)
    # CLIP text model pooled output
    pooled = outputs.pooler_output
    dtype = pooled.dtype
    pooled = pooled.to(device=device, dtype=dtype)
    return pooled, text_input_ids

def encode_prompt_pair(text_encoders, tokenizers, prompt_list, max_sequence_length, device):
    # text_encoders: [clip_text_model, t5_encoder]
    # tokenizers: [clip_tokenizer, t5_tokenizer]
    if len(prompt_list) == 0:
        return None, None, None
    # CLIP pooled
    pooled = _encode_prompt_with_clip(text_encoders[0], tokenizers[0], prompt_list, device=device)[0]
    # T5 token embeddings
    prompt_embeds, text_input_ids = _encode_prompt_with_t5(
        text_encoders[1], tokenizers[1], prompt_list, max_sequence_length=max_sequence_length, device=device
    )
    # create text_ids placeholder (to be compatible with training script)
    # In training script they had: text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device=device, dtype=dtype)
    dtype = prompt_embeds.dtype
    text_ids = torch.zeros(prompt_embeds.shape[1], 3, device=device, dtype=dtype)
    return prompt_embeds, pooled, text_ids

# ---------- main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--json_path", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--image_key", type=str, default="image")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--output_dir", type=str, default="./cached_data")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no","fp16","bf16"])
    args = parser.parse_args()

    device = torch.device(args.device)

    # load tokenizers and encoders
    print("Loading tokenizers and text encoders...")
    tokenizer_one = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision
    )
    tokenizer_two = T5TokenizerFast.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer_2", revision=args.revision
    )

    # get classes (to support CLIP or T5 architecture detection as in your training script)
    text_encoder_cls_one = import_model_class_from_model_name_or_path(args.pretrained_model_name_or_path, args.revision)
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_2"
    )

    text_encoder_one = text_encoder_cls_one.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    text_encoder_two = text_encoder_cls_two.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision, variant=args.variant
    )

    # VAE
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant
    )

    # move to device (weights used only for inference)
    # optionally use mixed precision dtype for weights for speed/memory
    weight_dtype = torch.float32
    if args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    vae = vae.to(device, dtype=weight_dtype)
    text_encoder_one = text_encoder_one.to(device, dtype=weight_dtype)
    text_encoder_two = text_encoder_two.to(device, dtype=weight_dtype)

    # dataset + dataloader
    dataset = JsonImagePromptDataset(
        json_path=args.json_path,
        image_root=args.data_root,
        image_key=args.image_key,
        prompt_key=args.prompt_key,
        resolution=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=lambda x: x)

    latents_list = []
    # We'll accumulate prompt embeddings in lists and then concatenate
    prompt_embeds_list = []
    pooled_prompt_embeds_list = []
    text_ids_list = []
    index_map = []

    print(f"Processing {len(dataset)} records on device {device} ...")
    for batch in tqdm(dataloader, desc="Batches"):
        # batch is list of dicts
        pixel_values = torch.stack([b["pixel_values"] for b in batch], dim=0).to(device=device)
        prompts = [b["prompt"] for b in batch]
        indices = [b["index"] for b in batch]

        with torch.no_grad():
            # encode latents: deterministic mean
            enc = vae.encode(pixel_values).latent_dist
            # .mean() shape: (B, C_latent, H_lat, W_lat)
            latent_mean = enc.mean()
            # multiply by scaling_factor if present? Many pipelines use scaling_factor in decoding; keep the raw mean but
            # also include scaling for compatibility if vae has attribute scaling_factor
            scaling = getattr(vae.config, "scaling_factor", None)
            if scaling is not None:
                latent_mean = latent_mean * scaling
            latents_list.append(latent_mean.cpu())

            # encode prompts
            pe, pooled, tid = encode_prompt_pair(
                text_encoders=[text_encoder_one, text_encoder_two],
                tokenizers=[tokenizer_one, tokenizer_two],
                prompt_list=prompts,
                max_sequence_length=args.max_sequence_length,
                device=device,
            )
            # pe: [B, seq_len, dim_t5], pooled: [B, dim_clip], tid: [seq_len,3] (same for the batch)
            prompt_embeds_list.append(pe.cpu())
            pooled_prompt_embeds_list.append(pooled.cpu())
            text_ids_list.append(tid.cpu())
            index_map.extend(indices)

    # concatenate
    latents = torch.cat(latents_list, dim=0)
    prompt_embeds = torch.cat(prompt_embeds_list, dim=0)
    pooled_prompt_embeds = torch.cat(pooled_prompt_embeds_list, dim=0)
    # text_ids shape: all same (seq_len, 3) but we keep one per example to match training data shape
    # In training they had text_ids = torch.zeros(prompt_embeds.shape[1], 3).to(device)
    # We'll expand text_ids per example:
    seq_len = prompt_embeds.shape[1]
    # create text_ids_full: (N, seq_len, 3) filled with zeros (dtype from prompt_embeds)
    text_ids_full = torch.zeros((prompt_embeds.shape[0], seq_len, 3), dtype=prompt_embeds.dtype)

    # ensure output dir
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # save latents and prompt embeddings
    print("Saving tensors...")
    torch.save(latents, outdir / "latents.pt")
    torch.save(
        {
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "text_ids": text_ids_full,
        },
        outdir / "prompt_embeddings.pt",
    )

    # save index mapping (original records in order)
    with open(outdir / "index.json", "w", encoding="utf-8") as f:
        json.dump({"order": index_map}, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved: {outdir / 'latents.pt'}  and {outdir / 'prompt_embeddings.pt'} and {outdir / 'index.json'}")

if __name__ == "__main__":
    main()
