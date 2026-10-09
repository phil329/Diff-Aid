from typing import Any, Callable, List, Optional, Union
import os
import json
import random
from pathlib import Path


import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop
from PIL import Image
from PIL.ImageOps import exif_transpose
import transformers


class PromptDatasetWithTextFile(Dataset):
    ''' A simple dataset to prepare the prompts from a text file to generate images on multiple GPUs.'''
    def __init__(self, file_path):
        with open(file_path, 'r') as f:
            self.prompts = [line.strip() for line in f if line.strip()]
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        
        return {
            "prompt": self.prompts[idx],
            "index": idx
        }
    

class PromptDatasetWithJsonFile(Dataset):
    ''' A simple dataset to prepare the prompts from a json/jsonl file to generate images on multiple GPUs.'''
    def __init__(self, 
                 json_path: Union[str, Path], 
                 prompt_key: str = "prompt",
                 filename_key: str = "filename",
                ):
        self.json_path = Path(json_path)
        self.prompt_key = prompt_key
        self.filename_key = filename_key
        
        # read JSON/JSONL
        self.records = self._load_records(self.json_path)
        if len(self.records) == 0:
            raise ValueError(f"No samples found in {self.json_path}")
        
    def _load_records(self, path: Path) -> List[dict]:
        if path.suffix.lower() == ".jsonl":
            records = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return records
        else:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON must be a list of dicts. For JSONL, use .jsonl extension.")
            return data
    
    def __len__(self):
        return len(self.records)
    
    def __getitem__(self, index):
        rec = self.records[index]
        prompt = rec.get(self.prompt_key, "")
        filename = rec.get(self.filename_key, None)
        
        if filename is not None:
            return {
                "prompt": prompt,
                "filename": filename,
                "index": index
            }
        else:
            return {
                "prompt": prompt,
                "index": index
            }
    
    
class PromptDatasetWithCsvFile(Dataset):
    ''' A simple dataset to prepare the prompts from a csv file to generate images on multiple GPUs.'''
    def __init__(self, 
                 csv_path: Union[str, Path], 
                 prompt_key: str = "prompt",
                 filename_key: str = "filename",
                 ):
        import pandas as pd
        
        self.csv_path = Path(csv_path)
        self.prompt_key = prompt_key
        self.filename_key = filename_key
        
        # read CSV
        self.df = pd.read_csv(self.csv_path)
        if len(self.df) == 0:
            raise ValueError(f"No samples found in {self.csv_path}")
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        prompt = self.df.iloc[index][self.prompt_key]
        
        if self.filename_key in self.df.columns:
            filename = self.df.iloc[index][self.filename_key]
            return {
                "prompt": prompt,
                "filename": filename,
                "index": index,
            }
        else:
            return {
                "prompt": prompt,
                "index": index
            }
        
    
class PromptDataset(Dataset):
    ''' A simple dataset to prepare the prompts from a list to generate images on multiple GPUs.'''
    def __init__(self, prompts: List[str]):
        self.prompts = prompts
    
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {
            "prompt": self.prompts[idx],
            "index": idx
        }

class AttributeDataset(Dataset):
    """
    A dataset to prepare the images with the prompts and specific attributes for fine-tuning the model.
    It pre-processes the images.
    """
    
    def __init__(
        self,
        json_path: Union[str, Path],
        image_root: Optional[Union[str, Path]] = None,
        prompt_embeds_path: Optional[Union[str, Path]] = None,
        size: int = 512,
        center_crop: bool = False,
        random_flip: bool = False,
        image_key: str = "image",
        prompt_key: str = "prompt",
        attribute_key: str = "attributes",
        normalize_mean: List[float] = [0.5, 0.5, 0.5],
        normalize_std: List[float] = [0.5, 0.5, 0.5],
    ):
        self.json_path = Path(json_path)
        self.image_root = Path(image_root) if image_root is not None else None
        self.size = size
        self.center_crop = center_crop
        self.random_flip = random_flip
        self.image_key = image_key
        self.prompt_key = prompt_key
        self.attribute_key = attribute_key
        self.prompt_embeds_path = Path(prompt_embeds_path) if prompt_embeds_path is not None else None
        
        # read JSON/JSONL
        self.records = self._load_records(self.json_path)
        if len(self.records) == 0:
            raise ValueError(f"No samples found in {self.json_path}")
        
        # transform
        tfms = []
        tfms.append(transforms.Resize(self.size, interpolation=transforms.InterpolationMode.BILINEAR))
        tfms.append(transforms.CenterCrop(self.size) if center_crop else transforms.RandomCrop(self.size))
        if self.random_flip:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))
        
        tfms.append(transforms.ToTensor())
        tfms.append(transforms.Normalize(mean=normalize_mean, std=normalize_std))
        self.image_transform = transforms.Compose(tfms)

    def _load_records(self, path: Path) -> List[dict]:
        if path.suffix.lower() == ".jsonl":
            records = []
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return records
        else:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON must be a list of dicts. For JSONL, use .jsonl extension.")
            return data
    
    def _resolve_image_path(self, rec: dict) -> Path:
        p = rec.get(self.image_key, None)
        if p is None:
            raise KeyError(f"Record does not contain key '{self.image_key}'. Record: {rec}")
        p = Path(p)
        if self.image_root is not None and not p.is_absolute():
            p = self.image_root / p
        return p    
        
    def __len__(self):
        return len(self.records)
    

    def __getitem__(self, index):
        rec = self.records[index]
        
        # read image and preprocess
        img_path = self._resolve_image_path(rec)
        
        img = Image.open(img_path).convert('RGB')
        pixel_values = self.image_transform(img)
        
        # prompt
        prompt = rec.get(self.prompt_key, "")
        
        # attributes
        attributes = rec.get(self.attribute_key, None)
        
        # prompt embeds have the same prefix as image file name
        if self.prompt_embeds_path is not None:
            prompt_embeds_file = self.prompt_embeds_path / (img_path.stem + ".pt")
            
            prompt_embeds = torch.load(prompt_embeds_file)
            return {
                "pixel_values": pixel_values,
                "prompts": prompt,
                "attributes": attributes,
                "prompt_embeds": prompt_embeds["prompt_embeds"],
                "pooled_prompt_embeds": prompt_embeds["pooled_prompt_embeds"],
                "text_ids": prompt_embeds["text_ids"],
            }
        else:
        
            return {
                "pixel_values": pixel_values,
                "prompts": prompt,
                "attributes": attributes,
            }



def collate_fn_attribute_dataset(examples: List[dict]):
    
    pixel_values = torch.stack([ex["pixel_values"] for ex in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    
    prompts = [ex["prompts"] for ex in examples]
    attrs = [ex["attributes"] for ex in examples]
    
    def is_number(x):
        return isinstance(x, (int, float))
    
    def can_stack_tensors(xs):
        return all(isinstance(x, torch.Tensor) for x in xs) and len(set([tuple(x.shape) for x in xs])) == 1

    if len(attrs) > 0 and all(is_number(a) for a in attrs):
        attributes = torch.tensor(attrs)
    elif len(attrs) > 0 and can_stack_tensors(attrs):
        attributes = torch.stack(attrs)
    else:
        # keep list (for type str, dict, mix-type)
        attributes = attrs
        
    if "prompt_embeds" in examples[0]:
        prompt_embeds = torch.stack([ex["prompt_embeds"].squeeze(0) for ex in examples])
        pooled_prompt_embeds = torch.stack([ex["pooled_prompt_embeds"].squeeze(0) for ex in examples])
        text_ids = torch.stack([ex["text_ids"] for ex in examples])[0]
        return {
            "pixel_values": pixel_values,
            "prompts": prompts,
            "attributes": attributes,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "text_ids": text_ids,
        }
    else:
        return {
            "pixel_values": pixel_values,
            "prompts": prompts,
            "attributes": attributes,
        }



class DPODataset(Dataset):
    """
    A dataset for DPO training:
    
    Each record must include:
        - "prompt"
        - "filename_win"
        - "filename_lose"

    This dataset loads:
        - image: win / lose
        - prompt embeds: win / lose
    """

    def __init__(
        self,
        json_path: Union[str, Path],
        image_root: Union[str, Path],
        prompt_embeds_path: str = None,
        size: int = 512,
        center_crop: bool = False,
        random_flip: bool = False,
        normalize_mean: List[float] = [0.5, 0.5, 0.5],
        normalize_std: List[float] = [0.5, 0.5, 0.5],
    ):
        self.json_path = Path(json_path)
        self.image_root = Path(image_root)
        self.prompt_embeds_root = prompt_embeds_path

        # load json list
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)

        if not isinstance(self.records, list):
            raise ValueError("JSON must be a list of records.")

        if len(self.records) == 0:
            raise ValueError(f"No valid samples found in {self.json_path}")

        # image transform
        tfms = []
        tfms.append(transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR))
        tfms.append(transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size))
        if random_flip:
            tfms.append(transforms.RandomHorizontalFlip(p=0.5))

        tfms.append(transforms.ToTensor())
        tfms.append(transforms.Normalize(mean=normalize_mean, std=normalize_std))
        self.image_transform = transforms.Compose(tfms)

    def __len__(self):
        return len(self.records)

    # --- Helpers ---
    def _load_image(self, filename: str):
        path = self.image_root / filename
        img = Image.open(path).convert("RGB")
        return self.image_transform(img)

    def _load_prompt_embed(self, filename: str):
        prefix = Path(filename).stem
        path = Path(self.prompt_embeds_root) / f"{prefix}.pt"
        embeds = torch.load(path)
        
        if 'text_ids' not in embeds:
            return (
                embeds["prompt_embeds"],
                embeds["pooled_prompt_embeds"],
                torch.zeros(1)
            )
        else:
            return (
                embeds["prompt_embeds"],
                embeds["pooled_prompt_embeds"],
                embeds["text_ids"],
            )

    # --- Main ---
    def __getitem__(self, index):
        rec = self.records[index]

        prompt = rec["prompt"]
        win_file = rec["filename_win"]
        lose_file = rec["filename_lose"]

        # load images
        pixel_values_win = self._load_image(win_file)
        pixel_values_lose = self._load_image(lose_file)
        
        if self.prompt_embeds_root is not None:

            # load prompt embeds
            (
                prompt_embeds,
                pooled_prompt_embeds,
                text_ids,
            ) = self._load_prompt_embed(win_file)

            return {
                "prompt": prompt,
                "pixel_values_win": pixel_values_win,
                "pixel_values_lose": pixel_values_lose,
                "prompt_embeds": prompt_embeds,
                "pooled_prompt_embeds": pooled_prompt_embeds,
                "text_ids": text_ids,
            }
        else:
            return {
                "prompt": prompt,
                "pixel_values_win": pixel_values_win,
                "pixel_values_lose": pixel_values_lose,
            }
            
        
def collate_fn_dpo_dataset(examples: List[dict]):

    # ----- images -----
    pixel_values_win = torch.stack([ex["pixel_values_win"] for ex in examples])
    pixel_values_lose = torch.stack([ex["pixel_values_lose"] for ex in examples])

    pixel_values_win = pixel_values_win.to(memory_format=torch.contiguous_format).float()
    pixel_values_lose = pixel_values_lose.to(memory_format=torch.contiguous_format).float()

    # ----- prompts -----
    prompts = [ex["prompt"] for ex in examples]

    # ----- prompt embeds -----
    if "prompt_embeds" in examples[0]:
        prompt_embeds = torch.stack([ex["prompt_embeds"].squeeze(0) for ex in examples])
        
        pooled_prompt_embeds = torch.stack([ex["pooled_prompt_embeds"].squeeze(0) for ex in examples])
        
        # text_ids shape typically identical across batch
        text_ids = torch.stack([ex["text_ids"] for ex in examples])
        
        return {
            "pixel_values_win": pixel_values_win,
            "pixel_values_lose": pixel_values_lose,
            "prompts": prompts,
            "prompt_embeds": prompt_embeds,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "text_ids": text_ids,
        }

    # ----- no prompt embed case -----
    return {
        "pixel_values_win": pixel_values_win,
        "pixel_values_lose": pixel_values_lose,
        "prompts": prompts,
    }


