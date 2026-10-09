from typing import Any, Callable, List, Optional, Union
import argparse
import json
import os
import re
from pathlib import Path
from collections import defaultdict

from PIL import Image
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader, DistributedSampler

from diffusers.utils import load_image
from controlnet_aux import CannyDetector
from image_gen_aux import DepthPreprocessor


from diffusers import FluxControlPipeline

from src.models import MODULATOR_NAME_TO_CLASS


class EditingDataset(Dataset):
    ''' A simple dataset to prepare the prompts from a json/jsonl file to generate images on multiple GPUs.'''
    def __init__(self, 
                 json_path: Union[str, Path], 
                ):
        self.json_path = Path(json_path)
        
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
        # return len(self.records)
        return 500
    
    def __getitem__(self, index):
        rec = self.records[index]
        original_prompt = rec.get("source_prompt", "")
        editing_instruction = rec.get("editing_instruction", "")
        edited_prompt = rec.get("target_prompt", "")
        image = rec.get("image", "")
        
        
        return {
            'source_prompt': original_prompt,
            'editing_instruction': editing_instruction,
            'target_prompt': edited_prompt,
            'image': image,
        }
    


def distributed_setup():
    is_dist = ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)
    if is_dist:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
        
        # Initialize process group first (without explicit rank/world_size to use env vars)
        dist.init_process_group(backend="nccl", init_method="env://")
        
        # Then set the device after process group is initialized
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        
        # Verify rank and world_size
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        
        return True, rank, local_rank, world_size, device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 0, 1, device


def main(args):
    
    is_dist, rank, local_rank, world_size, device = distributed_setup()

    if rank == 0:
        print(f"Arguments: {args}")

    # Dataset
    dataset = EditingDataset(args.prompts_file)
        

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                            num_workers=args.num_workers, pin_memory=True)

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    control_dir = Path(output_dir).parent / 'control'
    control_dir.mkdir(parents=True, exist_ok=True)


    pipe = FluxControlPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=torch.bfloat16,
        use_safetensors=True
    ).to(device)
    
    # IMPORTANCE : Using different mudulator class according to args
    ModulatorClass = MODULATOR_NAME_TO_CLASS.get(args.modulator_name, None)
    ClassConfigs = {
        "embed_dim": args.text_embedding_dim,
        "mlp_hidden_dim": args.modulator_mlp_hidden,
    }
    if args.modulator_name in ['Modulator_AlphaGated', 'Modulator_GatedTanh']:
        ClassConfigs['gated_mode'] = args.modulator_gated_mode

    # Load modulators
    if args.modulator_model_path:
        modulator_list = [
            ModulatorClass(**ClassConfigs).to(device=device, dtype=torch.bfloat16)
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
        if rank == 0:
            print("Modulator models loaded.")
            
    # turn the dropout prob into eval()
    pipe.transformer.eval()
    
    
    if args.lora_model_path:
        # load attention processors
        pipe.load_lora_weights(args.lora_model_path,adapter_name="control")
        pipe.set_adapters("control", 0.85)
        if rank == 0:
            print(f"Lora weights {args.lora_model_path} loaded.")
    
    if 'canny' in args.lora_model_path.lower():
        processor = CannyDetector()
    else:
        processor = DepthPreprocessor.from_pretrained("LiheYoung/depth-anything-large-hf")

    print('processor load success!')
    
    
    # Inference loop
    meta_data = []
    for idx, batch in enumerate(dataloader):
        # print('batch : ', batch)
        prompt = batch["source_prompt"][0]
        filename = batch["image"][0]
        
        save_path = output_dir / filename
        if save_path.exists():
            continue
        
        editbench_image_dir = os.environ.get("EDITBENCH_IMAGE_DIR", "./data/EditBench/sampled_images")
        control_image = load_image(os.path.join(editbench_image_dir, filename))
        
        if 'canny' in args.lora_model_path.lower():
            control_image = processor(
                control_image, low_threshold=50, high_threshold=200, detect_resolution=1024, image_resolution=1024
            )
            guidance_scale = 30.0
            num_inference_steps = 50
        else:
            control_image = processor(control_image)[0].convert("RGB")
            guidance_scale = 10.0
            num_inference_steps = 30
            
        
        control_image.save(control_dir / filename)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        
        

        try:
            image = pipe(
                prompt=prompt,
                control_image=control_image,
                height=1024,
                width=1024,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator
            ).images[0]
            image.save(save_path)
            meta_data.append({"image": str(save_path.name), "prompt": prompt})
            print(f"[Rank {rank}] Saved {save_path.name}")
            
        except Exception as e:
            print(f"[Rank {rank}] Error: {e}")

    # Gather metadata
    all_meta_data = [None] * world_size
    dist.all_gather_object(all_meta_data, meta_data)
    if rank == 0:
        meta_data_results = [item for rank_meta in all_meta_data if rank_meta for item in rank_meta]
        with open(args.output_json, "w") as f:
            json.dump(meta_data_results, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--modulator_model_path", type=str, default=None)
    parser.add_argument("--lora_model_path", type=str, default=None)
    parser.add_argument("--text_embedding_dim", type=int, default=3072)
    parser.add_argument("--transformer_block_num", type=int, default=57)
    parser.add_argument("--modulator_name",type=str,default="ModulatorMLP")
    parser.add_argument("--modulator_mlp_hidden", type=int, default=2048)
    parser.add_argument("--modulator_gated_mode",type=str,default="token-wise",help="gated mode: 'token-wise' or 'element-wise'")
    parser.add_argument("--prompts_file", type=str, default="./data/prompts_test.txt")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--output_dir", type=str, default="./output_flux")
    parser.add_argument("--output_json", type=str, default="output_flux.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total_sampling_steps", type=int, default=28)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    
    assert args.batch_size == 1, "Currently only batch_size=1 is supported."

    main(args)
