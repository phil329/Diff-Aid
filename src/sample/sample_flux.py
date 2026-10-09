import argparse
import json
import os
import re
from pathlib import Path
from collections import defaultdict

import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DataParallel
from torch.utils.data import DataLoader, DistributedSampler

from diffusers import FluxPipeline

from src.dataset.dataset import (
    PromptDatasetWithJsonFile,
    PromptDatasetWithTextFile,
    PromptDatasetWithCsvFile,
)
from src.models import MODULATOR_NAME_TO_CLASS


class FluxPipelineWithHook(FluxPipeline):
    """
    Lightweight wrapper of FluxPipeline to hook modulator outputs.
    Make sure to call `_register_modulator_hooks()` after initialization.
    Register forward hooks on modulators to save their outputs in order of calls.
    Keeping structures : records[block_idx] -> List[Tensor] (each Tensor is a detached CPU tensor, shape (B, L, 2))
    """


    def _register_modulator_hooks(self):
        """ Register forward hooks on each block's modulator (safely unwrap DDP) """
            
        # Saving every block's records in order (no longer keyed by timestep)
        self.modulator_records: Dict[int, List[torch.Tensor]] = defaultdict(list)
        self._hook_handles = []
        # self._register_modulator_hooks()
        
        print("[Hook] FluxPipelineWithHook initialized.")
        print("       Remember to call _register_modulator_hooks() to start recording.")
        
        all_blocks = []
        if hasattr(self.transformer, "transformer_blocks"):
            all_blocks += list(self.transformer.transformer_blocks)
        if hasattr(self.transformer, "single_transformer_blocks"):
            all_blocks += list(self.transformer.single_transformer_blocks)

        def make_modulator_hook(block_idx):
            def hook_fn(module, input, output):
                
                
                # print('output : ',output.shape,)
                
                # output: (B, L, 2)
                # append to the corresponding list (detach and move to CPU to avoid GPU memory growth)
                try:
                    self.modulator_records[block_idx].append(output.detach().cpu())
                    
                except RuntimeError:
                    # Processing for non-tensor outputs,try to extract tensor
                    if isinstance(output, (list, tuple)) and len(output) > 0 and torch.is_tensor(output[0]):
                        self.modulator_records[block_idx].append(output[0].detach().cpu())
                    else:
                        # Append `None` as a placeholder to avoid breaking sequence alignment
                        self.modulator_records[block_idx].append(None)
            return hook_fn

        # print('all_blocks',all_blocks)
        
        # Register hooks
        for i, block in enumerate(all_blocks):
            if hasattr(block, "modulator") and block.modulator is not None:
                h = block.modulator.register_forward_hook(make_modulator_hook(i))
                self._hook_handles.append(h)
        print(f"[Hook] Registered {len(self._hook_handles)} modulator hooks (by block index).")

    def clear_modulator_records(self):
        """ Clear previously recorded modulator outputs """
        self.modulator_records.clear()

    def remove_hooks(self):
        """ Remove all hooks (remember to use to avoid duplicate registrations/memory issues) """
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles = []

    def save_modulator_records(self, path: str):
        """Saving current records to disk (torch.save)"""
        
        # Ensure directory exists, create if necessary
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # turn defaultdict into regular dict for serialization
        # Note: There might be None placeholders in records, users can handle them as needed
        
        torch.save(dict(self.modulator_records), path)
        print(f"[Hook] Saved modulator records to {path}")

    # Optional: Clear records before each __call__ to avoid accumulation across images
    def __call__(self, *args, **kwargs):
        # If you want to start fresh recording on each call, uncomment the following line
        # self.clear_modulator_records()
        
        return super().__call__(*args, **kwargs)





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
    if args.prompts_file.endswith(".json") or args.prompts_file.endswith(".jsonl"):
        dataset = PromptDatasetWithJsonFile(args.prompts_file, prompt_key=args.prompt_key)
    elif args.prompts_file.endswith(".csv"):
        dataset = PromptDatasetWithCsvFile(args.prompts_file, prompt_key=args.prompt_key)
    else:
        dataset = PromptDatasetWithTextFile(args.prompts_file)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                            num_workers=args.num_workers, pin_memory=True)

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    
    # Load pipeline
    if args.store_alpha_betas:
        pipe = FluxPipelineWithHook.from_pretrained(
            args.pretrained_model_name_or_path,
            torch_dtype=torch.bfloat16,
            use_safetensors=True
        ).to(device)
    else:
        pipe = FluxPipeline.from_pretrained(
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
        ClassConfigs['use_lightweight'] = args.modulator_use_lightweight

    # Load modulators
    if args.modulator_model_path:
        num_transformer_blocks = len(pipe.transformer.transformer_blocks)
        shared_ckpt_path = os.path.join(args.modulator_model_path, "modulator_shared.pt")
        if os.path.exists(shared_ckpt_path):
            # Shared mode: load one weight file and attach it to all blocks
            shared_modulator = ModulatorClass(**ClassConfigs).to(device=device, dtype=torch.bfloat16)
            shared_modulator.load_state_dict(torch.load(shared_ckpt_path, map_location="cpu"))
            shared_modulator.eval()
            for i in range(args.transformer_block_num):
                if i < num_transformer_blocks:
                    pipe.transformer.transformer_blocks[i].modulator = shared_modulator
                else:
                    pipe.transformer.single_transformer_blocks[i - num_transformer_blocks].modulator = shared_modulator
            if rank == 0:
                print("Shared modulator loaded.")
        else:
            # Independent mode: each block has its own weight file
            modulator_list = [
                ModulatorClass(**ClassConfigs).to(device=device, dtype=torch.bfloat16)
                for _ in range(args.transformer_block_num)
            ]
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
        pipe.load_lora_weights(args.lora_model_path)
        pipe.fuse_lora(lora_scale=1.5)
        if rank == 0:
            print(f"Lora weights {args.lora_model_path} loaded.")

    if args.store_alpha_betas:
        print("[Info] store_alpha_betas is enabled.")
        pipe._register_modulator_hooks()
    
        
    # Inference loop
    meta_data = []
    for idx, batch in enumerate(dataloader):
        prompt = batch["prompt"]
        global_index = batch["index"].item()
        prompt = prompt[0] if isinstance(prompt, list) or isinstance(prompt, tuple) else prompt
        # gen_idx = idx + rank * len(dataloader)
        # generator = torch.Generator(device=device).manual_seed(args.seed + gen_idx)
        generator = torch.Generator(device=device).manual_seed(args.seed)
        
        # if 'filename' in batch:
        #     filename = batch['filename'][0]
        #     save_path = output_dir / filename
        # else:
        
        sanitized = re.sub(r'[\/\\=:"*?<>|$`!&]', '_', prompt)
        sanitized = re.sub(r'[\n\r\t]', ' ', sanitized)
        save_path = output_dir / f"{global_index}_{sanitized[:64]}.png"

        if save_path.exists():
            meta_data.append({"image": str(save_path.name), "prompt": prompt, "inference_time": 0.0})
            continue

        try:
            
            # # load timestep-mean modulator records if needed
            # modulator_records_path = (output_dir.parent) / 'alpha_betas_block10' / f"{global_index}_{sanitized[:64]}.pt"
            # if not modulator_records_path.exists():
            #     print(f"[Rank {rank}] Modulator records not found for {save_path.name}, expected at {modulator_records_path}. Skipping loading mean records.")
            #     modulated_alphas_betas = None
            # else:
            #     modulated_alphas_betas = torch.load(modulator_records_path, map_location="cpu")
            #     # moving loaded records to the same device as the model
            #     # print(f"[Rank {rank}] Loaded modulator records from {modulator_records_path} for {save_path.name}.")
            
            
            
            if args.lora_model_path is not None:
                prompt = args.trigger_word + prompt
            
            start_time = time.time()
            image = pipe(
                prompt,
                height=args.image_size,
                width=args.image_size,
                num_inference_steps=args.total_sampling_steps,
                max_sequence_length=512,
                # modulated_alphas_betas=modulated_alphas_betas,
                generator=generator
            ).images[0]
            end_time = time.time()
            image.save(save_path)
            meta_data.append({"image": str(save_path.name), "prompt": prompt, "inference_time": (end_time - start_time)})
            print(f"[Rank {rank}] Saved {save_path.name}")
            
            # saving modulator records if needed
            if args.store_alpha_betas:
                modulator_records_path = (output_dir.parent) / 'alpha_betas' / f"{global_index}_{sanitized[:64]}.pt"
                pipe.save_modulator_records(modulator_records_path)
                pipe.clear_modulator_records()
            
            # Interim save
            if (idx + 1) % args.save_interval == 0:
                rank_json_path = output_dir / f"meta_data_rank{rank}.json"
                with open(rank_json_path, "w") as f:
                    json.dump(meta_data, f, indent=2)
                print(f"[Rank {rank}] Interim JSON saved at step {idx + 1}")
            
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
    parser.add_argument("--trigger_word", type=str, default=None)
    parser.add_argument("--text_embedding_dim", type=int, default=3072)
    parser.add_argument("--transformer_block_num", type=int, default=57)
    parser.add_argument("--modulator_name",type=str,default="ModulatorMLP")
    parser.add_argument("--modulator_mlp_hidden", type=int, default=768)
    parser.add_argument("--modulator_gated_mode",type=str,default="token-wise",help="gated mode: 'token-wise' or 'element-wise'")
    parser.add_argument("--modulator_use_lightweight",action="store_true",help="use lightweight version of modulator with fewer layers and lower dimensions")
    parser.add_argument("--prompts_file", type=str, default="./data/prompts_test.txt")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--output_dir", type=str, default="./output_flux")
    parser.add_argument("--output_json", type=str, default="output_flux.json")
    parser.add_argument("--store_alpha_betas", action="store_true", help="enable store alpha_betas")
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total_sampling_steps", type=int, default=28)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    
    assert args.batch_size == 1, "Currently only batch_size=1 is supported."
    
    if args.store_alpha_betas and args.modulator_model_path is None:
        print('args.modulator_model_path can not be None when --store_alpha_betas is set. Exiting.')
        exit(1)

    main(args)
