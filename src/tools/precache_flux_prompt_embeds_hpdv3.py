
import os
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
import torch.multiprocessing as mp


# Suppress warnings from CLIP model

from diffusers.utils import logging
logging.set_verbosity_error()

# from transformers import logging as tf_logging
# tf_logging.set_verbosity_warning()
# import warnings
# warnings.filterwarnings("ignore")
# import logging
# logging.getLogger().setLevel(logging.ERROR)


def process_prompt(pipeline,prompt,path1,path2,device_id,args):
    
    outdir = Path(args.data_root) / args.output_dirname
    
    filename_prefix1 = Path(path1).stem
    filename_prefix2 = Path(path2).stem
    filename1 = outdir / f"{filename_prefix1}.pt"
    filename2 = outdir / f"{filename_prefix2}.pt"
    if filename1.exists() and filename2.exists():
        # print(f"[GPU {device_id}] {filename_prefix1} and {filename_prefix2} exist, skipping")
        return
    
    
    print(f"processing prompt {prompt[:128]}")
    
    prompt_embeds,pooled_prompt_embeds,text_ids = pipeline.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        max_sequence_length=args.max_sequence_length
    )
    
    save_tensor = {
        "prompt_embeds": prompt_embeds.detach().cpu(),
        "pooled_prompt_embeds": pooled_prompt_embeds.detach().cpu(),
        "text_ids": text_ids.detach().cpu(),
    }
    
    if not filename1.exists():
        torch.save(save_tensor,filename1)
    
    if not filename2.exists():
        torch.save(save_tensor,filename2)
        
    
# GPU worker process
def gpu_worker(device_id,task_queue,args):
    print(f"[GPU {device_id}] Worker started")
    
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
    pipeline.to(f"cuda:{device_id}", dtype=weight_dtype)
    
    while True:
        item = task_queue.get()
        if item is None:
            # End signal
            break
        prompt,path1,path2 = item
        
        process_prompt(pipeline,prompt,path1,path2,device_id,args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--json_name", type=str, default="all.json")
    parser.add_argument("--output_dirname", type=str, default="prompt_embeds")
    parser.add_argument("--prompt_key", type=str, default="prompt")
    parser.add_argument("--filename_key1", type=str, default="path1")
    parser.add_argument("--filename_key2", type=str, default="path2")
    
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no","fp16","bf16"])
    args = parser.parse_args()
    
    mp.set_start_method("spawn")
    
    os.makedirs(os.path.join(args.data_root, args.output_dirname), exist_ok=True)
    
    # Load dataset
    with open(os.path.join(args.data_root, args.json_name), "r") as f:
        data = json.load(f)
    
    num_gpus = torch.cuda.device_count()
    print(f"Detected {num_gpus} GPUs.")
    
    # Create task queue
    task_queue = mp.Queue()
    
    # Start GPU workers
    processes = []
    for i in range(num_gpus):
        p = mp.Process(target=gpu_worker, args=(i, task_queue, args))
        p.start()
        processes.append(p)
        
    # Enqueue tasks, workers will pick them up
    total_tasks = len(data)
    for item in data:
        prompt = item[args.prompt_key]
        path1 = item[args.filename_key1]
        path2 = item[args.filename_key2]
        task_queue.put((prompt,path1,path2))
        
    # Send end signals
    for _ in range(num_gpus):
        task_queue.put(None)
        
    # Wait for all workers to finish
    for p in processes:
        p.join()
        
    print("All prompt embeddings saved.")
    
    
    
    
    

