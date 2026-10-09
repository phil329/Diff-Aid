#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "diffusers @ git+https://github.com/huggingface/diffusers.git",
#     "torch>=2.0.0",
#     "accelerate>=0.31.0",
#     "transformers>=4.41.2",
#     "ftfy",
#     "tensorboard",
#     "Jinja2",
#     "peft>=0.11.1",
#     "sentencepiece",
# ]
# ///

from typing import Callable, Optional, List, Any, Union
import argparse
import copy
import itertools
import logging
import math
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
sys.path.append("..")

import json
import random
import shutil
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from huggingface_hub.utils import insecure_hashlib
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import crop
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, PretrainedConfig, T5TokenizerFast

import diffusers
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _collate_lora_metadata,
    _set_state_dict_into_text_encoder,
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from diffusers.utils import (
    check_min_version,
    convert_unet_state_dict_to_peft,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.torch_utils import is_compiled_module


from src.dataset import PromptDataset, DPODataset, collate_fn_dpo_dataset
from src.models import MODULATOR_NAME_TO_CLASS

from src.hpsv2.reward_fn import get_hpsv2_fn_eval

from src.utils.image_utils import save_reconstructed_grid
from src.utils.training_utils import compute_grad_norm


if is_wandb_available():
    import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.35.0.dev0")

logger = get_logger(__name__)


def load_flux_text_encoders(args):
    
    # import correct text encoder classes
    def import_model_class_from_model_name_or_path(
        pretrained_model_name_or_path: str, revision: str, subfolder: str = "text_encoder"
    ):
        text_encoder_config = PretrainedConfig.from_pretrained(
            pretrained_model_name_or_path, subfolder=subfolder, revision=revision
        )
        model_class = text_encoder_config.architectures[0]
        if model_class == "CLIPTextModel":
            from transformers import CLIPTextModel

            return CLIPTextModel
        elif model_class == "T5EncoderModel":
            from transformers import T5EncoderModel

            return T5EncoderModel
        else:
            raise ValueError(f"{model_class} is not supported.")

        # import correct text encoder classes
    text_encoder_cls_one = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision
    )
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_2"
    )

    
    text_encoder_one = text_encoder_cls_one.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    text_encoder_two = text_encoder_cls_two.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision, variant=args.variant
    )
    return text_encoder_one, text_encoder_two


def log_validation(
    pipeline,
    args,
    accelerator,
    step,
    torch_dtype,
    is_final_validation=False,
):
    logger.info(
        f"Running validation... \n Generating {args.num_validation_images} images with prompt:"
        f" {args.validation_prompt}."
    )
    pipeline = pipeline.to(accelerator.device, dtype=torch_dtype)
    pipeline.set_progress_bar_config(disable=True)

    images = []
    for idx,prompt in enumerate(args.validation_prompt):
        # run inference
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
        autocast_ctx = torch.autocast(accelerator.device.type) if not is_final_validation else nullcontext()
        
        
        # pre-calculate  prompt embeds, pooled prompt embeds, text ids because t5 does not support autocast
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
                prompt, prompt_2=prompt
            )
        
        
        for _ in range(args.num_validation_images):
            with autocast_ctx:
                image = pipeline(
                    prompt_embeds=prompt_embeds, 
                    pooled_prompt_embeds=pooled_prompt_embeds, 
                    generator=generator,
                ).images[0]
                images.append(image)

    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, step, dataformats="NHWC")
        if tracker.name == "wandb":
            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {args.validation_prompt[i//args.num_validation_images]}") for i, image in enumerate(images)
                    ]
                },
                step=step,
            )
    
        # save images to output_dir
        if args.output_dir is not None:
            valid_outdir = Path(args.output_dir) / "validation_images"
            valid_outdir.mkdir(parents=True, exist_ok=True)
            
            for i, image in enumerate(images):
                image.save(valid_outdir / f"{args.validation_prompt[i//args.num_validation_images][:64]}_{step:06d}_{i%args.num_validation_images}.png")

    # del pipeline
    # free_memory()

    return images


def log_evaluation(
    pipeline,
    args,
    accelerator,
    step,
    torch_dtype,
    is_final_validation=False,
):
    logger.info("Running evaluation...")
    
    pipeline = pipeline.to(accelerator.device, dtype=torch_dtype)
    pipeline.set_progress_bar_config(disable=True)
    
    hpsv2_score_fn = get_hpsv2_fn_eval(
        model_name='ViT-H-14',
        pretrained="./pretrained_models/HPSv2/HPS_v2_compressed.pt",
        precision=args.mixed_precision,
        device=accelerator.device
    )
    
    with open(args.evaluation_prompt_file,'r') as f:
        data = json.load(f)
        
    all_scores = []
    
    for idx, item in enumerate(data):
        prompt = item['prompt']
        # run inference
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed is not None else None
        autocast_ctx = torch.autocast(accelerator.device.type)
        
        
        # pre-calculate  prompt embeds, pooled prompt embeds, text ids because t5 does not support autocast
        with torch.no_grad():
            prompt_embeds, pooled_prompt_embeds, text_ids = pipeline.encode_prompt(
                prompt, prompt_2=prompt
            )
        
        with autocast_ctx:
            image = pipeline(
                prompt_embeds=prompt_embeds, 
                pooled_prompt_embeds=pooled_prompt_embeds, 
                generator=generator,
            ).images[0]
        
            hpsv2_score = hpsv2_score_fn(image,prompt)
        
        all_scores.append(hpsv2_score)
        
        item['hpsv2_score'] = hpsv2_score
        
        # print('hpsv2 score : ',idx,hpsv2_score)
    
    all_scores = np.array(all_scores)
    mean_score = float(all_scores.mean())
    std_score  = float(all_scores.std())
    
    final_result = {
        "mean_score" : mean_score,
        "std_score" : std_score,
        "data" : data
    }
    
    
    # save results to output_dir
    if args.output_dir is not None:
        valid_outdir = Path(args.output_dir) / "evaluation_hpsv2_results"
        valid_outdir.mkdir(parents=True, exist_ok=True)
        
        with open(valid_outdir / f"hpsv2_results_step{step:06d}.json", "w") as f:
            json.dump(final_result, f, indent=2)

    for tracker in accelerator.trackers:
        phase_name = "evaluation"
        if tracker.name == "tensorboard":
            tracker.writer.add_scalar(f"{phase_name}/hpsv2_mean", mean_score, 0)
            tracker.writer.add_scalar(f"{phase_name}/hpsv2_std", std_score, 0)
        if tracker.name == "wandb":
            tracker.log(
                {
                    f"{phase_name}/hpsv2_mean": mean_score,
                    f"{phase_name}/hpsv2_std": std_score,
                },
                step=step,
            )
    
    # del pipeline
    # free_memory()
    del hpsv2_score_fn
    

    return final_result



def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument("--pretrained_model_name_or_path",type=str,default=None,required=True,help="Path to pretrained model or model identifier from huggingface.co/models.",)
    parser.add_argument("--revision",type=str,default=None,required=False,help="Revision of pretrained model identifier from huggingface.co/models.",)
    parser.add_argument("--variant",type=str,default=None,help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",)
    
    parser.add_argument("--json_path",type=str,required=True,help="Training dataset path, json format")
    parser.add_argument("--data_root",type=str,default=None,help="data root for image, default is None")
    parser.add_argument("--prompt_embeds_path",type=str,default=None,help="Pre-calculated prompt embeddings path, default is None")
    
    
    # parameters for modulator
    parser.add_argument("--modulator_name",type=str,default="ModulatorMLP",help="modulator name: 'ModulatorMLP', 'ModulatorMLP_sigmoid', 'ModulatorTransformer', 'Modulator_Alpha', 'Modulator_AlphaGated', 'Modulator_GatedTanh'")
    parser.add_argument("--modulator_dropout_prob", type=float, default=0.0, help="probability of dropout modulators blocks during training")
    parser.add_argument("--text_embedding_dim",type=int,default=3072,help='hidden_dim of prompt embeds')
    parser.add_argument("--transformer_block_num",type=int,default=57,help='number of transformer blocks')
    parser.add_argument("--modulator_mlp_hidden",type=int,default=768,help='modulator mlp header hidden dim')
    parser.add_argument("--modulator_num_layers",type=int,default=2,help='number of modulator backbone layers')
    parser.add_argument("--modulator_num_heads",type=int,default=4,help='number of modulator backbone num_heads')
    parser.add_argument("--modulator_lambda_reg",type=float,default=0.1,help='lambda regularization')
    parser.add_argument("--modulator_gated_mode",type=str,default="token-wise",help="gated mode: 'token-wise' or 'element-wise'")
    parser.add_argument("--modulator_use_lightweight",action="store_true",help="use lightweight version of modulator with fewer layers and lower dimensions")
    
    # DPO parameters
    parser.add_argument("--dpo_beta",type=float,default=0.1,help="The beta hyperparameter for DPO loss.",)
    parser.add_argument("--dpo_loss_weight",type=float,default=1.0,help="Weight for the DPO preference loss component.",)
    
    
    parser.add_argument("--max_sequence_length",type=int,default=512,help="Maximum sequence length to use with with the T5 text encoder",)
    parser.add_argument("--validation_prompt",type=str,nargs='+',default=None,help="A prompt that is used during validation to verify that the model is learning.",)
    parser.add_argument("--num_validation_images",type=int,default=2,help="Number of images that should be generated during validation with `validation_prompt`.",)
    parser.add_argument("--validation_steps",type=int,default=50,help=("Run dreambooth validation every X steps."),)
    
    parser.add_argument("--evaluation_prompt_file",type=str,default=None,help="comput hpsv2 score according to this file")
    parser.add_argument("--evaluation_steps",type=int,default=500,help=("Run evaluation every X steps."),)
    
    
    
    # Lora parameters
    parser.add_argument("--rank",type=int,default=4,help=("The dimension of the LoRA update matrices."),)
    parser.add_argument("--lora_alpha",type=int,default=4,help="LoRA alpha to be used for additional scaling.",)
    parser.add_argument("--lora_dropout", type=float, default=0.0, help="Dropout probability for LoRA layers")
    
    # parameters for dataloader
    parser.add_argument("--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader.")
    parser.add_argument("--dataloader_num_workers", type=int, default=0, help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.")
    parser.add_argument("--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images.")
    parser.add_argument("--resolution",type=int,default=512,help=("The resolution for input images, all the images in the train/validation dataset will be resized to this resolution"),)
    parser.add_argument("--center_crop",default=False,action="store_true",help=("Whether to center crop the input images to the resolution. If not set, the images will be randomly cropped. The images will be resized to the resolution first before cropping."),)
    parser.add_argument("--random_flip",action="store_true",help="whether to randomly flip images horizontally",)
    
    # parameters for training,saving,logging
    parser.add_argument("--seed", type=int, default=42, help="A seed for reproducible training.")
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps",type=int,default=None,help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",)
    parser.add_argument("--gradient_accumulation_steps",type=int,default=1,help="Number of updates steps to accumulate before performing a backward/update pass.",)
    parser.add_argument("--gradient_checkpointing",action="store_true",help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",)
    
    
    # parameters for logging
    parser.add_argument("--output_dir",type=str,default="expout/flux_train_lora",help="The output directory where the model predictions and checkpoints will be written.",)
    parser.add_argument("--logging_dir", type=str, default="logs", help="[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***.")
    parser.add_argument("--logging_project_name", type=str, default="run_test", help="Experiment project name for wandb")
    parser.add_argument("--logging_experiment_name", type=str, default="run_test", help="Experiment run name for wandb")
    parser.add_argument("--checkpointing_steps",type=int,default=500,help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),)
    parser.add_argument("--checkpoints_total_limit",type=int,default=None,help=("Max number of checkpoints to store."),)
    parser.add_argument("--resume_from_checkpoint",type=str,default=None,help=(
        "Whether training should be resumed from a previous checkpoint. Use a path saved by"
        ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'),)

    # parameters for learning rate
    parser.add_argument("--learning_rate",type=float,default=1e-4,help="Initial learning rate (after the potential warmup period) to use.",)
    parser.add_argument("--guidance_scale",type=float,default=3.5,help="the FLUX.1 dev variant is a guidance distilled model",)
    parser.add_argument("--scale_lr", action="store_true", default=False, help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.")
    parser.add_argument("--lr_scheduler", type=str, default="constant", help='The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]')
    parser.add_argument("--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler.")
    parser.add_argument("--lr_num_cycles", type=int, default=1, help="Number of hard resets of the lr in cosine_with_restarts scheduler.")
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument("--weighting_scheme", type=str, default="none", choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"], help='We default to the "none" weighting scheme for uniform sampling and uniform loss')
    
    parser.add_argument("--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme.")
    parser.add_argument("--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme.")
    parser.add_argument("--mode_scale", type=float, default=1.29, help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.")
    
    # parameters for optimizer
    parser.add_argument("--optimizer", type=str, default="AdamW", help='The optimizer type to use. Choose between ["AdamW", "prodigy"]')
    parser.add_argument("--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam and Prodigy optimizers.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam and Prodigy optimizers.")
    parser.add_argument("--prodigy_beta3", type=float, default=None, help="coefficients for computing the Prodigy stepsize using running averages. If set to None, uses the value of square root of beta2. Ignored if optimizer is adamW")
    parser.add_argument("--prodigy_decouple", type=bool, default=True, help="Use AdamW style decoupled weight decay")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-04, help="Weight decay to use for unet params")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer and Prodigy optimizers.")
    parser.add_argument("--prodigy_use_bias_correction", type=bool, default=True, help="Turn on Adam's bias correction. True by default. Ignored if optimizer is adamW")
    parser.add_argument("--prodigy_safeguard_warmup", type=bool, default=True, help="Remove lr from the denominator of D estimate to avoid issues during warm-up stage. True by default. Ignored if optimizer is adamW")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    
    
    # parameters for LoRA
    parser.add_argument("--lora_layers", type=str, default=None, help='The transformer modules to apply LoRA training on. Please specify the layers in a comma separated. E.g. - "to_k,to_q,to_v,to_out.0" will result in lora training of attention layers only')
    
    
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument("--hub_model_id", type=str, default=None, help="The name of the repository to keep in sync with the local `output_dir`.")
    parser.add_argument("--report_to", type=str, default="wandb", help='The integration to report the results and logs to. Supported platforms are `"tensorboard"` (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.')
    
    
    # parameters for training precision
    parser.add_argument("--allow_tf32", action="store_true", help="Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"], help="Whether to use mixed precision. ")
    parser.add_argument("--upcast_before_saving", action="store_true", default=False, help="Whether to upcast the trained transformer layers to float32 before saving (at the end of training). Defaults to precision dtype used for training to save memory")
    parser.add_argument("--prior_generation_precision", type=str, default=None, choices=["no", "fp32", "fp16", "bf16"], help="Choose prior generation precision between fp32, fp16 and bf16 (bfloat16). ")
    
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")


    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()


    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    

    return args



def main(args):
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `hf auth login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    # append logging_experiment_name to output_dir
    args.output_dir = os.path.join(args.output_dir, args.logging_experiment_name)
    
    if isinstance(args.validation_prompt,str):
        args.validation_prompt = [args.validation_prompt]
        
    # save args into output_dir
    os.makedirs(args.output_dir, exist_ok=True)
    if args.local_rank in [-1, 0]:
        with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
            json.dump(vars(args), f, indent=4)
            
        current_script = Path(__file__).resolve()  # Absolute path of the current script
        dest_script = Path(args.output_dir, current_script.name)  # Save under the same filename in output_dir
        shutil.copy(current_script, dest_script)
    
    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            

    # Load scheduler and models
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)
    
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    ref_model = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer", revision=args.revision, variant=args.variant
    )
    
    transformer = FluxTransformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="transformer", revision=args.revision, variant=args.variant
    )
    
    # We only train the additional modulator layers
    transformer.requires_grad_(False)
    ref_model.requires_grad_(False)
    vae.requires_grad_(False)
    
    
    
    # IMPORTANCE : Using different mudulator class according to args
    ModulatorClass = MODULATOR_NAME_TO_CLASS.get(args.modulator_name, None)
    ClassConfigs = {
        "embed_dim": args.text_embedding_dim,
        "mlp_hidden_dim": args.modulator_mlp_hidden,
        "gated_mode": args.modulator_gated_mode,
        "backbone_layers": args.modulator_num_layers,
        "num_heads": args.modulator_num_heads,
        "dropout_prob": args.modulator_dropout_prob,
        "use_lightweight": args.modulator_use_lightweight,
    }

    modulator_list = [
        ModulatorClass(**ClassConfigs)
        for _ in range(args.transformer_block_num)
    ]
    
    for modulator in modulator_list:
        modulator.requires_grad_(True)
    
    
    for i in range(len(modulator_list)):
        if i<len(transformer.transformer_blocks):
            transformer.transformer_blocks[i].modulator = modulator_list[i]
        else:
            transformer.single_transformer_blocks[i-len(transformer.transformer_blocks)].modulator = modulator_list[i]
    

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    # In some researches, it is observed that keeping the vae in full precision yields more stable training.
    # Using fp16 or bf16 for the vae might cause unexpected issues.
    
    vae.to(accelerator.device, dtype=weight_dtype)
    ref_model.to(accelerator.device, dtype=weight_dtype)
    transformer.to(accelerator.device, dtype=weight_dtype)
    
    # Enable gradient checkpointing
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()


    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            
            for model in models:
                if isinstance(model, type(unwrap_model(transformer))):
                    # accelerator.save(model.state_dict(), output_dir)
                    raw_model = unwrap_model(model)  # unwrap DDP
                    for i in range(len(modulator_list)):
                        if i<len(raw_model.transformer_blocks):
                            modulator = raw_model.transformer_blocks[i].modulator
                        else:
                            modulator = raw_model.single_transformer_blocks[i-len(raw_model.transformer_blocks)].modulator
                        
                        accelerator.save(
                            modulator.state_dict(), 
                            os.path.join(output_dir, f"modulator_{i:02d}.pt")
                        )
                    # accelerator.save(model.state_dict(), os.path.join(output_dir, "modulator.pt"))
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")

                weights.pop()
            

    def load_model_hook(models, input_dir):
        while len(models) > 0:
            model = models.pop()
            unwrapped_transformer = unwrap_model(transformer)
            
            if isinstance(model, type(unwrapped_transformer)):
                for i in range(len(modulator_list)):
                    if i<len(unwrapped_transformer.transformer_blocks):
                        modulator = unwrapped_transformer.transformer_blocks[i].modulator
                    else:
                        modulator = unwrapped_transformer.single_transformer_blocks[i-len(unwrapped_transformer.transformer_blocks)].modulator
                    
                    modulator_path = os.path.join(input_dir, f"modulator_{i:02d}.pt")
                    
                    if os.path.exists(modulator_path):
                        state_dict = torch.load(modulator_path, map_location='cpu')
                        modulator.load_state_dict(state_dict,strict=True)
                    else:
                        print(f"[Warning] Modulator checkpoint not found: {modulator_path}")
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")
                    
        # Make sure the trainable params are in float32. This is again needed since the base models
        # are in `weight_dtype`. More details:
        # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
        if args.mixed_precision == "fp16":
            # only upcast trainable parameters (Modulator) into fp32
            cast_training_params([unwrapped_transformer])

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        # only upcast trainable parameters (Modulator) into fp32
        cast_training_params([transformer], dtype=torch.float32)
    
    # Optimization parameters
    transformer_modulator_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    params_to_optimize = [{"params": transformer_modulator_parameters, "lr": args.learning_rate}]


    # Optimizer creation
    if not (args.optimizer.lower() == "prodigy" or args.optimizer.lower() == "adamw"):
        logger.warning(
            f"Unsupported choice of optimizer: {args.optimizer}.Supported optimizers include [adamW, prodigy]."
            "Defaulting to adamW"
        )
        args.optimizer = "adamw"

    if args.use_8bit_adam and not args.optimizer.lower() == "adamw":
        logger.warning(
            f"use_8bit_adam is ignored when optimizer is not set to 'AdamW'. Optimizer was "
            f"set to {args.optimizer.lower()}"
        )

    if args.optimizer.lower() == "adamw":
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError:
                raise ImportError(
                    "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
                )

            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )

    if args.optimizer.lower() == "prodigy":
        try:
            import prodigyopt
        except ImportError:
            raise ImportError("To use Prodigy, please install the prodigyopt library: `pip install prodigyopt`")

        optimizer_class = prodigyopt.Prodigy

        if args.learning_rate <= 0.1:
            logger.warning(
                "Learning rate is too low. When using prodigy, it's generally better to set learning rate around 1.0"
            )

        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )

    # Dataset and DataLoaders creation:
    train_dataset = DPODataset(
        json_path=args.json_path,
        image_root=args.data_root,
        prompt_embeds_path=args.prompt_embeds_path,
        size=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
    )
    

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn_dpo_dataset,
        num_workers=args.dataloader_num_workers,
    )


    vae_config_shift_factor = vae.config.shift_factor
    vae_config_scaling_factor = vae.config.scaling_factor
    vae_config_block_out_channels = vae.config.block_out_channels

    # Scheduler and math around the number of training steps.
    # Check the PR https://github.com/huggingface/diffusers/pull/8312 for detailed explanation.
    num_warmup_steps_for_scheduler = args.lr_warmup_steps * accelerator.num_processes
    if args.max_train_steps is None:
        len_train_dataloader_after_sharding = math.ceil(len(train_dataloader) / accelerator.num_processes)
        num_update_steps_per_epoch = math.ceil(len_train_dataloader_after_sharding / args.gradient_accumulation_steps)
        num_training_steps_for_scheduler = (
            args.num_train_epochs * accelerator.num_processes * num_update_steps_per_epoch
        )
    else:
        num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps_for_scheduler,
        num_training_steps=num_training_steps_for_scheduler,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    # transformer,vae, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
    #         transformer,vae, optimizer, train_dataloader, lr_scheduler
    #     )
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            transformer, optimizer, train_dataloader, lr_scheduler
        )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        if num_training_steps_for_scheduler != args.max_train_steps:
            logger.warning(
                f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                f"This inconsistency may result in the learning rate scheduler not functioning properly."
            )
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.logging_project_name,  # W&B project name
            config={"wandb": {"name": args.logging_experiment_name}, **vars(args)}
        )

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    for epoch in range(first_epoch, args.num_train_epochs):
        

        for step, batch in enumerate(train_dataloader):   
            
            transformer.train()
            
            # set modulators to train mode
            for mod in modulator_list:
                mod.train(True)
            
            models_to_accumulate = [transformer]

            with accelerator.accumulate(models_to_accumulate):
                # Convert images to latent space
                pixel_values_win = batch["pixel_values_win"].to(
                    device=accelerator.device, dtype=vae.dtype
                    )
                pixel_values_lose = batch["pixel_values_lose"].to(
                    device=accelerator.device, dtype=vae.dtype
                )
                
                
                model_input_win = vae.encode(pixel_values_win).latent_dist.sample()
                model_input_lose = vae.encode(pixel_values_lose).latent_dist.sample()
            
                # Scale latents
                
                model_input_win = (model_input_win - vae_config_shift_factor) * vae_config_scaling_factor
                model_input_win = model_input_win.to(dtype=weight_dtype)
                
                model_input_lose = (model_input_lose - vae_config_shift_factor) * vae_config_scaling_factor
                model_input_lose = model_input_lose.to(dtype=weight_dtype)
                

                vae_scale_factor = 2 ** (len(vae_config_block_out_channels) - 1)

                latent_image_ids = FluxPipeline._prepare_latent_image_ids(
                    model_input_win.shape[0],
                    model_input_win.shape[2] // 2,
                    model_input_win.shape[3] // 2,
                    accelerator.device,
                    weight_dtype,
                )
                # Sample noise that we'll add to the latents
                noise = torch.randn_like(model_input_win)
                bsz = model_input_win.shape[0]

                # Sample a random timestep for each image
                # for weighting schemes where we sample timesteps non-uniformly
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                
                # print('u.shape : ',u.shape,' u.range : ',max(u),min(u))
                
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(device=model_input_win.device)

                # Add noise according to flow matching.
                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=model_input_win.ndim, dtype=model_input_win.dtype)
                
                
                noisy_model_input_win = (1.0 - sigmas) * model_input_win + sigmas * noise
                noisy_model_input_lose = (1.0 - sigmas) * model_input_lose + sigmas * noise
                
                # pack latents for FLUX
                packed_noisy_model_input_win = FluxPipeline._pack_latents(
                    noisy_model_input_win,
                    batch_size=model_input_win.shape[0],
                    num_channels_latents=model_input_win.shape[1],
                    height=model_input_win.shape[2],
                    width=model_input_win.shape[3],
                )
                
                packed_noisy_model_input_lose = FluxPipeline._pack_latents(
                    noisy_model_input_lose,
                    batch_size=model_input_lose.shape[0],
                    num_channels_latents=model_input_lose.shape[1],
                    height=model_input_lose.shape[2],
                    width=model_input_lose.shape[3],
                )
                

                # handle guidance
                if unwrap_model(transformer).config.guidance_embeds:
                    guidance = torch.tensor([args.guidance_scale], device=accelerator.device)
                    guidance = guidance.expand(model_input_win.shape[0])
                else:
                    guidance = None

                # Predict the noise residual
                # prompts = batch["prompts"]
                
                prompt_embeds = batch["prompt_embeds"].to(device=accelerator.device, dtype=weight_dtype)
                pooled_prompt_embeds = batch["pooled_prompt_embeds"].to(device=accelerator.device, dtype=weight_dtype)
                
                text_ids = batch["text_ids"].to(device=accelerator.device, dtype=weight_dtype)[0]
                # Passing `txt_ids` 3d torch.Tensor is deprecated.Please remove the batch dimension and pass it as a 2d torch Tensor
                
                # Predict for preferred
                model_pred_win = transformer(
                    hidden_states=packed_noisy_model_input_win,
                    # YiYi notes: divide it by 1000 for now because we scale it by 1000 in the transformer model (we should not keep it but I want to keep the inputs same for the model for testing)
                    timestep=timesteps / 1000.0,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]
                model_pred_win = FluxPipeline._unpack_latents(
                    model_pred_win,
                    height=model_input_win.shape[2] * vae_scale_factor,
                    width=model_input_win.shape[3] * vae_scale_factor,
                    vae_scale_factor=vae_scale_factor,
                )
                
                # Predict for less_preferred
                model_pred_lose = transformer(
                    hidden_states=packed_noisy_model_input_lose,
                    # YiYi notes: divide it by 1000 for now because we scale it by 1000 in the transformer model (we should not keep it but I want to keep the inputs same for the model for testing)
                    timestep=timesteps / 1000.0,
                    guidance=guidance,
                    pooled_projections=pooled_prompt_embeds,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=latent_image_ids,
                    return_dict=False,
                )[0]
                model_pred_lose = FluxPipeline._unpack_latents(
                    model_pred_lose,
                    height=model_input_lose.shape[2] * vae_scale_factor,
                    width=model_input_lose.shape[3] * vae_scale_factor,
                    vae_scale_factor=vae_scale_factor,
                )
                

                # these weighting schemes use a uniform timestep sampling
                # and instead post-weight the loss
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)

                # flow matching loss
                target_win = noise - model_input_win
                target_lose = noise - model_input_lose
                
                
                
                # compute diffusion loss
                df_loss_win_raw = (weighting.float() * (model_pred_win.float() - target_win.float()) ** 2).reshape(target_win.shape[0], -1).mean(dim=1)
                df_loss_lose_raw = (weighting.float() * (model_pred_lose.float() - target_lose.float()) ** 2).reshape(target_lose.shape[0], -1).mean(dim=1)
                
                model_diff = df_loss_win_raw - df_loss_lose_raw
                
                df_loss_win = df_loss_win_raw.mean()
                df_loss_lose = df_loss_lose_raw.mean()
                
                df_loss = 0.5 * (df_loss_win + df_loss_lose)
                
                with torch.no_grad():
                    # Predict for preferred
                    ref_model_pred_win = ref_model(
                        hidden_states=packed_noisy_model_input_win,
                        # YiYi notes: divide it by 1000 for now because we scale it by 1000 in the transformer model (we should not keep it but I want to keep the inputs same for the model for testing)
                        timestep=timesteps / 1000.0,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                    ref_model_pred_win = FluxPipeline._unpack_latents(
                        ref_model_pred_win,
                        height=model_input_win.shape[2] * vae_scale_factor,
                        width=model_input_win.shape[3] * vae_scale_factor,
                        vae_scale_factor=vae_scale_factor,
                    )
                
                    # Predict for less_preferred
                    ref_model_pred_lose = ref_model(
                        hidden_states=packed_noisy_model_input_lose,
                        # YiYi notes: divide it by 1000 for now because we scale it by 1000 in the transformer model (we should not keep it but I want to keep the inputs same for the model for testing)
                        timestep=timesteps / 1000.0,
                        guidance=guidance,
                        pooled_projections=pooled_prompt_embeds,
                        encoder_hidden_states=prompt_embeds,
                        txt_ids=text_ids,
                        img_ids=latent_image_ids,
                        return_dict=False,
                    )[0]
                    ref_model_pred_lose = FluxPipeline._unpack_latents(
                        ref_model_pred_lose,
                        height=model_input_lose.shape[2] * vae_scale_factor,
                        width=model_input_lose.shape[3] * vae_scale_factor,
                        vae_scale_factor=vae_scale_factor,
                    )
                    
                    # compute diffusion loss
                    ref_df_loss_win_raw = (weighting.float() * (ref_model_pred_win.float() - target_win.float()) ** 2).reshape(target_win.shape[0], -1).mean(dim=1)
                    ref_df_loss_lose_raw = (weighting.float() * (ref_model_pred_lose.float() - target_lose.float()) ** 2).reshape(target_lose.shape[0], -1).mean(dim=1)
                    
                    ref_df_loss_win = ref_df_loss_win_raw.mean()
                    ref_df_loss_lose = ref_df_loss_lose_raw.mean()
                    
                    ref_df_loss = 0.5 * (ref_df_loss_win + ref_df_loss_lose)
                    
                    ref_model_diff = ref_df_loss_win_raw - ref_df_loss_lose_raw
                    
                # DPO loss
                inside_term = -0.5 * args.dpo_beta * (model_diff - ref_model_diff)
                implicit_acc = (inside_term > 0).sum().float() / inside_term.size(0)
                dpo_loss = -1.0 * torch.nn.functional.logsigmoid(inside_term).mean()
                
                if args.modulator_lambda_reg > 0.0:
                    
                    # ===============================
                    # Modulator anti-collapse Loss
                    # ===============================
                    reg_loss = 0.0
                    for mod in modulator_list:
                        # shape: (B, L)
                        alpha = mod.cached_alpha
                        beta = mod.cached_beta

                        # encourage alpha ~ 0.0, beta ~ 0.0
                        reg_loss += ((alpha - 0.0)**2 + (beta - 0.0)**2).mean()

                    # optionally normalize
                    reg_loss = reg_loss / len(modulator_list)

                    loss = df_loss + \
                        args.dpo_loss_weight * dpo_loss + \
                        args.modulator_lambda_reg * reg_loss
                else:
                    loss = df_loss + \
                        args.dpo_loss_weight * dpo_loss
                # loss = 0.5*(df_loss_win + df_loss_lose) + args.dpo_loss_weight * dpo_loss
                
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    params_to_clip = (
                        transformer_modulator_parameters
                        # transformer.parameters()
                        #itertools.chain(transformer.parameters(), text_encoder_one.parameters())
                    )
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                    
                    if global_step % 50 == 0:
                        param_norms = [p.grad.data.norm(2).item() for p in params_to_clip if p.grad is not None]
                        mean_param_norm = sum(param_norms)/len(param_norms) if len(param_norms)>0 else 0.0
                        accelerator.log({"grad_norm": mean_param_norm}, step=global_step)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1


                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")
            
            logs = {
                "loss": loss.detach().item(), 
                "df_loss" : df_loss.detach().item(),
                "ref_df_loss" : ref_df_loss.detach().item(),
                "implicit_acc" : implicit_acc.detach().item(),
                "dpo_loss": dpo_loss.detach().item(), 
                "lr": lr_scheduler.get_last_lr()[0]
                }
            if args.modulator_lambda_reg > 0.0:
                logs['reg_loss'] = reg_loss.detach().item()
            
            
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break
            
            if accelerator.sync_gradients and accelerator.is_main_process:
                if args.validation_prompt is not None and (global_step % args.validation_steps == 0 or global_step==1):
                    
                    transformer.eval()
                        
                    # create pipeline
                    
                    text_encoder_one, text_encoder_two = load_flux_text_encoders(args)
                    text_encoder_one.to(weight_dtype)
                    text_encoder_two.to(weight_dtype)
                    
                    pipeline = FluxPipeline.from_pretrained(
                        args.pretrained_model_name_or_path,
                        vae=vae,
                        text_encoder=unwrap_model(text_encoder_one),
                        text_encoder_2=unwrap_model(text_encoder_two),
                        transformer=unwrap_model(transformer),
                        revision=args.revision,
                        variant=args.variant,
                        torch_dtype=weight_dtype,
                    )
                    images = log_validation(
                        pipeline=pipeline,
                        args=args,
                        accelerator=accelerator,
                        step=global_step,
                        torch_dtype=weight_dtype,
                    )
                    
                    # if args.evaluation_prompt_file is not None and (global_step % args.evaluation_steps == 0 or global_step==1):
                    #     results = log_evaluation(
                    #         pipeline=pipeline,
                    #         args=args,
                    #         accelerator=accelerator,
                    #         step=global_step,
                    #         torch_dtype=weight_dtype,
                    #     )
                    

                    del text_encoder_one, text_encoder_two
                    free_memory()

                    images = None
                    del pipeline
                    
                

    # Save the lora layers
    accelerator.wait_for_everyone()
    
    # I delete the final validation.
    
    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)