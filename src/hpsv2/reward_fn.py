# copied from https://github.com/Ji4chenLi/t2v-turbo/blob/main/reward_fn/reward_fn.py

from typing import List
import os

import torch
from PIL import Image

from .src.open_clip import create_model_and_transforms, get_tokenizer

def get_hpsv2_fn_eval(
    model_name="ViT-H-14",
    pretrained='./pretrained_models/HPSv2/HPS_v2_compressed.pt',
    precision="amp",
    device=None,
):
    precision = "amp" if precision == "no" else precision
    assert precision in ["bf16", "fp16", "amp", "fp32"]

    model, _, preprocess_val = create_model_and_transforms(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=False,
        force_quick_gelu=False,
        force_custom_text=False,
        force_patch_dropout=False,
        force_image_size=None,
        pretrained_image=False,
        image_mean=None,
        image_std=None,
        light_augmentation=True,
        aug_cfg={},
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False,
    )
    tokenizer = get_tokenizer("ViT-H-14")
    model.eval()
    model.requires_grad_(False)

    # gets vae decode as input
    def score_fn(
        image_pil: Image, text_inputs: str, return_logits=False
    ):
        image_tensor = preprocess_val(image_pil).unsqueeze(0).to(device)
        texts = tokenizer(text_inputs).to(device)
        
        with torch.no_grad():
            outputs = model(image_tensor, texts)
            image_features, text_features = outputs["image_features"], outputs["text_features"]
            logits_per_image = outputs["logit_scale"] * image_features @ text_features.T   # [B, B]
        
        hps_score = torch.diagonal(logits_per_image).item()

        return hps_score

    return score_fn
    


def get_hpsv2_fn(
    model_name="ViT-H-14",
    pretrained='./pretrained_models/HPSv2/HPS_v2_compressed.pt',
    precision="amp",
    ):
    precision = "amp" if precision == "no" else precision
    assert precision in ["bf16", "fp16", "amp", "fp32"]

    model, _, preprocess_val = create_model_and_transforms(
        model_name,
        pretrained,
        precision=precision,
        device="cpu",
        jit=False,
        force_quick_gelu=False,
        force_custom_text=False,
        force_patch_dropout=False,
        force_image_size=None,
        pretrained_image=False,
        image_mean=None,
        image_std=None,
        light_augmentation=True,
        aug_cfg={},
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False,
    )
    tokenizer = get_tokenizer("ViT-H-14")
    model.eval()
    model.requires_grad_(False)

    # gets vae decode as input
    def score_fn(
        image_inputs: torch.Tensor, text_inputs: List[str], return_logits=False
    ):
        # Process pixels and multicrop
        model.to(image_inputs.device)
        for t in preprocess_val.transforms[2:]:
            image_inputs = torch.stack([t(img) for img in image_inputs])

        if isinstance(text_inputs[0], str):
            text_inputs = tokenizer(text_inputs).to(image_inputs.device)

        # embed
        image_features = model.encode_image(image_inputs, normalize=True)

        with torch.no_grad():
            text_features = model.encode_text(text_inputs, normalize=True)
            repeat_times = image_features.shape[0] // text_features.shape[0]
            text_features = text_features.repeat(repeat_times, 1)

        hps_score = (image_features * text_features).sum(-1)
        if return_logits:
            hps_score = hps_score * model.logit_scale.exp()
        return hps_score

    return score_fn

