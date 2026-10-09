# 


<div align="center">


<h1>Diff-Aid: Inference-time Adaptive Interaction Denoising for Rectified Text-to-Image Generation | NeurIPS 2026</h1>

<div>
<a href="https://github.com/phil329" target="_blank">Binglei Li</a> <sup>1,2</sup> | 
<a href="https://github.com/kobeshegu" target="_blank">Mengping Yang </a><sup>1,3,*</sup> |
<a href="https://scholar.google.com/citations?user=XprTQQ8AAAAJ&hl=en" target="_blank">Zhiyu Tan </a><sup>1,3</sup> | 
<a href="https://scholar.google.com/citations?hl=zh-CN&user=5Z11LOAAAAAJ" target="_blank">Qiang Xiang </a><sup>1</sup> | <br>
<a href="https://cs.fudan.edu.cn/3f/f9/c25909a278521/page.htm" target="_blank">Junping Zhang </a><sup>1,#</sup> |
<a href="https://ai3.fudan.edu.cn/info/1088/1694.htm" target="_blank">Hao Li </a><sup>1,2,3,,#</sup> 
</div>
<div>
    <sup></sup><sup>1</sup> Fudan University  <sup>2</sup> Shanghai Innovation Institute  <sup>3</sup> Shanghai Academy of AI for Science
</div>
<div>
    <sup>*</sup> Project Lead &nbsp;&nbsp;&nbsp; <sup>#</sup> Corresponding Authors  
</div>

<a href="https://arxiv.org/abs/2602.13585"><img src='https://img.shields.io/badge/arxiv-2602.13585-blue' alt='Paper'></a> <a href="https://huggingface.co/phil329/CodeGoat24/worldreward"><img src='https://img.shields.io/badge/NeurIPS-2026-red' alt='Conference'></a> <a href="https://huggingface.co/phil329/Diff-Aid"><img src='https://img.shields.io/badge/Huggingface-Model-yellow' alt='Benchmark'></a>


> Diff-Aid improves complex text-to-image prompt following by learning a lightweight inference-time controller that adaptively modulates text-image interactions across tokens, transformer blocks, and denoising timesteps.

<img src="assets/figures/teaser.png" alt="Diff-Aid teaser" width="95%">
</p>

## 📢 News

- **2026-09**: **Diff-Aid** accepted to NeurIPS 2026!
- **2026-06**: Our earlier work **[TexTailor](https://github.com/phil329/TexTailor)** accepted to ECCV 2026.
- **2026-02**: The **[Diff-Aid paper](https://arxiv.org/abs/2602.13585)** released on arXiv.
- **2026-01**: **[TexTailor](https://github.com/phil329/TexTailor)** released on arXiv, exploring training-free inference-time textual guidance tailoring for multimodal diffusion transformers.



## 🔎 Overview

This repository contains training and inference code for Diff-Aid on FLUX and SD3.5-style models. It includes the project training code plus a local modified `diffusers/` package, because the FLUX transformer and FLUX pipeline are modified by this project.

## 🧠 Method At A Glance

Diff-Aid attaches small modulation networks to selected diffusion transformer blocks. During denoising, these modules consume text hidden states and produce adaptive coefficients that alter the interaction strength between prompt tokens and image latents. The training code supports preference-based objectives and reward-guided variants, while sampling loads learned modulators as plug-in checkpoints.

<p align="center">
  <img src="assets/figures/framework.png" alt="Diff-Aid framework" width="92%">
</p>

## 🖼️ Qualitative Results

Diff-Aid improves prompt adherence and visual quality for challenging prompts on both FLUX and SD3.5 while keeping the pretrained backbone frozen.

<p align="center">
  <img src="assets/figures/qualitative_main.png" alt="Qualitative comparison of Diff-Aid with FLUX and SD3.5 baselines" width="95%">
</p>

## 📁 Repository Layout

```text
diffaid_repo/
  diffusers/      # local modified diffusers package used by DiffAid
  src/            # training, sampling, datasets, modulators, tools, utilities
  src/experiments # preserved LoRA, reward, DPO, SimPO, and ablation implementations
  scripts/        # train, sample, preprocessing, and evaluation command templates
  data/           # small prompt/evaluation JSON files
  docs/           # packaging notes
```

Large artifacts are intentionally excluded: checkpoints, pretrained model weights, raw image datasets, prompt embedding caches, generated images, evaluation outputs, and W&B runs.


## 🚀 Installation

Create an environment and install dependencies:

```bash
conda env create -f environment.yaml
conda activate diffaid
pip install -r requirements.txt
```

Run commands from the repository root so Python imports the bundled modified `diffusers/` package:

```bash
export PYTHONPATH="$PWD"
```

## 🗂️ Data Format

Training scripts expect JSON metadata files. For DPO-style training, the records should contain image paths, prompt text, and preference fields used by the selected dataset class in `src/dataset/dataset.py`. Prompt/evaluation examples are provided under `data/`.

Before training large datasets, precompute prompt embeddings:

```bash
bash scripts/preprocess/flux_prompt_embeds.sh
```

For SD3.5 embeddings:

```bash
bash scripts/preprocess/sd35_prompt_embeds.sh
```

Adjust `DATA_ROOT`, `JSON_NAME`, `OUTPUT_DIRNAME`, `PROMPT_KEY`, `FILENAME_KEY1`, and `FILENAME_KEY2` before running on your own data.

## 🧾 Public Scripts

The `scripts/` directory is intentionally small. Historical experiment-specific scripts were removed from the public copy.

```text
scripts/common.sh
scripts/preprocess/flux_prompt_embeds.sh
scripts/preprocess/sd35_prompt_embeds.sh
scripts/train/flux_diffaid.sh
scripts/train/sd35_diffaid.sh
scripts/sample/flux.sh
scripts/sample/sd35.sh
scripts/eval/evaluate_outputs.sh
```

All scripts read common settings from environment variables and forward extra command-line arguments to the underlying Python entry point with `"$@"`.

## 🏋️ Training

Public training entrypoints are consolidated:

```text
src/train_flux_blockwise.py
src/train_sd35_blockwise.py
src/train_flux_lora.py
src/train_flux_reward.py
```

Historical implementations are preserved in `src/experiments/`.

Example FLUX DiffAid training:

```bash
export PROJECT_DIR="$PWD"
export MODEL_NAME="./pretrained_models/FLUX.1-dev"
export HPDV3_ROOT="./data/HPDv3"
export DATA_ROOT="$HPDV3_ROOT/images"
export PROMPT_EMBEDS_PATH="$HPDV3_ROOT/prompt_embeds"

bash scripts/train/flux_diffaid.sh
```

Example SD3.5 training:

```bash
export PROJECT_DIR="$PWD"
export MODEL_NAME="./pretrained_models/stable-diffusion-3.5-large"
export PROMPT_EMBEDS_PATH="./data/HPDv3/prompt_embeds_sd35"

bash scripts/train/sd35_diffaid.sh
```

Review batch size, number of processes, output directory, dataset paths, and W&B settings before launching. For example:

```bash
NUM_PROCESSES=4 MAX_TRAIN_STEPS=1000 REPORT_TO=tensorboard bash scripts/train/flux_diffaid.sh
```

Other preserved FLUX training variants can be selected directly:

```bash
python src/train_flux_blockwise.py --objective aid ...
python src/train_flux_blockwise.py --objective simpo ...
python src/train_flux_blockwise.py --objective dpo --modulator_sharing shared ...
python src/train_flux_lora.py --objective sft ...
python src/train_flux_lora.py --objective dpo ...
python src/train_flux_reward.py --reward_mode hpsv2 ...
python src/train_flux_reward.py --reward_mode hpsv2_multistep ...
```

## 🎨 Sampling

Example FLUX sampling:

```bash
export PROJECT_DIR="$PWD"
export MODEL_NAME="./pretrained_models/FLUX.1-dev"
export PYTHONPATH="$PWD"

bash scripts/sample/flux.sh
```

Direct invocation:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 src/sample/sample_flux.py \
  --pretrained_model_name_or_path "$MODEL_NAME" \
  --modulator_model_path "./exp_out/example/checkpoint-1000" \
  --prompts_file "./data/hpdv3_test_sample_20.json" \
  --prompt_key "prompt" \
  --modulator_name "Modulator_GatedTanh" \
  --modulator_mlp_hidden 2048 \
  --modulator_gated_mode "token-wise" \
  --output_dir "./results/example/sampled_images" \
  --output_json "./results/example/metadata.json" \
  --seed 42
```

Example SD3.5 sampling:

```bash
export MODEL_NAME="./pretrained_models/stable-diffusion-3.5-large"
export MODULATOR_MODEL_PATH="./exp_out_sd35/example/checkpoint-1000"

bash scripts/sample/sd35.sh
```

## 📊 Evaluation

Evaluation scripts in `scripts/eval/` call external metric projects such as HPSv2, HPSv3, ImageReward, CLIP/DINO-CLIP, and aesthetic predictors. Set the corresponding directory variables before running:

```bash
export HPSV2_DIR="../ImageQuality/HPSv2"
export HPSV3_DIR="../ImageQuality/HPSv3"
export IMAGEREWARD_DIR="../ImageQuality/ImageReward"
export DINO_CLIP_DIR="../DINO_CLIP"
export AESTHETIC_DIR="../ImageQuality/aesthetic-predictor"
export RESULT_ROOT="./results"

bash scripts/eval/evaluate_outputs.sh
```

## 🧩 Modified Diffusers

This repository vendors a local modified `diffusers/` package. Important FLUX-related files include:

- `diffusers/models/transformers/transformer_flux.py`
- `diffusers/pipelines/flux/pipeline_flux.py`
- `diffusers/pipelines/flux/pipeline_flux_kontext.py`
- `diffusers/loaders/transformer_flux.py`

Keep `PYTHONPATH="$PWD"` when running from source so this local package is imported instead of a site-packages version.

## 📚 Citation

If you use this code, please cite:

```bibtex
@article{li2026diffaid,
  title   = {Diff-Aid: Inference-time Adaptive Interaction Denoising for Rectified Text-to-Image Generation},
  author  = {Li, Binglei and Yang, Mengping and Tan, Zhiyu and Qiang Xiang and Zhang, Junping and Li, Hao},
  journal = {arXiv preprint arXiv:2602.13585},
  year    = {2026}
}
```


## 📄 License

This project is released under the Apache License 2.0. The bundled `diffusers/` code is derived from Hugging Face Diffusers, which is also Apache-2.0 licensed.
