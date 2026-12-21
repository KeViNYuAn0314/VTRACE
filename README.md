<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="VTrace" width="360">
  </picture>
</p>

<h3 align="center">Tracing the Evidence: Faithful Token Attribution Through Vision-Language Reasoning</h3>

<p align="center">
  Bowen Yuan<sup>&dagger;</sup>, Danny Wang<sup>&dagger;</sup>, Ruihong Qiu, Zijian Wang, Zi Huang<br>
  The University of Queensland<br>
  &dagger; denotes equal contribution
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ICLR-2027-4B44CE.svg?style=flat-square" alt="ICLR 2027">
  <a href="https://arxiv.org/abs/2609.37656"><img src="https://img.shields.io/badge/arXiv-2609.37656-B31B1B.svg?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://vtrace-attribution.github.io/"><img src="https://img.shields.io/badge/Project-page-1A73E8.svg?style=flat-square&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/spaces/DannyW618/vtrace-demo"><img src="https://img.shields.io/badge/Demo-Hugging%20Face-FFB000.svg?style=flat-square&logo=huggingface&logoColor=white" alt="Demo"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.9+">
  <img src="https://img.shields.io/badge/Transformers-5.14%2B-FF9D00.svg?style=flat-square" alt="Transformers 5.14+">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="VTrace compared with IFR and FlashTrace" width="100%">
</p>
<p align="center"><em>VTrace traces the visual evidence (the lamps, the bars above 4) that IFR and FlashTrace miss, and ranks it together with the question words.</em></p>

VTrace explains the answer of a vision-language model. Given an image, a prompt and the model's response, it scores every image patch and every prompt token by how much evidence it contributed to the response, including evidence that reaches the answer through intermediate reasoning tokens. Image and text scores share one scale, so patches and words can be ranked together. Attribution needs one forward pass plus four teacher-forced passes, and no gradients.

## News

- **[2026.12]** 🎉 **VTrace** has been accepted to **ICLR 2027**!
- **[2026.09]** 📄 Paper released on [arXiv](https://arxiv.org/abs/2609.37656), with code and [Hugging Face demo](https://huggingface.co/spaces/DannyW618/vtrace-demo) available.


## Overview

<p align="center">
  <img src="assets/method.png" alt="VTrace overview" width="100%">
</p>

VTrace works in three steps:

1. **Modality-aware pairwise attribution.** For every pair of tokens, it measures how much of the source token's information, beyond the mean of its own modality, reaches the receiver token through attention.
2. **Compositional multi-hop attribution.** It sums this attribution along all paths through the reasoning tokens in closed form.
3. **Cross-modal calibration.** It rescales the image scores so the image and text totals match each modality's measured contribution to the answer.

The paper has the details.

## Installation

```bash
git clone https://github.com/KeViNYuAn0314/VTRACE.git
cd VTRACE
pip install -e .            # VTrace only
pip install -e ".[eval]"    # also the evaluation pipeline (vLLM, datasets)
```

VTrace runs on one GPU: Qwen3-VL-8B-Instruct in bf16 uses about 18 GB for a 1,500-token prompt plus response. The evaluation pipeline also needs vLLM 0.20+; install the vLLM wheel that matches your CUDA version.

## Quick start

From the command line:

```bash
python -m vtrace examples/images/mmstar_453.png "How many plants are in the image?" --out heatmap.png
```

This prints the model's response and the prompt tokens with the highest scores, and saves the image with its patch scores overlaid to `heatmap.png`.

From Python:

```python
from PIL import Image
from vtrace import VTrace, overlay

vtrace = VTrace()  # loads Qwen/Qwen3-VL-8B-Instruct
image = Image.open("examples/images/mmstar_453.png").convert("RGB")
result = vtrace(image, "How many plants are in the image?")

result["response"]  # the generated response
result["image"]     # numpy array (h, w): one score per image patch
result["text"]      # [(token, score), ...] for the prompt tokens
overlay(image, result["image"]).save("heatmap.png")
```



## Evaluation

`evaluation/` reproduces the faithfulness evaluation of the paper: RISE and MAS under insertion and deletion, perturbing either the image patches alone (`image`) or the image patches and prompt tokens together (`joint`). Removed patches are blurred, removed prompt tokens are replaced by the pad token, and the curves track the model's probability of its own response. VTrace explains the tokens after `Final answer:`.


Run from the repository root:

```bash
# 1. download the benchmark into data/mathverse.jsonl and data/mathverse_images/
python -m evaluation.prepare --dataset mathverse

# 2. generate the responses to explain (vLLM, greedy) into data/gen/mathverse.jsonl
python -m evaluation.generate --dataset mathverse

# 3. VTrace scores and the insertion / deletion curves
python -m evaluation.run --dataset mathverse --out runs/mathverse

# 4. mean RISE / MAS per perturbation and mode; pass several runs to also average over them
python -m evaluation.report runs/mathverse
```

Responses that reach the 2,048-token generation budget are skipped. `evaluation.run` writes the scores to `runs/<dataset>/scores/<qid>.npy` and one record per question, perturbation and mode to `runs/<dataset>/records.jsonl`, and resumes where it stopped. By default the curves are computed with the Transformers model. For large runs, cache the scores first and compute the curves on a vLLM engine:

```bash
python -m evaluation.run --dataset mathverse --out runs/mathverse --scores-only
python -m evaluation.run --dataset mathverse --out runs/mathverse --backend vllm
```

> [!NOTE]
> The default is vLLM backend. vLLM runs its own bf16 kernels and is not bit-deterministic between engine launches, so the curve of a single question can shift between runs and differs from the Transformers backend.

Other options of `evaluation.run`: `--legs image,joint`, `--modes deletion,insertion`, `--k 20` (steps per curve), `--model` and `--gpu-mem` (vLLM memory fraction).

## Repository structure

```
vtrace/                 the method
├── model.py            VTrace: loads Qwen3-VL, runs the forward passes, returns the scores
├── attribution.py      pairwise attribution, multi-hop aggregation and modality calibration
├── viz.py              heatmap overlay
└── __main__.py         command line (python -m vtrace)
examples/               example images, prompts and scripts
evaluation/
├── prepare.py          downloads a benchmark into data/
├── generate.py         greedy responses with vLLM
├── run.py              VTrace scores and RISE / MAS records (hf_backend.py, vllm_backend.py, metrics.py)
└── report.py           mean RISE / MAS table
assets/                 logo and figures used in this README
```

## Citation

If you find VTrace useful, please cite:

```bibtex
@article{yuan2026vtrace,
  title   = {Tracing the Evidence: Faithful Token Attribution Through Vision-Language Reasoning},
  author  = {Yuan, Bowen and Wang, Danny and Qiu, Ruihong and Wang, Zijian and Huang, Zi},
  journal = {arXiv preprint arXiv:2609.37656},
  year    = {2026}
}
```
