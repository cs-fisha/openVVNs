<div align="center">

<h1>Visual Vital Neurons: A Sparse Neuron Set Maintains Visual Viability in Large Vision-Language Models</h1>

<p>
  <strong>Si Chen</strong><sup>1</sup>,
  <strong>Jie Zhao</strong><sup>2,*</sup>,
  <strong>Jiahe Fan</strong><sup>1</sup>,
  <strong>Qirui Chen</strong><sup>1</sup>,
  <strong>Ziyuan Fang</strong><sup>1</sup>,
  <strong>Feng Tang</strong><sup>1</sup>,
  <strong>Xin Liu</strong><sup>1</sup>,
  <strong>Tianzhu Zhang</strong><sup>1,3,*</sup>
</p>

<p>
  <sup>1</sup>University of Science and Technology of China &nbsp;&middot;&nbsp;
  <sup>2</sup>School of Computer and Information, Hefei University of Technology<br>
  <sup>3</sup>National Key Laboratory of Deep Space Exploration / School of Information Science and Technology<br>
  <sub><sup>*</sup>Corresponding authors: <code>jzhaoch@hfut.edu.cn</code>, <code>tzzhang@ustc.edu.cn</code> &nbsp;|&nbsp; First author: <code>cs_fisha@mail.ustc.edu.cn</code></sub>
</p>

<p>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-0052cc.svg" alt="AAAI 2027"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f.svg" alt="License: MIT"></a>
  <a href="#1-environment-setup"><img src="https://img.shields.io/badge/Python-3.11-3776ab.svg" alt="Python 3.11"></a>
  <a href="#1-environment-setup"><img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg" alt="PyTorch 2.x"></a>
</p>

<p>
  <a href="#overview">Overview</a> &bull;
  <a href="#key-results">Key Results</a> &bull;
  <a href="#1-environment-setup">Installation</a> &bull;
  <a href="#4-reproducing-paper-experiments">Reproduction</a> &bull;
  <a href="#citation">Citation</a>
</p>

</div>

---

## News

- **[2026.12]** Official code, 13-model VVN channel maps, unified 200K-px quantization & fine-tuning boundary scripts, and verified reproduction logs are publicly released for **AAAI 2027**.

---

## Overview

<div align="center">
  <img src="assets/fig2.png" alt="Overview of Visual Vital Neurons (VVNs) and Visual Aphasia" width="96%">
  <p><em>Overview of Visual Vital Neurons (VVNs): suppressing an extremely sparse, cross-task-consistent set of vision-encoder channels induces <b>visual aphasia</b> while keeping basic language generation and image-irrelevant instruction following intact.</em></p>
</div>

Large Vision-Language Models (LVLMs) rely on a shared modality-level prerequisite—**visual viability**—so that image evidence remains available to downstream language generation across tasks. Using only **two unlabeled probe images** and no backward passes, we localize an extremely sparse, cross-task-consistent set of vision-encoder channels termed **Visual Vital Neurons (VVNs)**:

- **Extreme Sparsity & Visual Aphasia:** Zeroing as few as **64–110 VVNs** (out of hundreds of thousands of vision channels) drops image-dependent VQA/OCR/Document/Chart performance to near the blank-image level across **13 LVLM configurations** and **7 visual benchmarks**, while layer- and module-matched random ablation leaves accuracy nearly unchanged and basic image-irrelevant / text-only behavior remains intact.
- **Cross-Probe & Cross-Task Stability:** Independently detected VVN sets share a high-overlap core across probe counts, random probe pairs, and distinct visual tasks, far above size-matched random or weight-norm baselines.
- **Bidirectional Calibration:** Rescaling VVN activations in *either* direction—attenuation ($r < 1$) or amplification ($r > 1$)—impairs visual accuracy, with performance peaking near the pretrained scale ($r = 1$).
- **VVN-Aware Low-Bit Quantization & Fine-Tuning Boundary:** Under unified 200K-pixel weight-only W4/G128 quantization (visual fake, visual packed, and full ViT+LLM packed UINT4), protecting VVN-related producer rows and consumer columns in BF16 (`< 0.002 GB` overhead) consistently and significantly outperforms unprotected W4 and 3-seed matched-random protection while preserving full W4 memory savings. Conversely, directly fine-tuning VVNs yields no consistent advantage over freezing the vision tower or matched-random tuning—confirming that VVNs act as calibrated visual infrastructure rather than a knowledge shortcut.

<details>
<summary><b>Click to view Sparsity &amp; Bidirectional Calibration Figures (Figs. 3 &amp; 4)</b></summary>
<br>
<div align="center">
  <img src="assets/fig3_alpha_sweep.png" alt="Alpha Sweep and Matched-k High-Norm Comparison (Fig. 3)" width="90%">
  <p><em>Figure 3: Pre-intersection budget sweep on TextVQA-500 comparing Vital-off, matched-k weight-norm ablation, and Random-off.</em></p>
  <br>
  <img src="assets/fig4_rescaling.png" alt="Bidirectional Activation Rescaling (Fig. 4)" width="90%">
  <p><em>Figure 4: Rescaling VVN activations in either direction (r &lt; 1 or r &gt; 1) impairs visual accuracy, while matched-random rescaling stays flat.</em></p>
</div>
</details>

---

## Repository Structure

```text
openVVNs/
├── README.md
├── CITATION.cff              # GitHub citation metadata
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── assets/                   # Paper figures (PDF & PNG previews, Figs. 1–4)
├── configs/
│   ├── main/                 # Exact evaluation slices (500-sample / 2000-sample)
│   ├── quantization/         # Quantization evaluation configs
│   ├── main_table_runs.json  # Complete per-model, per-dataset command manifest
│   ├── model_paths.example.json
│   └── image_roots.example.json
├── selections/
│   ├── main/                 # Detected VVN and matched-random channel maps (13 models)
│   └── quantization/         # Quantization protection channel maps (Qwen3.5 & LLaVA-1.5)
├── repro/
│   ├── detect_*_vit.py       # 2-image VVN detectors across LVLM families
│   ├── eval_*_ablation.py    # Activation-off and rescaling evaluators
│   ├── ft_qwen35/            # Fake & packed affine UINT4/G128 quantization (Qwen3.5)
│   ├── ft_llava/             # Fake & packed affine UINT4/G128 quantization (LLaVA-1.5)
│   ├── ft/                   # TextVQA-10K fine-tuning boundary & gradient masking
│   ├── controls/             # Image-irrelevant 500-question control builder & scorer
│   ├── statistics/           # 20,000-resample paired bootstrap 95% CI
│   └── figures/              # Publication figure plotting scripts (Figs. 3 & 4)
├── scripts/
│   ├── prepare_datasets.py   # Public HuggingFace dataset preparation helper
│   ├── download_models.py    # Public HuggingFace checkpoint download helper
│   ├── run_main_table.sh     # One-click Main Table 1 & Appendix reproduction
│   ├── run_quantization.sh   # One-click unified quantization evaluation
│   └── run_finetuning.sh     # One-click Table 7 fine-tuning launcher
└── logs/                     # Verified reproduction summaries & per-benchmark JSON logs
```

---

## 1. Environment Setup

All experiments have been verified on **Python 3.11** with both **NVIDIA CUDA GPUs** (PyTorch + CUDA 12.x) and **Huawei Ascend 910B NPUs** (PyTorch + `torch_npu`).

```bash
git clone https://github.com/cs-fisha/openVVNs.git
cd openVVNs
```

### Option A: NVIDIA CUDA GPU (Recommended)

```bash
conda create -n vvn python=3.11 -y
conda activate vvn

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install core dependencies
pip install -r requirements.txt

# Optional: install TorchAO for CUDA fused packed INT4 kernels
pip install torchao
```

### Option B: Huawei Ascend 910B NPU

```bash
conda create -n vvn-npu python=3.11 -y
conda activate vvn-npu

# Install Ascend-compatible PyTorch & torch_npu matching your CANN stack
pip install -r requirements.txt --no-deps  # preserve preinstalled torch / torch_npu
```

### Optional Dependency for DeepSeek-VL-7B

```bash
git clone https://github.com/deepseek-ai/DeepSeek-VL.git third_party/DeepSeek-VL
pip install --no-deps -e third_party/DeepSeek-VL
```

---

## 2. Dataset Preparation

All benchmarks use **deterministic greedy decoding** and **strict official evaluation protocols** without LLM judges:

| Benchmark | Split / Subset | Metric | HuggingFace Source |
| :--- | :--- | :--- | :--- |
| **TextVQA** | 500 val (excl. detect probes) | VQA Soft Accuracy | `lmms-lab/textvqa` |
| **OCRBench** | 500 test | Strict Accuracy | `echo840/OCRBench` |
| **DocVQA** | 500 val | ANLS | `lmms-lab/DocVQA` |
| **ChartQA** | 500 test | Relaxed Accuracy | `lmms-lab/ChartQA` |
| **VQAv2** | 500 val | VQA Soft Accuracy | `lmms-lab/VQAv2` |
| **GQA** | 500 testdev-balanced | Exact Match | `lmms-lab/GQA` |
| **MMBench** | 2,000 EN-dev | Multiple-Choice Accuracy | `lmms-lab/MMBench_EN` |
| **CIFAR-100** | 1,000 balanced test (standalone ViTs) | Top-1 / kNN Accuracy | `uoft-cs/cifar100` |

Run the automated preparation helper (set `HF_ENDPOINT=https://hf-mirror.com` if needed):

```bash
python scripts/prepare_datasets.py --data_root ./datasets --out_map ./configs/images.local.json
```

Rebase evaluation configs in `configs/main/` to your local image directory:

```bash
python repro/rebase_textvqa_config.py \
  --input_json configs/main/000_phase1_qwen25vl_textvqa_eval500_excl_uniqueB5.json \
  --image_root ./datasets/textvqa \
  --output_json configs/local/textvqa_eval500.json
```

For **Table 7 (Fine-Tuning Boundary)**, build the deterministic 10,000-sample TextVQA training split (`seed=42`):

```bash
python repro/ft/build_textvqa_sft_split.py \
  --image_root ./datasets/textvqa \
  --output_jsonl ./datasets/textvqa_sft/train_10k_seed42.jsonl \
  --limit 10000 --seed 42
```

---

## 3. Model Weight Preparation

Download the Qwen3.5 core suite (`0.8B / 2B / 9B`) or all 13 LVLMs + standalone CLIP/DINOv2 checkpoints from HuggingFace Hub:

```bash
# Core Qwen3.5 suite (~24 GB total)
python scripts/download_models.py --models_root ./models --models qwen35_08b,qwen35_2b,qwen35_9b

# Full cross-family suite (13 LVLMs + CLIP-ViT-L-336 + DINOv2-small)
python scripts/download_models.py --models_root ./models --models all
```

This automatically writes `configs/paths.local.json` mapping each model key to its local checkpoint directory.

---

## 4. Reproducing Paper Experiments

### Step 1: Two-Image VVN Detection & Matched-Random Controls

Detect VVNs from two unlabeled TextVQA probe images (pre-computed channel maps are already packaged under `selections/main/` and `selections/quantization/`):

```bash
python repro/detect_qwen3vl_vit.py \
  --model_path ./models/Qwen3.5-9B \
  --textvqa_config configs/local/textvqa_eval500.json \
  --num_probes 2 --alpha 0.0005 --score_mode real_abs \
  --output_json outputs/detect/qwen35_9b_alpha0005.json

python repro/build_matched_random_qwen3vit.py \
  --template_json outputs/detect/qwen35_9b_alpha0005.json \
  --seed 0 \
  --output_json outputs/detect/qwen35_9b_alpha0005_random_seed0.json
```

### Step 2: Main Table 1 & Cross-Family Activation-Off (Tables 1, 12, 13)

```bash
PATHS_JSON=configs/paths.local.json DEVICE=cuda:0 bash scripts/run_main_table.sh
```

> **Note on `Qwen3.5-9B`:** `Qwen3.5-9B`'s default chat template enables thinking mode (`<think>\n`). Pass `enable_thinking=False` (or `--answer_prefix "\nAnswer:"` as configured in `configs/main_table_runs.json`) for direct short-answer evaluation.

### Step 3: Controls & Sensitivity Studies (Tables 2, 3, 4, 14, 15, 16; Figs. 3–4)

- **Table 2 (Image-Irrelevant 500-Question Control):**
  ```bash
  python repro/controls/build_image_irrelevant_500.py --out outputs/controls/image_irrelevant_500.jsonl
  python repro/controls/build_image_irrelevant_eval_config.py \
    --probes_jsonl outputs/controls/image_irrelevant_500.jsonl \
    --base_config configs/local/textvqa_eval500.json \
    --out outputs/controls/image_irrelevant_eval500.json
  ```
- **Table 3 (Probe Stability across 1–4 Probes, Random Pairs, and 4 Datasets):**
  ```bash
  python repro/run_qwen35_9b_detect_repeat_overlap.py --model_path ./models/Qwen3.5-9B
  ```
- **Fig. 3 / Tables 4, 14, 16 (Unified 500-Question Alpha & Matched-$k$ High-Norm Sweeps):**
  ```bash
  python repro/run_qwen35_alpha_ablation_matrix.py --model_paths_json configs/paths.local.json
  python repro/figures/plot_fig3_alpha_sweep.py --out outputs/fig3_alpha_sweep.pdf
  ```
- **Fig. 4 / Table 15 (Bidirectional Activation Rescaling $r \in \{0, 0.25, \dots, 4.0\}$):**
  ```bash
  python repro/run_vit_rescaling_textvqa500.py --model_paths_json configs/paths.local.json
  python repro/figures/plot_fig4_rescaling.py --out outputs/fig4_rescaling.pdf
  ```

### Step 4: VVN-Aware Low-Bit Quantization (Tables 5, 6, 9, 10, 11)

All primary Qwen3.5 quantization tables (Tables 5, 9, and 10) share the exact Table 1 500-question slices, prompts, thinking settings, token limits, decoding, and scorers under a unified 200K-pixel visual deployment budget (`200,704 px`), while LLaVA-1.5-7B (Table 11) uses the exact Main-Table protocol:

```bash
MODEL_PATH=./models/Qwen3.5-0.8B DEVICE=cuda:0 bash scripts/run_quantization.sh
```

Steady device memory benchmarking (Table 6):

```bash
python repro/ft_qwen35/benchmark_packed_int4.py \
  --model ./models/Qwen3.5-9B \
  --output outputs/quant/table6_9b.json
```

### Step 5: Fine-Tuning Boundary (Table 7)

```bash
MODEL_PATH=./models/Qwen3.5-0.8B FT_METHOD=full_vit_keystone bash scripts/run_finetuning.sh
```

Supported `--ft_method` values: `full`, `full_vit_keystone` (LLM + VVN), `full_vit_random_matched` (LLM + Random), `full_vit_frozen` (LLM only), `vit_only`, `keystone_only` (VVN only).

### Step 6: Paired Bootstrap 95% Confidence Intervals (Table 8)

```bash
python repro/statistics/bootstrap_main_table.py \
  --eval_root outputs/main_table \
  --num_resamples 20000 --seed 20260628 \
  --output_json outputs/bootstrap_ci.json
```

---

## Key Results

All 13 LVLMs, 16 paper tables, 3-seed Random-off stability checks, and unified-protocol quantization and fine-tuning experiments have been verified end-to-end; complete JSON and Markdown logs are released under [`logs/`](logs/).

### Main Table 1 Summary (4-Task Image-Dependent Mean & Paired 95% CI)

| Model | Base | Random-off (seed 0) | Random-off (3-seed mean ± SD) | Vital-off | Blank | Gap [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-9B** | 86.1 | 85.3 | 85.7 ± 0.4 | **8.7** | 8.4 | 76.6 [74.72, 78.38] |
| **Qwen2.5-VL-7B** | 82.8 | 82.3 | 82.4 ± 0.2 | **4.7** | 5.4 | 77.6 [75.82, 79.41] |
| **Qwen3-VL-8B** | 80.9 | 81.1 | 80.7 ± 0.3 | **6.4** | 6.4 | 74.7 [72.81, 76.52] |
| **Qwen3.5-2B** | 78.8 | 78.3 | 78.5 ± 0.2 | **8.0** | 8.4 | 70.4 [68.44, 72.25] |
| **LLaVA-OV-8B** | 76.5 | 77.0 | 76.6 ± 0.4 | **8.6** | 9.5 | 68.4 [66.42, 70.38] |
| **MiniCPM-V-4.6** | 73.5 | 73.9 | 73.2 ± 0.5 | **4.8** | 3.4 | 69.0 [67.00, 71.01] |
| **Qwen3.5-0.8B** | 71.6 | 71.7 | 71.4 ± 0.3 | **7.6** | 6.5 | 64.1 [62.07, 66.19] |
| **LLaVA-1.5-7B** | 30.8 | 30.7 | 30.6 ± 0.5 | **3.6** | 6.4 | 27.1 [25.22, 29.01] |

### Unified 200K-px Packed W4 Quantization Summary (Tables 5, 6, 9, 10)

| Model | Setting (200K-px Unified) | BF16 | W4 | **+VVN** | +Random (3-seed) | vs. +Random [95% CI] | Steady Memory (GB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-0.8B** | ViT+LLM packed (Table 5) | 60.6 | 50.4 | **53.2** | 50.5 ± 0.1 | **`+2.7 [+1.63, +3.72]`** | 1.75 → 0.86 GB (`-0.89`) |
| **Qwen3.5-9B** | ViT+LLM packed (Table 5) | 78.9 | 73.4 | **74.7** | 73.5 ± 0.1 | **`+1.2 [+0.24, +2.09]`** | 18.83 → 8.14 GB (`-10.69`) |
| **Qwen3.5-0.8B** | Vis. fake / Vis. packed (Tables 9/10) | 60.6 | 51.5 / 54.9 | **55.1 / 56.6** | 51.7±0.4 / 54.6±0.1 | **`+3.4` / `+2.0`** | BF16 LLM |
| **Qwen3.5-9B** | Vis. fake / Vis. packed (Tables 9/10) | 78.9 | 75.5 / 76.8 | **77.8 / 78.1** | 75.6±0.2 / 76.9±0.1 | **`+2.2` / `+1.2`** | BF16 LLM |

See [`logs/REPRODUCTION_SUMMARY.md`](logs/REPRODUCTION_SUMMARY.md) for all 13 models, Tables 2–19 breakdowns, and full 3-seed logs.

---

## Citation

If you find this work useful in your research, please consider citing our AAAI 2027 paper:

```bibtex
@inproceedings{chen2027vvn,
  title     = {Visual Vital Neurons: A Sparse Neuron Set Maintains Visual Viability in Large Vision-Language Models},
  author    = {Chen, Si and Zhao, Jie and Fan, Jiahe and Chen, Qirui and Fang, Ziyuan and Tang, Feng and Liu, Xin and Zhang, Tianzhu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## Acknowledgments

This work was supported in part by the National Natural Science Foundation of China under Grant 62625309 and in part by the Youth Innovation Promotion Association of CAS.

---

## License

This repository is released under the [MIT License](LICENSE). Third-party pretrained model weights and benchmark datasets remain subject to their respective licenses.
