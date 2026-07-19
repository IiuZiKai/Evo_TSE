# EvoTSE
**demo**: [Click here to view the demo](https://anonymous.4open.science/api/repo/EvoTSE-22C4/file/demo/index.html?v=2a41ace4). If you encounter a **404 error**, please **refresh** the demo page or copy the link into a new window. Alternatively, you can directly browse the `demo/audio_samples` directory to listen to the original audio files.
## 1. Paper Introduction

**EvoTSE** (Evolving Enrollment for Target Speaker Extraction) addresses two fundamental limitations in Target Speaker Extraction (TSE):

### Problem 1: Speaker Confusion
TSE aims to extract a specific speaker's voice from a mixture guided by a pre-recorded enrollment audio. However, TSE remains vulnerable to **speaker confusion**, where models mistakenly extract the interfering speaker instead of the target, especially when the interfering speaker shares similar acoustic characteristics with the target.

### Problem 2: Sensitivity to Initial Enrollment Quality
Conventional TSE relies on a **static inference pipeline**, where performance is fundamentally limited by the quality of the fixed enrollment audio. Poor-quality enrollment (e.g., noisy recording, mismatched emotional state) leads to degraded extraction performance.

### Proposed Solution: Evolving Enrollment
To overcome these limitations, EvoTSE introduces an **evolving enrollment mechanism** that continuously updates the enrollment through reliability-filtered retrieval over high-confidence historical estimates. Specifically:

![EvoTSE Overview](docs/overview.png)

1. **Memory Evolution**: High-confidence extractions are added to an auxiliary buffer for subsequent extraction iterations
2. **Contextual Retrieval**: For each new mixture, the system selects the most relevant auxiliary features from the evolving buffer
3. **Reliability Filtering**: After each extraction, a classifier evaluates whether the extracted speech matches the target (based on speaker and emotion similarity)

This mechanism effectively:
- **Reduces speaker confusion** by providing better auxiliary references over time
- **Relaxes quality requirements** for pre-recorded enrollment without relying on additional annotated data
- **Improves generalization** especially in out-of-domain (OOD) scenarios

Experiments across multiple benchmarks (WSJ, ESD, Libri2Mix) demonstrate that EvoTSE achieves consistent improvements, particularly in OOD scenarios.

## 2. Source Code Usage

### 2.1 Environment Setup

Install required dependencies:

```bash
pip install -r requirement.txt
pip install git+https://github.com/wenet-e2e/wespeaker.git
git clone https://github.com/WangHelin1997/SoloSpeech
cd SoloSpeech/
pip install -r requirements.txt
pip install .
```

### 2.2 Data Preparation

Prepare your dataset with the following structure:
- `mix.scp`: Mixed audio paths
- `ref.scp`: Reference (clean target) audio paths
- `aux.scp`: Enrollment audio paths
- `spk_group.json`: Speaker group information 

### 2.3 Training Scripts

#### 2.3.1 train_normal.sh - Standard TSE Training

This script trains a standard TSE model without the evolving enrollment mechanism:

```bash
bash train_normal.sh <config_path> <cuda_devices> <port>
```


#### 2.3.2 train_evo.sh - EvoTSE Training

This script trains the proposed EvoTSE model with evolving enrollment:

```bash
bash train_evo.sh <config_path> <cuda_devices> <port>
```


### 2.4 Inference Scripts

#### 2.4.1 inference.sh - Standard Inference

This script performs inference for both standard TSE and EvoTSE models:

```bash
bash inference.sh <dataset> <exp_name> <ckpt_name> <spk_sim_throld> <cuda_id> <id> <dump_dir>
```

Parameters:
- **dataset**: Dataset name (e.g., `wsj`, `esd`, `esd_Angry`, `esd_Happy`, `esd_Neutral`, `esd_Sad`, `esd_Surprise`)
- **exp_name**: Experiment name (checkpoint directory)
- **ckpt_name**: Checkpoint name
- **spk_sim_throld**: Speaker similarity threshold for EvoTSE buffer update
- **cuda_id**: CUDA device ID
- **id**: Dataset-specific ID
- **dump_dir**: Output directory for extracted audio

#### 2.4.2 inference_emotion.sh - Emotion Analysis Inference

This script evaluates the impact of different enrollment emotions on extraction performance. It runs inference across different emotional conditions (Angry, Happy, Neutral, Sad, Surprise) to analyze how initial enrollment emotion affects TSE performance:

```bash
bash inference_emotion.sh <exp_name> <ckpt_name> <spk_sim_throld> <cuda_id> <dump_dir>
```

This script iterates through multiple emotional conditions and computes metrics for each, enabling analysis of how enrollment emotion affects extraction quality.


For more details on the model architecture and training procedure, please refer to the paper in the `docs/` directory and the code in the `src/` directory.

## 3. Training on Emilia-ZH

Emilia clean utterances are mixed online for training. Validation and test use fixed
recipes, so no mixed-audio corpus needs to be stored.

```bash
cd src
python data_process/prepare_emilia.py \
  --root /inspire/dataset/emilia/fc71e07 \
  --language ZH \
  --output data/emilia/zh \
  --min-dnsmos 3.0 \
  --min-duration 4.0 \
  --max-duration 30.0 \
  --min-utterances 9 \
  --seed 3407 \
  --stage2-N 8
```

Speakers, rather than utterances, are split across train/valid/test. Each evaluation
split receives approximately 2.5% of eligible speakers, with adaptive bounds that
preserve at least 80% for training.

Train Stage-I from scratch, then initialize Stage-II from its best checkpoint:

```bash
bash train_normal.sh config/USEF-TFGridNet/USEF-TFGridNet-emilia-zh.yaml 0,1,2,3 12345
bash train_evo.sh config/EvoTSE/EvoTSE-emilia-zh.yaml 0,1,2,3 12346
```

Evaluate either checkpoint on the deterministic test recipes:

```bash
python evaluate_emilia.py \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-zh.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-zh/temp_best.pth.tar

python evaluate_emilia.py \
  --config config/EvoTSE/EvoTSE-emilia-zh.yaml \
  --checkpoint chkpt/EvoTSE/emilia-zh/temp_best.pth.tar
```
