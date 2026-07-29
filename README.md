# EvoTSE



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

- 如果推理遇到报错``cannot import name 'DTensor' from 'torch.distributed.tensor'``，尝试重装transformers，一个可行的版本``transformers==4.43.3``

- 如果推理报错ECAPA-TDNN找不到，在``src/``下手动下载
  ```
  mkdir -p wespeaker_local/wespeaker_models/Wespeaker/wespeaker-ecapa-tdnn512-LM
  cd wespeaker_local/wespeaker_models/Wespeaker/wespeaker-ecapa-tdnn512-LM

  wget https://hf-mirror.com/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/main/avg_model.pt
  wget https://hf-mirror.com/Wespeaker/wespeaker-ecapa-tdnn512-LM/resolve/main/config.yaml
  ```

### 2.2 Data Preparation（原仓库，不使用）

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


### 2.4 Inference Scripts（原仓库，不使用）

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

## 3. 全量六语言 tar 版 Emilia（当前推荐）

### 3.1 数据已经生成完成

新版数据根目录：

```text
/root/sj-tmp/data/Emilia_complete_spk2_repacked_temp
```

Evo-TSE 使用的 speaker-disjoint 划分已经生成到：

```text
src/data/emilia/all/
├── train.jsonl
├── valid.jsonl
├── test.jsonl
├── valid_stage1_recipes.jsonl
├── test_stage1_recipes.jsonl
├── valid_stage2_recipes.jsonl
├── test_stage2_recipes.jsonl
└── summary.json
```

本次不是抽样检查，而是完整扫描 `metadata/dataset_metadata.jsonl` 两遍后生成的正式结果：

| split | 语音数 | 说话人数 |
| --- | ---: | ---: |
| train | 10,492,872 | 547,064 |
| valid | 17,638 | 1,000 |
| test | 23,322 | 1,000 |

总计 10,533,832 条语音、549,064 个说话人，覆盖 DE、EN、FR、JA、KO、ZH 六种语言。同一说话人的全部语音只属于一个 split，不存在 train/valid/test 说话人泄漏。新版 Dataset 直接使用 `audio_tar + audio_offset + audio_length` 随机读取并解码，不需要展开 tar。

如无意改变随机种子或划分策略，不需要再次运行数据生成脚本。需要重建时使用：

```bash
cd /root/sj-tmp/rixi.xu/Evo_TSE
PYTHONPATH=src /root/sj-tmp/rixi.xu/evo-tse/bin/python \
  src/data_process/prepare_emilia_tar.py \
  --metadata /root/sj-tmp/data/Emilia_complete_spk2_repacked_temp/metadata/dataset_metadata.jsonl \
  --output src/data/emilia/all \
  --seed 3407 \
  --min-utterances 2 \
  --valid-speakers 1000 \
  --test-speakers 1000 \
  --stage2-n 8
```

### 3.2 必须按两阶段训练

这套工程不是在“一阶段”和“两阶段”中任选一个。要训练最终的 EvoTSE，顺序是：

1. **Stage-I：USEF-TFGridNet 基础目标说话人提取模型**。从头训练普通 TSE backbone。
2. **Stage-II：EvoTSE**。加载 Stage-I 的最佳 `Tar_Model` checkpoint，再训练动态 enrollment、memory bank 等 EvoTSE 部分。

只需要普通 TSE baseline 时可以停在 Stage-I；要得到 EvoTSE 必须继续 Stage-II。

### 3.3 使用 Conda 环境和 GPU 4

进入源码目录并激活指定环境：

```bash
source /root/sj-tmp/rixi.xu/evo-tse/bin/activate
cd /root/sj-tmp/rixi.xu/Evo_TSE/src
```

先运行 Stage-I：

```bash
bash train_normal.sh \
  config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  4 \
  12345
```

这里的 `4` 是物理 GPU 编号。脚本会设置 `CUDA_VISIBLE_DEVICES=4`，因此训练进程内部看到的是逻辑设备 `cuda:0`，这是正常现象。

Stage-I 的 checkpoint 写入：

```text
chkpt/USEF-TFGridNet/emilia-all/
```

等待下面的最佳 checkpoint 产生后，再启动 Stage-II：

```text
chkpt/USEF-TFGridNet/emilia-all/temp_best.pth.tar
```

Stage-II 命令：

```bash
bash train_evo.sh \
  config/EvoTSE/EvoTSE-emilia-all.yaml \
  4 \
  12346
```

Stage-II 配置会自动从 Stage-I 的 `temp_best.pth.tar` 初始化，输出写入：

```text
chkpt/EvoTSE/emilia-all/
```

两个配置均使用 `continue_from: auto`。训练中断后，重新执行完全相同的命令会自动选择对应实验目录中最新且可读取的 `epochN.pth.tar` 恢复。不要同时运行两个阶段；Stage-II 必须等 Stage-I 最佳 checkpoint 已经存在。

全量 `train.jsonl` 有约 1,049 万行。程序启动时会先在 CPU 内存中解析 manifest 和建立 speaker 分组，所以在开始占用 GPU 前可能等待数分钟。当前机器内存足够，这不代表程序卡死。

### 3.4 TensorBoard 与日志

训练日志分别位于：

```text
logs/USEF-TFGridNet/emilia-all/
logs/EvoTSE/emilia-all/
```

TensorBoard：

```bash
tensorboard --logdir runs --bind_all --port 6006
```

### 3.5 在 GPU 4 上评估

Stage-I test：

```bash
CUDA_VISIBLE_DEVICES=4 python evaluate_emilia.py \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-all/temp_best.pth.tar \
  --split test \
  --device cuda:0 \
  --num-workers 4
```

Stage-II test：

```bash
CUDA_VISIBLE_DEVICES=4 python evaluate_emilia.py \
  --config config/EvoTSE/EvoTSE-emilia-all.yaml \
  --checkpoint chkpt/EvoTSE/emilia-all/temp_best.pth.tar \
  --split test \
  --device cuda:0 \
  --num-workers 4
```

注意：设置 `CUDA_VISIBLE_DEVICES=4` 后必须使用 `--device cuda:0`，不能写 `cuda:4`。

---

## 4. 旧版 Emilia-ZH 流程（保留参考）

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
  --stage2-N 8 \
  --path-workers 16 \
  --path-batch-size 4096
```

Path existence checks run in ordered batches: filesystem calls are parallel, while
records and rejection counters are consumed in the original JSONL order. This does
not change manifests or recipes produced from the same input and seed.



Speakers, rather than utterances, are split across train/valid/test. Each evaluation
split receives approximately 2.5% of eligible speakers, with adaptive bounds that
preserve at least 80% for training.

Train Stage-I from scratch, then initialize Stage-II from its best checkpoint:

```bash
bash train_normal.sh config/USEF-TFGridNet/USEF-TFGridNet-emilia-zh.yaml 0,1,2,3 12345
bash train_evo.sh config/EvoTSE/EvoTSE-emilia-zh.yaml 0,1,2,3 12346
```

The Emilia configs use `continue_from: auto`. A repeated launch resumes from the
highest readable `epochN.pth.tar` in the experiment checkpoint directory and falls
back if the newest file is incomplete. Checkpoints are written atomically. Set
`continue_from: ''` to intentionally start a new run. Checkpoints include the model,
optimizer, scheduler, best validation loss, training steps, and Python/NumPy/PyTorch/CUDA
random states. Early stopping is enabled after at least 10 completed epochs and
stops after 8 consecutive validation epochs without a strict loss improvement.
Its counter is also restored from checkpoints; 200 epochs remains the hard limit.

For Stage-II, `warm_up_step` and `total_steps` are derived from the actual loader,
GPU count, accumulation setting, and epoch count. Training samples with a broken
decode or unusably silent crop are retried deterministically according to
`max_audio_retries`; fixed evaluation recipes fail with the exact audio path.



TensorBoard scalars are written below `runs/`:

```bash
tensorboard --logdir runs --bind_all --port 6006
```

The dashboards include batch/epoch training loss, validation loss, SI-SNR, SI-SNRi,
learning rate, data wait time, step time, samples/second, and the early-stop counter.

### 3.1 Emilia Evaluation

Use `evaluate_emilia.py` for Emilia validation and test. It reconstructs mixtures
online from the fixed recipes created by `prepare_emilia.py`; it does not draw new
random examples or require pre-generated mixture WAV files.

- Stage-I loads one mixture and one enrollment utterance at a time. With the
  default preparation settings, the test set contains 2000 fixed recipes.
- Stage-II loads an ordered sequence with shape `(1, N, T)` plus the initial
  enrollment. The model processes the sequence in order and evolves its enrollment
  buffer within that sequence. The default test set contains 200 sequences with
  `N=8`, or 1600 evaluated segments. The printed `samples` count is the number of
  sequences, not the number of segments.

Evaluate the best Stage-I and Stage-II checkpoints:

```bash
python evaluate_emilia.py \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-zh.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-zh/temp_best.pth.tar \
  --split test \
  --device cuda:0 \
  --num-workers 4

python evaluate_emilia.py \
  --config config/EvoTSE/EvoTSE-emilia-zh.yaml \
  --checkpoint chkpt/EvoTSE/emilia-zh/temp_best.pth.tar \
  --split test \
  --device cuda:0 \
  --num-workers 4
```



The evaluator reports:

- **SI-SNR (dB)**: scale-invariant signal-to-noise ratio between the extracted
  signal and the clean target. Higher is better. The Stage-I optimization loss is
  `-SI-SNR`, so a loss of `-10` corresponds approximately to `10 dB` SI-SNR.
- **SI-SNRi (dB)**: extraction improvement over the input mixture,
  `SI-SNR(estimate, target) - SI-SNR(mixture, target)`. Higher is better and a
  useful model should normally achieve a value above zero.

Validation uses the fixed validation recipes every epoch. `temp_best.pth.tar` is
selected using the lowest validation loss; evaluate this checkpoint on the test
recipes only after model selection. Do not select epochs using test results.

The current Emilia evaluator does not compute PESQ, STOI, DNSMOS, or speaker
verification accuracy. SI-SNRi is the primary extraction metric, while SI-SNR is
the primary absolute reconstruction metric. For a formal speaker-confusion study,
speaker similarity or speaker-verification accuracy should be reported separately.

Stage-I and Stage-II currently use different recipe files. Their headline scores
are useful individually, but the difference between them is not a strictly paired
measurement of the EvoTSE gain. A controlled comparison should run the Stage-I
baseline and Stage-II EvoTSE on the same Stage-II mixture sequences.

### 3.2 Waveform Inference

The legacy `inference.sh`/`inference.py` path is intended for the original
WSJ/ESD/Libri2Mix-style datasets. It reads a mixture directory and a
`spk_group.json`, processes each speaker group, and writes extracted WAV files to
`dump_dir`. It does not calculate evaluation metrics; the legacy
`data_process/compute_sisdr*.py` scripts evaluate exported files separately.

This legacy shell script contains dataset-specific absolute paths and is not the
recommended Emilia entry point. Also, `--spk_sim_throld` is currently accepted by
`inference.py` but is not applied to the model, so changing that command-line value
does not currently change the decision threshold. Use `evaluate_emilia.py` for the
fixed Emilia benchmark until a dedicated real-audio Emilia inference wrapper is
added.
