# EvoTSE



## 环境配置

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


## 全量六语言 tar 版 Emilia

### 数据生成
新版数据根目录：

```text
/root/sj-tmp/data/Emilia_complete_spk2_repacked_temp
```

数据生成脚本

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

完整扫描 `metadata/dataset_metadata.jsonl` 两遍后生成的正式结果：

| split | 语音数 | 说话人数 |
| --- | ---: | ---: |
| train | 10,492,872 | 547,064 |
| valid | 17,638 | 1,000 |
| test | 23,322 | 1,000 |

总计 10,533,832 条语音、549,064 个说话人，覆盖 DE、EN、FR、JA、KO、ZH 六种语言。同一说话人的全部语音只属于一个 split，不存在 train/valid/test 说话人泄漏。新版 Dataset 直接使用 `audio_tar + audio_offset + audio_length` 随机读取并解码，不需要展开 tar。


### 两阶段训练

要训练最终的 EvoTSE，顺序是：

1. **Stage-I：USEF-TFGridNet 基础目标说话人提取模型**。从头训练普通 TSE backbone。
2. **Stage-II：EvoTSE**。加载 Stage-I 的最佳 `Tar_Model` checkpoint，再训练动态 enrollment、memory bank 等 EvoTSE 部分。

只需要普通 TSE baseline 时可以停在 Stage-I；要得到 EvoTSE 必须继续 Stage-II。

### 使用 Conda 环境和 GPU 4

首次使用 Accelerate 时，在这个 conda 环境中运行一次交互配置：

```bash
accelerate config
```

当前只使用单张 GPU 时**选择本机运行、单进程**即可。

- 训练脚本会通过命令行
`--gpu_ids` 覆盖 Accelerate 配置中的 GPU 默认值，因此下面命令传入 `4` 时
一定使用物理 GPU 4。

- 训练精度由实验 YAML 中的 `mixed_precision` 控制，而不是由机器配置决定：

  ```yaml
  mixed_precision: bf16  # 可选：no、fp16、bf16
  ```

  Emilia 的 Stage-I 和 Stage-II 配置当前默认使用 `bf16`。RTX 4090 推荐 BF16；
  若改为 `fp16`，Accelerate 会自动管理 GradScaler；设为 `no` 则恢复 FP32。
  已有 FP32 checkpoint 可以直接在 BF16/FP16 模式下恢复，保存的主模型权重仍兼容
  原来的 `.pth.tar` 格式。

先运行 Stage-I：

```bash
bash train_normal.sh \
  config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  4 \
  12345
```

这里的 `4` 是物理 GPU 编号。脚本使用 `accelerate launch --gpu_ids=4`，因此训练进程内部看到的是逻辑设备 `cuda:0`，这是正常现象。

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


Stage-II 的优化
- embedding 热路径已做等价优化：emotion2vec 直接读取内存波形，
不再为每次调用写入临时 WAV
- WeSpeaker ECAPA 在当前训练 GPU 上运行；memory bank 保留在 GPU
- 同一 sequence 的 mixture embeddings 会提前计算
- 使用 `collect_debug_info: False`，避免每个 step 将
debug 波形同步拷回 CPU。
- 把不足 65 个采样点的辅助音频尾段并入前一段，并在 Tar 模型
调用前再次检查长度。若仍不满足 `n_fft=128` 的反射填充要求，会在屏幕打印
`[Stage-II][WARNING]` 并退回有效的 enrollment，避免训练后期间歇性退出。

这些修改不改变模型结构、SI-SNR loss、
sequence 顺序或 buffer 决策逻辑，旧 checkpoint 可直接恢复。





## 模型推理与评估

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

### 导出 Stage-I 测试音频

Stage-I 使用 `test_stage1_recipes.jsonl`。当前配置中 mixture/target/estimate
均为 4 秒，enrollment 为 3 秒：

```bash
cd /root/sj-tmp/rixi.xu/Evo_TSE/src
CUDA_VISIBLE_DEVICES=4 python inference_emilia_stage1.py \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-all/temp_best.pth.tar \
  --output-dir outputs/emilia-all-stage1-test \
  --device cuda:0
```

每个样本目录包含 `enrollment.wav`、`mixture.wav`、`target.wav`、
`estimate_raw.wav`、`estimate.wav` 和 `metadata.json`。由于模型使用尺度不变的
SI-SNR loss，原始输出的绝对增益可能明显偏大或偏小；`estimate.wav` 默认使用
mixture 做最小二乘增益对齐，不读取 clean target，校正系数写入
`metadata.json`。`estimate_raw.wav` 保留模型未经增益处理的原始输出，便于检查。
该处理不改变 SI-SNR、SI-SNRi 或 NSR。使用 `--max-samples 1` 可以只导出一条
试听样本；省略或设为 `0` 会处理完整 Stage-I test recipe。

### 导出 Stage-II 测试音频

`inference_emilia.py` 按 `test_stage2_recipes.jsonl` 的固定顺序重建测试混合音频，
并逐个 sequence、逐个 step 保存 enrollment、mixture、target 和 estimate。默认
读取 YAML 中的 `mixed_precision`（当前是 `bf16`）。

Stage-II 训练完成后，应使用完整的 Stage-II checkpoint：

```bash
cd /root/sj-tmp/rixi.xu/Evo_TSE/src
CUDA_VISIBLE_DEVICES=4 python inference_emilia.py \
  --config config/EvoTSE/EvoTSE-emilia-all.yaml \
  --checkpoint chkpt/EvoTSE/emilia-all/temp_best.pth.tar \
  --output-dir exp/inference/emilia-all-stage2-test \
  --device cuda:0
```

只想先检查 recipe、tar 解码和音频导出流程，而 Stage-II checkpoint 尚未产生时，
可以加载 Stage-I backbone。配置中的 `load_tar_model_from` 已指向当前 Stage-I
最佳权重，所以无需另传权重参数：

```bash
CUDA_VISIBLE_DEVICES=4 python inference_emilia.py \
  --config config/EvoTSE/EvoTSE-emilia-all.yaml \
  --output-dir exp/inference/emilia-all-stage2-smoke \
  --device cuda:0 \
  --max-samples 1
```

这种模式会在终端打印 warning，并在结果中记录
`"checkpoint_mode": "stage1_backbone"`。它适合验证推理链路和试听，但不能当作
训练完成的 Stage-II 实验结果。正式结果必须传入 `--checkpoint`。

`--max-samples` 限制处理的 sequence 数；每个 Stage-II sequence 当前包含
`N=8` 个 step。省略该参数或设为 `0` 会跑完整 test recipe。输出结构如下：

```text
exp/inference/emilia-all-stage2-test/
├── summary.json
├── results.jsonl
└── stage2_00000000/
    ├── enrollment.wav
    ├── metadata.json
    ├── step_00/
    │   ├── mixture.wav
    │   ├── target.wav
    │   └── estimate.wav
    └── ...
```

- `mixture.wav`：输入模型的双人混合音频。
- `target.wav`：与 mixture 幅度严格对齐的干净目标说话人音频，即“原音频”。
- `estimate.wav`：模型提取出的目标说话人音频。
- `enrollment.wav`：该 sequence 的初始注册音频。
- `metadata.json`：每个 step 的音频 ID、混合 SNR、SI-SNR、SI-SNRi，以及
  SI-SNRi 是否小于 0。
- `summary.json`：整个导出任务的平均 SI-SNR、平均 SI-SNRi 和 NSR。其中
  `NSR = SI-SNRi < 0 的 segment 数 / 总 segment 数 × 100%`。

WAV 使用 8 kHz、32-bit float 保存，不会因写成 PCM16 再引入量化误差。
如需显式覆盖推理精度，可追加 `--mixed-precision no|fp16|bf16`。

---


### 使用现有 checkpoint 评测 DatasetA（SenseVoice + jiwer）

DatasetA 每行包含一段唤醒音频和一段命令音频。评测脚本把唤醒音频作为
enrollment，把完整命令音频作为 mixture；Stage-II 对每行独立使用 `N=1`，不会
根据重复的 `id` 串联不同样本。




脚本分为三个子命令：`extract` 只运行 TSE，`score` 只执行 NULL 判定、
SenseVoice 和 CER，`all` 顺序执行两者。`all` 会先释放 TSE 显存再加载
SenseVoice。以下命令均使用物理 GPU 4；设置 `CUDA_VISIBLE_DEVICES=4` 后，程序内
设备仍写 `cuda:0`。

Stage-I 小样本检查：

```bash
cd /root/sj-tmp/rixi.xu/Evo_TSE/src
export CUDA_VISIBLE_DEVICES=4

python evaluate_dataset_a.py all \
  --stage stage1 \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-all/temp_best.pth.tar \
  --dataset-root /root/sj-tmp/data/test_sets/datasetA \
  --sensevoice-root /root/sj-tmp/rixi.xu/SenseVoice \
  --sensevoice-checkpoint /root/sj-tmp/rixi.xu/SenseVoice/ckpt \
  --output-dir outputs/datasetA/stage1 \
  --device cuda:0 \
  --overwrite
```


Stage-II 全量命令：

```bash
python evaluate_dataset_a.py all \
  --stage stage2 \
  --config config/EvoTSE/EvoTSE-emilia-all.yaml \
  --checkpoint chkpt/EvoTSE/emilia-all/temp_best.pth.tar \
  --dataset-root /root/sj-tmp/data/test_sets/datasetA \
  --sensevoice-root /root/sj-tmp/rixi.xu/SenseVoice \
  --sensevoice-checkpoint /root/sj-tmp/rixi.xu/SenseVoice/ckpt \
  --output-dir outputs/datasetA/stage2 \
  --device cuda:0 \
  --resume
```

也可以先完成音频提取，之后单独运行 ASR：

```bash
python evaluate_dataset_a.py score \
  --extraction outputs/datasetA/stage1/extraction.jsonl \
  --output-dir outputs/datasetA/stage1 \
  --sensevoice-root /root/sj-tmp/rixi.xu/SenseVoice \
  --sensevoice-checkpoint /root/sj-tmp/rixi.xu/SenseVoice/ckpt \
  --device cuda:0 \
  --resume
```

当前 checkpoint 没有 NULL presence head，因此基线采用 estimate 相对 CMD 的 RMS 和
ECAPA enrollment 相似度联合拒识，默认阈值为 `-35 dB` 与 `0.50`。这两个值是明确
标记为 `heuristic_uncalibrated` 的临时基线，可通过以下参数覆盖：

```text
--energy-threshold-db
--speaker-threshold
```

输出位于 `outputs/datasetA/<stage>/`：

```text
extraction.jsonl       TSE 波形、RTF、能量和 speaker cosine
predictions.jsonl      NULL 决策、SenseVoice 原始/清理文本、逐条 CER
summary.json           jiwer corpus/macro CER、RR、FAR、FRR、覆盖率
rejected.jsonl         被拒识样本
failures.jsonl         TSE 失败样本
asr_failures.jsonl     SenseVoice 失败样本
wav8k/                 模型原始输出
wav16k/                供 SenseVoice 和 DNSMOS 使用的输出
```

CER 使用 `jiwer.process_characters` 汇总 substitutions、deletions、insertions 和
hits。SenseVoice 使用 `language=auto`、`use_itn=False`；评分文本只删除
`<|...|>` 控制标签，不擅自修改内部空格、标点、数字或大小写。正类若被错误拒识，
按空 hypothesis 计入全部删除错误；负类只有明确的拒识决定才写 JSON `null`。


### Demo检查：把Dataset_A和Emilia各取10个样本放到同一个推理脚本下推理
```
CUDA_VISIBLE_DEVICES=4 python -u debug_compare_stage1.py \
  --config config/USEF-TFGridNet/USEF-TFGridNet-emilia-all.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-all/temp_best.pth.tar \
  --dataset-a-root /root/sj-tmp/data/test_sets/datasetA \
  --output-dir outputs/debug_compare_stage1_10 \
  --count 10 \
  --device cuda:0
```