# Emilia 数据接入说明

本文档说明当前代码如何使用 Emilia 训练 USEF-TFGridNet 和 EvoTSE。

## 1. 整体思路

原仓库读取预先生成的 `mix.scp`、`ref.scp` 和 `aux.scp`。Emilia 只有单说话人的干净 MP3，因此不能直接使用原接口。

当前方案不保存混合音频，而是在训练和评测时在线构造：

```text
Emilia JSONL 和 MP3
  → 筛选并划分 train/valid/test
  → 选择 target、interferer 和 aux
  → 解码、裁剪并在线混音
  → USEF-TFGridNet 或 EvoTSE
```

训练集随机生成组合，以增加数据多样性；验证集和测试集使用固定 recipe，以保证每次评测结果一致。

## 2. 数据预处理

预处理入口是 `src/data_process/prepare_emilia.py`。它扫描指定语言目录中的 JSONL，并读取：

```text
id, wav, speaker, language, duration, dnsmos
```

默认过滤条件为：

- `dnsmos >= 3.0`；
- 时长在 4 到 30 秒之间；
- 音频文件存在；
- speaker 至少有 9 条有效语音。

划分单位是 speaker，而不是 utterance。同一个 speaker 只会出现在 train、valid、test 中的一个集合，避免身份泄漏。验证集和测试集各取约 2.5% 的 speaker，其余进入训练集。

预处理输出为：

```text
data/emilia/zh/
├── train.jsonl
├── valid.jsonl
├── test.jsonl
├── valid_stage1_recipes.jsonl
├── test_stage1_recipes.jsonl
├── valid_stage2_recipes.jsonl
├── test_stage2_recipes.jsonl
└── summary.json
```

三个 manifest 保存筛选后的语音信息；recipe 保存固定的 utterance ID、裁剪位置和 SNR，不保存波形。默认生成 Stage-I valid/test 各 2000 条 recipe，Stage-II valid/test 各 200 条序列 recipe。

## 3. 在线构造训练数据

数据集实现在 `src/dataset/emilia.py`。MP3 被解码为单声道 `float32`，并统一重采样到 8 kHz。target 与 interferer 按 $[-5,5]$ dB 的随机 SNR 混合；若发生超峰值，mixture 和 target 使用同一个缩放系数。

### 3.1 Stage-I

`EmiliaTSEDataset` 为普通 USEF-TFGridNet 构造独立样本：

1. target 和 aux 来自同一 speaker，但不是同一条 utterance；
2. interferer 来自另一个 speaker；
3. target 和 interferer 裁剪为 4 秒，aux 裁剪为 3 秒；
4. target 与 interferer 在线混合。

DataLoader 输出形状为：

```text
mixture: (B,T)
target:  (B,T)
aux:     (B,T_aux)
```

每条样本独立处理，没有历史记忆。

### 3.2 Stage-II

`EmiliaTSEGroupDataset` 为 EvoTSE 构造序列样本：

1. 从同一目标 speaker 中按 ID 顺序选择 $N=8$ 条相邻记录；
2. 从该窗口之外选择一条同 speaker 语音作为初始 aux；
3. 每个 target 使用不同 speaker 的 interferer；
4. 每个片段长度为 1.8 秒。

DataLoader 输出形状为：

```text
mixture: (1,N,T)
target:  (1,N,T)
aux:     (1,T)
```

EvoTSE 按顺序处理这 8 个片段，并在序列内部更新 memory。由于当前模型只维护一个 memory bank，Stage-II 强制 `batch_size=1`，配置通过 8 次梯度累积后更新参数。

## 4. 训练接入

`src/train.py` 根据配置中的 `dataset_type` 选择数据集：

```yaml
dataset_type: emilia        # Stage-I
dataset_type: emilia_group  # Stage-II
```

共同的数据配置为：

```yaml
emilia_root: /inspire/dataset/emilia/fc71e07
manifest_dir: data/emilia/zh
sample_rate: 8000
snr_db: [-5, 5]
seed: 3407
```

两阶段关系如下：

| 阶段 | 模型 | 数据 | 初始化方式 |
|---|---|---|---|
| Stage-I | USEF-TFGridNet `Tar_Model` | 独立混合片段 | 从零训练 |
| Stage-II | EvoTSE `SequentialTar_Model` | 同 speaker 序列 | 加载 Stage-I 最佳 checkpoint |

Stage-II 通过以下配置加载 Stage-I：

```yaml
load_tar_model_from: chkpt/USEF-TFGridNet/emilia-zh/temp_best.pth.tar
```

只有完整 EvoTSE 才需要 WeSpeaker 和 emotion2vec。只训练或使用 Stage-I USEF-TFGridNet 时不需要这两个模型。

## 5. 训练与评测流程

训练时，每个 `(epoch,index)` 对应确定的随机样本；进入新 epoch 后会产生新的组合。验证和测试完全由固定 recipe 决定，不会重新随机选择语音。

当前训练配置还支持：

- 每轮保存 checkpoint，并按最低 valid loss 保存 `temp_best.pth.tar`；
- `continue_from: auto` 自动续训；
- TensorBoard 记录 loss、SI-SNR、SI-SNRi 和吞吐；
- 至少训练 10 轮，连续 8 轮验证损失不改善时早停。

`src/evaluate_emilia.py` 负责固定评测：

- Stage-I 逐条处理独立 recipe，对应 Standard 模式；
- Stage-II 每条处理一个 $N=8$ 的序列，并在序列内部更新 memory，对应 EvoTSE 模式。

评测输出：

- **SI-SNR**：估计语音与干净目标之间的重建质量；
- **SI-SNRi**：相对于输入 mixture 的 SI-SNR 提升。

二者越高越好。训练 loss 是负 SI-SNR，因此 loss 为负数是正常的。

需要注意，Stage-I 和 Stage-II 当前使用不同 recipe，二者的分数差不能直接视为严格的 EvoTSE 提升。公平比较应在同一批 Stage-II 序列上分别运行固定 aux 的 Static 模式和更新 memory 的 EvoTSE 模式。

## 6. 运行命令

预处理：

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
  --path-workers 16
```

训练：

```bash
bash train_normal.sh \
  config/USEF-TFGridNet/USEF-TFGridNet-emilia-zh.yaml \
  0 12345

bash train_evo.sh \
  config/EvoTSE/EvoTSE-emilia-zh.yaml \
  0 12346
```

评测：

```bash
python evaluate_emilia.py \
  --config chkpt/USEF-TFGridNet/emilia-zh/config.yaml \
  --checkpoint chkpt/USEF-TFGridNet/emilia-zh/temp_best.pth.tar \
  --split test \
  --device cuda:0 \
  --num-workers 4
```

如果只需要普通的“mixture + aux → target”提取，完成 Stage-I 即可。只有需要在同一目标说话人的序列中利用历史结果动态更新 aux 时，才需要继续训练 Stage-II。

## 7. 总结

Emilia 接入没有修改 USEF-TFGridNet 的主体结构，而是在数据层完成了三件事：

1. 将原始 JSONL 转换为 speaker 无泄漏的 manifest；
2. 从干净 MP3 在线构造 target、interferer 和 aux；
3. 分别生成适合 Stage-I 独立训练和 Stage-II 序列训练的数据。

这样无需保存大规模混合音频，也能用同一份 Emilia 原始数据训练普通 USEF-TFGridNet 和完整 EvoTSE。
