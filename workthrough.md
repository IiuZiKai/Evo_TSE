# EvoTSE 项目代码导读

本文档配合 `EvoTSE_summary.md` 阅读。前一份文档讲论文思路：为什么需要 memory bank、推理时怎么更新 bank、训练时为什么要模拟这个闭环。本文档讲代码：这些逻辑在仓库里分别由哪些文件实现，训练和推理脚本怎么跑，代码和论文概念如何对应。

代码仓库位置：

```text
/Users/bytedance/EVO_TSE/Evo_TSE
```

论文和前一份讲解文档在：

```text
/Users/bytedance/EVO_TSE/EvoTSE.pdf
/Users/bytedance/EVO_TSE/EvoTSE_summary.md
```

---

## 1. 先看项目整体结构

仓库主要目录如下：

```text
Evo_TSE/
├── README.md
├── docs/
│   ├── Submission_2173_EvoTSE.pdf
│   └── overview.png
├── demo/
│   └── audio_samples/
└── src/
    ├── config/
    │   ├── USEF-TFGridNet/
    │   └── EvoTSE/
    ├── dataset/
    ├── data_process/
    ├── models/
    │   ├── model_USEF_TFGridNet.py
    │   ├── model_USEF_TF_Chain.py
    │   ├── evo_comp/
    │   └── local/
    ├── trainer/
    ├── train.py
    ├── train_normal.sh
    ├── train_evo.sh
    ├── inference.py
    ├── inference.sh
    └── inference_emotion.sh
```

从论文角度看，最重要的是这几类文件：

| 论文概念 | 代码位置 | 作用 |
|---|---|---|
| 普通 TSE backbone | `src/models/model_USEF_TFGridNet.py` | 实现 USEF-TFGridNet 风格的目标说话人提取模型 |
| EvoTSE 顺序闭环 | `src/models/model_USEF_TF_Chain.py` | 包装 backbone，维护 memory bank，逐段推理和更新 |
| Contextual Retriever | `src/models/evo_comp/aux_selector.py` | 根据 speaker / emotion 相似度从 bank 中选 Top-k |
| Dynamic enrollment builder | `src/models/evo_comp/aux_builder.py` | 把选中的历史片段拼成当前动态 enrollment |
| Reliability filter | `src/models/evo_comp/classifier_api.py` | 用阈值判断当前估计能不能进入 bank |
| Memory curator | `src/models/evo_comp/aux_replacer.py` | bank 满了以后做 add / replace / discard |
| Stage-I 训练 | `src/train_normal.sh` + `src/config/USEF-TFGridNet/*.yaml` | 训练普通静态 TSE 模型 |
| Stage-II 训练 | `src/train_evo.sh` + `src/config/EvoTSE/*.yaml` | 加载 Stage-I checkpoint，按 speaker group 做序列训练 |
| 推理 | `src/inference.py` + `src/inference.sh` | 按 speaker group 顺序处理长音频，输出提取 wav |

---

## 2. 代码主线：先普通 TSE，再 EvoTSE

这个项目的训练逻辑和论文完全一致：先训练一个普通 TSE backbone，再把它放进 EvoTSE 的顺序闭环中 fine-tune。

### 2.1 Stage I：训练普通 TSE backbone

普通 TSE 的形式是：

$$
\hat{s} = F(x, r)
$$

代码入口：

```bash
cd /Users/bytedance/EVO_TSE/Evo_TSE/src
bash train_normal.sh config/USEF-TFGridNet/USEF-TFGridNet-wsj.yaml 0,1,2,3 12345
```

脚本 `train_normal.sh` 实际调用：

```text
torchrun ... ./train.py --config <config> --trainer normal
```

配置文件 `config/USEF-TFGridNet/USEF-TFGridNet-wsj.yaml` 中：

- `MaskNet` 是 `models.model_USEF_TFGridNet.Tar_Model`
- `dataset_type` 默认是 normal
- 数据来自 `mix.scp`、`ref.scp`、`aux.scp`
- 训练器是 `trainer/trainer.py`

核心代码流程：

```text
train_normal.sh
  -> train.py
    -> tr_dataset / te_dataset
    -> Tar_Model
    -> trainer.py
    -> batchMean_sisnrLoss
    -> 保存 checkpoint 到 chkpt/USEF-TFGridNet/...
```

其中 `Tar_Model` 在 `src/models/model_USEF_TFGridNet.py` 中实现。它接收：

```text
input: mixed speech
aux: initial enrollment
```

内部流程大致是：

```text
mix waveform, aux waveform
  -> STFT
  -> real / imaginary 特征拼接
  -> 卷积编码
  -> cross attention: 用 aux 引导 mix
  -> TF-GridNet blocks
  -> 反卷积
  -> iSTFT
  -> estimated target speech
```

这部分对应论文里的 **Backbone Extractor**。它本身还不是 EvoTSE，只是一个静态 enrollment TSE 模型。

### 2.2 Stage II：训练 EvoTSE 顺序闭环

EvoTSE 的形式是：

$$
\hat{s}_n = F(x_n, r, M_{n-1})
$$

代码入口：

```bash
cd /Users/bytedance/EVO_TSE/Evo_TSE/src
bash train_evo.sh config/EvoTSE/EvoTSE-wsj.yaml 0,1,2,3 12346
```

脚本 `train_evo.sh` 实际调用：

```text
torchrun ... ./train.py --config <config> --trainer evo
```

配置文件 `config/EvoTSE/EvoTSE-wsj.yaml` 中有几个关键项：

```yaml
load_tar_model_from: chkpt/USEF-TFGridNet/wsj/temp_best.pth.tar
dataset_type: group
N: 8
MaskNet: !new:models.model_USEF_TF_Chain.SequentialTar_Model
max_buffer_num: 16
classifier_cfg:
    decision_threshold: 0.75
aux_selector_cfg:
    top_k: 3
```

这些配置表示：

- 从 Stage-I 的 `Tar_Model` checkpoint 初始化。
- 使用 group dataset，每个样本包含同一 speaker 的多个连续片段。
- 模型换成 `SequentialTar_Model`，也就是 EvoTSE 闭环模型。
- 每个序列长度是 `N=8`。
- bank 最大保留 16 条历史估计。
- 可靠性阈值是 `0.75`。
- 检索时每路 Top-k 是 3。

核心代码流程：

```text
train_evo.sh
  -> train.py
    -> tr_dataset_group
    -> SequentialTar_Model
      -> load_Tar_Model(Stage-I checkpoint)
      -> forward() 中逐段循环
    -> trainer_evo.py
    -> model_output['loss_dict']['total_loss']
    -> 保存 EvoTSE checkpoint
```

这就是论文里的 **Artifact-aware Learning / Stage-II alignment fine-tuning**。它不是普通单样本训练，而是让模型在训练时就经历“用历史估计构造 enrollment”的过程。

---

## 3. Stage-II 数据怎么组织

论文中 Stage-II 训练样本是：

$$
\begin{aligned}
\text{initial enrollment} &: r \\
\text{mixtures} &: \{x_1, x_2, \ldots, x_N\} \\
\text{targets} &: \{s_1, s_2, \ldots, s_N\}
\end{aligned}
$$

代码里对应 `src/dataset/data_group.py`。

`tr_dataset_group.__getitem__()` 的逻辑是：

```text
从 spk_group.json 中选一个 speaker
  -> 随机选 N+1 条该 speaker 的 utterance
  -> 第 1 条作为 aux / initial enrollment
  -> 后 N 条作为 mixture sequence
  -> 后 N 条对应的 clean target 作为 label sequence
```

返回：

```text
mix_wav:    (N, T)
target_wav: (N, T)
aux_wav:    (T,)
source_len: (N,)
info:       metadata
```

经过 DataLoader 后，进入模型的是：

```text
mixture: (B, N, T)
source:  (B, N, T)
embd:    (B, T)
```

这正对应论文里的 sequence training。也就是说，代码不是随机拿 N 个不同 speaker 的片段，而是围绕同一个 speaker 构造一个训练链，让 bank 有意义。

---

## 4. EvoTSE 推理闭环在代码里怎么跑

最核心文件是：

```text
src/models/model_USEF_TF_Chain.py
```

最核心类是：

```python
SequentialTar_Model
```

可以把它理解成：

```text
SequentialTar_Model = Tar_Model + memory bank + retriever + builder + classifier + replacer
```

### 4.1 初始化：创建 backbone、speaker encoder、emotion encoder 和 bank

在 `SequentialTar_Model.__init__()` 中，代码做了这些事：

1. 动态创建 `Tar_Model`：

```python
self.tar_model = get_tar_model(tar_model_cls, **tar_model_kwargs)
```

2. 加载 speaker encoder：

```python
self.speaker = self._create_speaker_from_dir(speaker_model_dir)
```

这里使用 WeSpeaker ECAPA-TDNN，作用对应论文里的 $E_{\mathrm{spk}}$。

3. 加载 emotion encoder：

```python
self.emotion_model = AutoModel(
    model='iic/emotion2vec_plus_large',
    hub="hf",
    disable_update=True,
)
```

这里对应论文里的 Emotion2vec，也就是 $E_{\mathrm{emo}}$。

4. 创建 EvoTSE 组件：

```python
self.classifier = get_classifier(...)
self.aux_selector = get_aux_selector(...)
self.aux_builder = get_aux_builder(...)
self.aux_replacer = get_aux_replacer(...)
```

5. 初始化 bank：

```python
self.aux_buffer_list = {
    'init_aux': {
        'wav': None,
        'spk_emb': None,
        'emo_emb': None,
        'emotion': None,
    },
    'est_aux': {
        'init': {
            'wav': None,
            'spk_emb': None,
            'emo_emb': None,
            'emotion': None,
        },
    }
}
```

这个 `aux_buffer_list` 就是论文里的 memory bank。它分两部分：

- `init_aux`：初始 enrollment。
- `est_aux`：推理过程中接受进来的历史估计。

### 4.2 每个 speaker group 开始时：重置 bank

在 `SequentialTar_Model.forward()` 里，每次处理一个 group，会先重置 `est_aux`：

```python
self.aux_buffer_list['est_aux'] = {
    'init': {
        'wav': None,
        'spk_emb': None,
        'emo_emb': None,
        'emotion': None,
    }
}
```

然后计算初始 enrollment 的 speaker / emotion embedding：

```python
init_spk_emb = self._compute_speaker_embedding(current_aux, sample_rate=8000)
init_emo_emb, init_emo_label = self._compute_emotion_embedding(current_aux, sample_rate=8000, tag="init")
```

再写入 bank：

```python
self.aux_buffer_list['init_aux']['wav'] = current_aux
self.aux_buffer_list['init_aux']['spk_emb'] = init_spk_emb
self.aux_buffer_list['init_aux']['emo_emb'] = init_emo_emb
self.aux_buffer_list['init_aux']['emotion'] = init_emo_label
self.aux_buffer_list['est_aux']['init'] = self.aux_buffer_list['init_aux']
```

这对应讲解文档里的：

```text
一开始只有初始 enrollment r；
它作为身份锚点进入 bank。
```

### 4.3 对 N 个片段循环：这就是 evolving inference

核心循环是：

```python
for n in range(N):
    current_mix = input[:, n, :]
    ...
```

每个片段都会经历下面这些步骤。

#### 第一步：计算当前 mixture 的 speaker / emotion embedding

```python
mix_spk_emb = self._compute_speaker_embedding(current_mix, sample_rate=8000)
mix_emo_emb, mix_emo_label = self._compute_emotion_embedding(current_mix, sample_rate=8000, tag=f"mix_{n}")
```

注意：论文里也是用当前 mixture 作为 query 去检索 memory。代码也是这样做的。

#### 第二步：计算当前 mixture 和 bank 的相似度

```python
emo_sim_vec, spk_sim_vec = self._mix_aux_sim_vectors(mix_spk_emb, mix_emo_emb)
```

`_mix_aux_sim_vectors()` 会把当前 mixture embedding 和 bank 中的 `init_aux`、所有 `est_aux` 做 cosine similarity，得到两个字典：

```text
spk_sim_vec: 当前 mixture 与各个 bank entry 的 speaker similarity
emo_sim_vec: 当前 mixture 与各个 bank entry 的 emotion similarity
```

这对应论文里的：

$$
p_{\mathrm{attr}}(m \mid x_n)
$$

代码没有显式 softmax 成概率，而是直接用 cosine similarity 排序做 Top-k。这个实现和论文公式的目的相同：找最相关历史。

#### 第三步：Top-k 检索

```python
selected_keys = self.aux_selector({
    'aux_keys': list(set(list(emo_sim_vec.keys()) + list(spk_sim_vec.keys()))),
    'emo_sim_vec': emo_sim_vec,
    'spk_sim_vec': spk_sim_vec,
})
```

默认配置使用 `TopKSelector`。它会：

```text
从 emo_sim_vec 取 Top-k
从 spk_sim_vec 取 Top-k
合并并去重
```

对应论文里的：

$$
M_k = M_{\mathrm{spk}} \cup M_{\mathrm{emo}}
$$

#### 第四步：构造动态 enrollment

```python
current_aux_for_mix = self.aux_builder({
    'aux_list': self.aux_buffer_list,
    'keys': selected_keys,
    'fallback_aux': current_aux,
    'device': current_mix.device,
})
```

`aux_builder.py` 提供两种策略：

- `DefaultAuxBuilder`：从选中的 wav 中随机裁剪一段，再拼接。
- `SampleSegmentAuxBuilder`：先按 `segment_len` 切片，再按比例抽样拼接。

配置里使用的是：

```yaml
aux_builder_cls: models.local.aux_builder.SampleSegmentAuxBuilder
aux_builder_cfg:
    clip_ratio: 0.5
    segment_len: 500
```

从论文角度看，这一步就是：

$$
r_n = \mathrm{Concat}(r, m_1, m_2, \ldots, m_k)
$$

代码实现稍微更工程化：不是总是完整拼所有 wav，而是可以裁剪或采样片段，以控制动态 enrollment 的长度。

#### 第五步：调用 backbone 提取当前目标语音

```python
est = self.tar_model(current_mix, current_aux_for_mix)
```

对应论文里的：

$$
\hat{s}_n = F_{\theta}(x_n, r_n)
$$

这里 `self.tar_model` 就是 Stage-I 训练好的 `Tar_Model`，现在被放进 EvoTSE 的闭环里使用。

#### 第六步：计算新估计的 embedding

```python
est_spk_emb = self._compute_speaker_embedding(est, sample_rate=8000)
est_emo_emb, est_emo_label = self._compute_emotion_embedding(est, sample_rate=8000, tag=est_key)
```

这一步是为了判断新估计能不能进入 bank。

#### 第七步：可靠性过滤

```python
cls_output = self.classifier({
    'aux_list': self.aux_buffer_list,
    'est_spk': est_spk_emb,
    ...
})
decision = cls_output.get('decision', torch.tensor([True], device=est.device))
should_update = bool((decision.float().mean() >= 0.5).item())
```

默认分类器是 `ThresholdClassifier`。它的逻辑是：

```text
拿 est_spk_emb 和 bank 中所有 spk_emb 做 cosine similarity；
取最大值 max_sim；
如果 max_sim >= decision_threshold，则允许更新 bank。
```

也就是论文中的：

$$
c_n =
\max_{m \in M_{n-1}}
\mathrm{sim}(E_{\mathrm{spk}}(\hat{s}_n), E_{\mathrm{spk}}(m))
$$

$$
c_n > \tau
$$

#### 第八步：更新或替换 bank

如果 `should_update=True`，代码进入：

```python
replacer_output = self.aux_replacer({
    'aux_buffer_list': self.aux_buffer_list,
    'max_buffer_num': self.max_buffer_num,
    'est_key': est_key,
    'est_spk_emb': est_spk_emb,
    'est_emo_emb': est_emo_emb,
    'est_wav': est,
    'est_emotion': est_emo_label,
    'spk_sim_matrix': self.spk_sim_matrix,
    'emo_sim_matrix': self.emo_sim_matrix,
    ...
})
```

`DefaultReplacer` 做两件事：

1. 如果 bank 没满，直接 add。
2. 如果 bank 满了，计算已有条目的冗余分数，删除最冗余的条目，再决定是否 replace。

这对应论文里的 **Memory Curator**。

---

## 5. 训练代码和论文 Stage-II 的对应关系

论文里 Stage-II loss 是：

$$
L_{\mathrm{total}}
=
\frac{1}{B \cdot N}
\sum_{b=1}^{B}
\sum_{n=1}^{N}
\mathrm{Loss}(\hat{s}_{b,n}, s_{b,n})
$$

代码中 `SequentialTar_Model.forward()` 如果传入了 `label`，会在最后计算：

```python
sisdrloss = batchMean_sisnrLoss(est_list, label)
result['loss_dict'] = {
    'total_loss': sisdrloss,
    'sisdr_loss': sisdrloss,
}
```

`trainer_evo.py` 中调用：

```python
model_output = self.model(mixture, embd, label=source)
loss_dict = model_output['loss_dict']
loss = loss_dict['total_loss']
loss.backward()
```

所以 Stage-II 训练的本质就是：

```text
对一个 speaker group 中的 N 个片段做完整 EvoTSE forward；
得到 N 个估计结果；
和 N 个 clean target 一起算 SI-SNR/SI-SDR 风格损失；
反向传播更新 backbone 参数。
```

注意：代码中的 speaker encoder 和 emotion encoder 主要用于检索和门控，不是作为主要可训练模块使用。

---

## 6. 推理代码怎么跑

推理入口是：

```bash
cd /Users/bytedance/EVO_TSE/Evo_TSE/src
bash inference.sh <dataset> <exp_name> <ckpt_name> <spk_sim_throld> <cuda_id> <id> <dump_dir>
```

README 示例参数含义：

```text
dataset          数据集名，如 wsj / esd / esd_Angry 等
exp_name         checkpoint 目录名，例如 EvoTSE/wsj
ckpt_name        checkpoint 文件名去掉 .pth.tar，例如 temp_best
spk_sim_throld   speaker similarity threshold
cuda_id          CUDA device
id               ESD 情绪条件下的分组编号
dump_dir         输出目录
```

`inference.sh` 会组装：

```text
config = chkpt/<exp_name>/config.yaml
ckpt_path = chkpt/<exp_name>/<ckpt_name>.pth.tar
mix_dir = 数据集 mixed wav 目录
spk_group_json = speaker group json
dump_dir = 输出 extracted wav 的目录
```

然后调用：

```bash
python inference.py \
  --config <config> \
  --chkpt-path <ckpt_path> \
  --mix_dir <mix_dir> \
  --spk_group_json <spk_group_json> \
  --dump_dir <dump_dir> \
  --spk_sim_throld <threshold>
```

`inference.py` 中关键流程是：

```text
读取 config
创建 model
加载 checkpoint
创建 tt_dataset_group
每次取一个 speaker group
  -> aux_wav 是该 speaker 的初始 enrollment
  -> mix_wav_list 是这个 speaker 的多个 mixture
  -> model.set_aux_buffer_id(spk_id)
  -> model(mix_wav_batch_list, aux_wav)
  -> 保存 est_list 中每个估计 wav
```

其中 `tt_dataset_group` 要求 `spk_group_json` 是这种结构：

```json
{
  "speaker_id": {
    "aux": {
      "uid": "xxx",
      "path": "/path/to/enrollment.wav"
    },
    "mix": ["mix_key_1", "mix_key_2"]
  }
}
```

`mix_dir` 中需要有：

```text
mix_key_1.wav
mix_key_2.wav
...
```

---

## 7. 数据准备脚本

`src/data_process/prepare_data.py` 用来从普通 scp 文件生成推理更方便的数据结构。

输入目录需要包含：

```text
aux.scp
mix.scp
ref.scp
spk_group.json
```

脚本会创建：

```text
output_dir/
├── aux/
├── noisy/
├── label/
└── spk_group.json
```

其中新的 `spk_group.json` 会为每个 speaker 随机选一条作为初始 enrollment，其余作为 mix list。

运行形式：

```bash
cd /Users/bytedance/EVO_TSE/Evo_TSE/src
python data_process/prepare_data.py <input_dir> --output_dir <output_dir> --seed 3407
```

---

## 8. 代码和讲解文档逐条对应

下面这张表可以直接帮助你把 `EvoTSE_summary.md` 里的思路映射到代码。

| 讲解文档中的逻辑 | 代码实现 |
|---|---|
| 固定 enrollment 不够，要变成 evolving memory | `SequentialTar_Model` 包装 `Tar_Model`，引入 `aux_buffer_list` |
| 初始 enrollment 是身份锚点 | `aux_buffer_list['init_aux']` 和 `est_aux['init']` |
| 历史可靠估计进入 bank | `DefaultReplacer` 把 `est_wav / spk_emb / emo_emb / emotion` 写入 `est_aux` |
| 当前 mixture 查询 bank | `_mix_aux_sim_vectors(mix_spk_emb, mix_emo_emb)` |
| speaker similarity 检索 | `TopKSelector` 读取 `spk_sim_vec` |
| emotion similarity 检索 | `TopKSelector` 读取 `emo_sim_vec` |
| Top-k union | `TopKSelector.forward()` 先加 emotion Top-k，再加 speaker Top-k，并去重 |
| 构造动态 enrollment | `DefaultAuxBuilder` / `SampleSegmentAuxBuilder` 拼接选中 wav |
| 用动态 enrollment 提取 | `self.tar_model(current_mix, current_aux_for_mix)` |
| 判断估计是否可靠 | `ThresholdClassifier.forward()` |
| 防止 memory poisoning | `decision_threshold` 控制是否进入 `aux_replacer` |
| bank 满了删冗余 | `DefaultReplacer` 根据 speaker / emotion 相似度 score 替换 |
| Stage-I 静态训练 | `train_normal.sh` + `trainer.py` + `tr_dataset` |
| Stage-II 序列训练 | `train_evo.sh` + `trainer_evo.py` + `tr_dataset_group` |
| 推理按 speaker group 顺序跑 | `inference.py` + `tt_dataset_group` |

---

## 9. 运行前需要特别注意的代码问题

这个仓库当前不是一个“开箱即跑”的状态，至少有几个明显问题需要处理。

### 9.1 配置里的 class path 和实际文件不一致

配置文件中写的是：

```yaml
classifier_cls: models.local.classifier_api.ThresholdClassifier
aux_builder_cls: models.local.aux_builder.SampleSegmentAuxBuilder
aux_selector_cls: models.local.aux_selector.TopKSelector
```

但仓库实际文件在：

```text
src/models/evo_comp/classifier_api.py
src/models/evo_comp/aux_builder.py
src/models/evo_comp/aux_selector.py
src/models/evo_comp/aux_replacer.py
```

`src/models/local/` 下没有这些文件。

所以配置大概率需要改成：

```yaml
classifier_cls: models.evo_comp.classifier_api.ThresholdClassifier
aux_builder_cls: models.evo_comp.aux_builder.SampleSegmentAuxBuilder
aux_selector_cls: models.evo_comp.aux_selector.TopKSelector
aux_replacer_cls: models.evo_comp.aux_replacer.DefaultReplacer
```

### 9.2 `classifier_api.py` 引用了缺失文件

`src/models/evo_comp/classifier_api.py` 中有：

```python
from .simple_binary_classifier import SimpleBinaryClassifier
```

但仓库里没有 `src/models/evo_comp/simple_binary_classifier.py`。

如果直接 import 这个文件，会报 `ModuleNotFoundError`。如果只使用 `ThresholdClassifier`，可以删除或注释掉这行 import，或者补一个对应文件。

### 9.3 推理参数 `spk_sim_throld` 目前没有真正接到模型

`inference.py` 解析了：

```python
--spk_sim_throld
```

但 `SequentialTar_Model.set_sim_throld()` 当前是空函数：

```python
def set_sim_throld(self, sim_throld):
    pass
```

而 `inference.py` 也没有真正调用它。因此实际阈值主要来自 config 里的：

```yaml
classifier_cfg:
    decision_threshold: 0.75
```

如果你想让命令行里的 `spk_sim_throld` 生效，需要把它传给 `ThresholdClassifier.decision_threshold`，或者实现 `set_sim_throld()` 并在 inference 中调用。

### 9.4 `compute_sisdr.py` 里有函数名错误

`src/data_process/compute_sisdr.py` 中定义的是：

```python
compute_sisnr(...)
```

但后面 `_compute_sisdr_single()` 调的是：

```python
compute_sisdr(...)
```

这个函数在文件里没有定义，运行评测脚本时会报错。`compute_sisdr_wsj.py` 也有类似问题。

### 9.5 `compute.sh` 使用作者机器上的绝对路径

`src/data_process/compute.sh` 中调用的是：

```bash
python /home/node50_ssd/Anonymous/TSE_models/toolkit/data_filter_tse/compute_sisdr.py
```

这不是仓库内的相对路径。在本机运行需要改成当前仓库里的脚本路径。

### 9.6 依赖文件名拼写是 `reqirement.txt`

README 写的是：

```bash
pip install -r reqirement.txt
```

这个文件在 `src/reqirement.txt`，拼写不是常见的 `requirements.txt`。另外它是一份较大的 pip freeze，包含很多可能和本机 CUDA / Python 版本绑定的包。建议单独建环境后再装。

---

## 10. 建议的阅读顺序

如果你想真正读懂这个项目，不建议从 `train.py` 开始硬读。建议按下面顺序：

1. 先读 `EvoTSE_summary.md`，理解为什么需要 bank。
2. 读 `src/models/model_USEF_TFGridNet.py`，知道 backbone 怎么从 `(mix, aux)` 输出 `est`。
3. 读 `src/models/model_USEF_TF_Chain.py` 的 `SequentialTar_Model.__init__()`，看 bank 和组件怎么初始化。
4. 读 `SequentialTar_Model.forward()`，这是整个项目最核心的 evolving loop。
5. 读 `src/models/evo_comp/aux_selector.py`，理解检索。
6. 读 `src/models/evo_comp/aux_builder.py`，理解动态 enrollment 拼接。
7. 读 `src/models/evo_comp/classifier_api.py`，理解可靠性过滤。
8. 读 `src/models/evo_comp/aux_replacer.py`，理解 bank 满了怎么替换。
9. 读 `src/dataset/data_group.py`，理解 Stage-II 训练样本为什么是 group。
10. 最后读 `train.py`、`trainer_evo.py`、`inference.py`，把训练和推理入口串起来。

---

## 11. 用一句话总结代码实现

这个项目的代码把论文中的 EvoTSE 实现成了一个 `SequentialTar_Model`：

```text
它内部有一个普通 Tar_Model 负责真正提取语音；
外部维护 aux_buffer_list 作为 memory bank；
每个片段先用 mixture embedding 查询 bank；
再把检索到的历史语音拼成动态 enrollment；
然后调用 Tar_Model 提取目标；
最后用 speaker similarity 判断是否把新估计写回 bank。
```

因此，看这个项目时最重要的不是先盯着 TF-GridNet 细节，而是先抓住这条闭环：

```text
retrieve from bank
  -> build dynamic enrollment
  -> extract target
  -> verify estimate
  -> update / replace bank
  -> next segment
```

这条闭环就是论文里 **Evolving Enrollment** 的代码实现。
