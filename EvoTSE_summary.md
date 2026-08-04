# EvoTSE 论文讲解笔记

论文：**EvoTSE: Evolving Enrollment for Target Speaker Extraction**  
arXiv：2604.06810v2  
主题：目标说话人提取、动态 enrollment、speaker confusion、memory bank、自演化推理

---

## 1. 先抓住整篇论文的主线

这篇论文不是简单提出几个模块，也不是单纯换了一个更强的语音分离网络。它真正想解决的是一个推理范式问题：

> 传统 Target Speaker Extraction 把 enrollment 当成固定不变的参考，但长音频里的目标说话人声音状态会变化，所以系统应该在推理过程中不断更新目标说话人的参考信息。

传统 TSE 的形式是：

$$
\hat{s}_n = F(x_n, r)
$$

其中：

- $x_n$ 是第 $n$ 个混合语音片段。
- $r$ 是初始 enrollment，也就是目标说话人的参考语音。
- $\hat{s}_n$ 是模型提取出来的目标说话人语音。

这个公式背后有一个很强的假设：**一个固定的 enrollment $r$ 足够代表目标说话人在整个会话中的声音。**

EvoTSE 认为这个假设不可靠。它把 TSE 改成：

$$
\hat{s}_n = F(x_n, r, M_{n-1})
$$

这里多出来的 $M_{n-1}$ 就是 memory bank，里面存的是前面片段中模型认为可靠的目标说话人历史估计。

所以 EvoTSE 的核心变化是：

$$
\text{fixed enrollment}
\quad \Longrightarrow \quad
\text{evolving speaker memory}
$$

也就是说，系统一开始只知道目标说话人“最初那段 enrollment 的声音”，但随着推理进行，它会逐渐积累目标说话人在不同情绪、不同发声力度、不同声学状态下的语音片段。后面再遇到新片段时，它不再死盯初始 enrollment，而是从历史 bank 中找最适合当前片段的参考信息。

---

## 2. 任务是什么：Target Speaker Extraction

Target Speaker Extraction，简称 TSE，中文可以理解为“目标说话人提取”。

它的任务是：给定一段多人混合语音 $x$，再给一段目标说话人的参考语音 $r$，模型需要从混合语音中提取出目标说话人的声音。

最基本形式是：

$$
\hat{s} = F(x, r)
$$

其中：

- $x$：混合语音，里面有目标说话人，也有干扰说话人。
- $r$：目标说话人的 enrollment/reference。
- $\hat{s}$：模型提取出的目标说话人语音。

这和普通盲源分离不同。盲源分离只知道混合语音，不知道用户想要谁；TSE 有目标说话人的参考音频，所以任务更具体：**不是把所有人都分出来，而是只抽取指定的那个人。**

论文中的简化混合语音模型是：

$$
x(t) = s(t) + v(t)
$$

其中 $s(t)$ 是目标说话人，$v(t)$ 是干扰说话人。论文把场景简化为无混响、无噪声、单个干扰者，是为了更集中地分析 speaker confusion，而不是说真实场景没有噪声和混响。

---

## 3. 为什么固定 enrollment 会出问题

传统 TSE 把每个片段都当成独立样本处理：

$$
\hat{s}_1 = F(x_1, r), \quad
\hat{s}_2 = F(x_2, r), \quad
\ldots, \quad
\hat{s}_N = F(x_N, r)
$$

这里的问题是：所有片段都使用同一个 $r$。

如果目标说话人的声音状态一直稳定，这样做没太大问题。但真实长音频中，同一个人的声音会变：

- 平静变成愤怒。
- 低声变成高声。
- 情绪从 happy 变成 sad。
- 语速、音高、能量都发生变化。

于是会出现一个不匹配：

```text
目标说话人的当前声音是动态变化的
但系统使用的参考 enrollment 是静态不变的
```

这个不匹配会导致 speaker confusion。直观地说，模型每次都在问：

> 当前混合语音里，谁更像初始 enrollment？

如果当前目标说话人已经和初始 enrollment 差别很大，而干扰说话人反而更像初始 enrollment，模型就可能抽错人。

所以论文的动机不是“再设计一个更强的分离器”，而是：

> 让 enrollment 不再是固定的一段音频，而是随着推理过程逐步演化。

---

## 4. 为什么自然会想到 memory bank

如果固定 enrollment 不够，那么最直接的问题是：

> 新的参考信息从哪里来？

EvoTSE 的答案是：从模型自己已经处理过的历史片段中来。

假设模型已经处理了前面若干片段。如果某些片段提取得比较可靠，那么这些提取结果本身就是目标说话人的新参考语音。它们可能比初始 enrollment 更接近当前会话里的目标状态。

所以系统维护一个 memory bank：

$$
M_{n-1} = \{m_1, m_2, \ldots, m_{|M|}\}
$$

这个 bank 的意义不是“缓存数据”这么简单，而是维护一个逐渐丰富的目标说话人画像：

```text
一开始：
只知道目标说话人大概像初始 enrollment。

处理一段时间后：
知道目标说话人在平静、愤怒、悲伤、高声、低声等状态下分别是什么样。
```

这就是 EvoTSE 中 bank 的根本目的：**把目标说话人的参考信息从单点变成一个可演化的集合。**

---

## 5. 推理时到底怎么维护 bank

理解 EvoTSE，最重要的是理解推理过程。它是一个顺序闭环，而不是一次性前向计算。

假设长音频被切成：

$$
X = \{x_1, x_2, \ldots, x_N\}
$$

推理时按时间顺序处理这些片段。

### 5.1 第一步：从初始 enrollment 开始

一开始系统只有初始 enrollment $r$，bank 为空或只含少量初始信息。处理第一个片段时，基本只能依赖 $r$：

$$
\hat{s}_1 = F(x_1, r)
$$

得到 $\hat{s}_1$ 后，系统不会立刻把它放进 bank，因为它可能是错的。如果第一步抽错人，然后把错误结果存进去，后面会被错误记忆带偏。

所以第一步提取后必须做可靠性判断。

### 5.2 第二步：判断当前估计能不能进 bank

对新估计 $\hat{s}_n$，系统计算它和当前 bank 中已有条目的最大说话人相似度：

$$
c_n =
\max_{m \in M_{n-1}}
\mathrm{sim}
\left(
E_{\mathrm{spk}}(\hat{s}_n),
E_{\mathrm{spk}}(m)
\right)
$$

如果：

$$
c_n > \tau
$$

就认为 $\hat{s}_n$ 和历史中已确认的目标说话人足够相似，可以加入 bank：

$$
M_n =
\begin{cases}
M_{n-1} \cup \{\hat{s}_n\}, & c_n > \tau \\
M_{n-1}, & c_n \leq \tau
\end{cases}
$$

这一步的目的很明确：**防止 memory poisoning。**

如果错误提取结果进入 bank，后面检索时可能把错误结果当作目标参考，造成错误循环。所以 EvoTSE 不是“把所有历史结果都存起来”，而是“只存高置信度历史结果”。

### 5.3 第三步：处理新片段时，从 bank 里找最相关历史

到了第 $n$ 个片段，系统已经有了历史 bank。此时不应该直接把整个 bank 都喂给模型，因为 bank 中可能有很多状态：

```text
平静语音
愤怒语音
悲伤语音
高声语音
低声语音
```

当前片段可能只和其中一部分相关。比如当前目标说话人是愤怒状态，那么最有用的是历史中愤怒或接近愤怒的目标语音，而不是所有历史片段。

因此 EvoTSE 做 Top-k 检索，找出与当前片段最相关的历史条目：

$$
M_k = \{m_1, m_2, \ldots, m_k\}
$$

### 5.4 第四步：用检索结果构造动态 enrollment

检索到历史片段后，系统把它们和初始 enrollment 拼接：

$$
r_n = \mathrm{Concat}(r, m_1, m_2, \ldots, m_k)
$$

然后用这个动态 enrollment 做提取：

$$
\hat{s}_n = F_{\theta}(x_n, r_n)
$$

这里有一个很重要的设计：**初始 enrollment $r$ 仍然保留。**

原因是 $r$ 是身份锚点。如果完全依赖历史估计，一旦 bank 早期被污染，系统可能逐渐漂移到干扰说话人。保留初始 enrollment，相当于始终提醒模型：

> 目标说话人最初是这个人，不要完全被后续历史带跑。

所以动态 enrollment 中两部分信息的作用不同：

```text
初始 enrollment r：
稳定身份锚点，防止目标身份跑偏。

检索出的历史片段 m_1...m_k：
补充当前声学状态，让参考语音更贴近当前片段。
```

### 5.5 第五步：bank 满了以后删冗余信息

bank 不能无限增长。否则推理会越来越慢，而且里面会有大量重复片段。

论文限制 bank 的最大容量为 $|M|_{\max}$。如果 bank 满了，新可靠片段要进来，就删除最冗余的旧条目。

冗余度定义为：

$$
\Omega_i =
\frac{1}{|M|_{\max} - 1}
\sum_{j \neq i}
\left[
  \mathrm{sim}\left(E_{\mathrm{spk}}(m_i), E_{\mathrm{spk}}(m_j)\right)
  + \alpha \cdot
  \mathrm{sim}\left(E_{\mathrm{emo}}(m_i), E_{\mathrm{emo}}(m_j)\right)
\right]
$$

如果某个 $m_i$ 和其他很多条目都很像，它的信息就不独特，会被优先删除。

这一步的目的不是单纯节省空间，而是让 bank 尽量覆盖目标说话人的多种状态：

```text
不理想的 bank：
64 段几乎一样的平静语音。

理想的 bank：
平静、愤怒、悲伤、高声、低声等多种状态都有代表片段。
```

---

## 6. 检索为什么要看 speaker 和 emotion 两条线

推理过程中有一个关键问题：

> 当前片段应该从 bank 里找哪些历史片段？

如果只看 speaker identity，系统只能回答“是不是同一个人”。但 EvoTSE 要解决的问题不只是身份识别，而是同一个人的声学状态变化。

比如 bank 里有目标说话人的平静、愤怒、悲伤语音。当前片段是愤怒状态。如果只看 speaker similarity，可能检索到很多“确实是同一个人，但状态不匹配”的平静语音。这样对当前片段帮助有限。

所以论文同时使用两路检索：

1. 用 ECAPA-TDNN 提取 speaker embedding，找身份相似的历史片段。
2. 用 Emotion2vec 提取 emotion embedding，找情绪或声学状态相似的历史片段。

检索概率可以写成：

$$
p_{\mathrm{attr}}(m \mid x_n)
=
\frac{
  \exp\left(\mathrm{sim}(E_{\mathrm{attr}}(x_n), E_{\mathrm{attr}}(m))\right)
}{
  \sum_{m_j \in M_{n-1}}
  \exp\left(\mathrm{sim}(E_{\mathrm{attr}}(x_n), E_{\mathrm{attr}}(m_j))\right)
}
$$

其中 $\mathrm{attr}$ 可以是 $\mathrm{spk}$ 或 $\mathrm{emo}$。

两路各取 Top-k：

$$
M_{\mathrm{spk}} = \mathrm{TopK}_{\mathrm{spk}}(M_{n-1}, x_n)
$$

$$
M_{\mathrm{emo}} = \mathrm{TopK}_{\mathrm{emo}}(M_{n-1}, x_n)
$$

最后取并集：

$$
M_k = M_{\mathrm{spk}} \cup M_{\mathrm{emo}}
$$

这样做的直觉是：

```text
speaker 检索：
保证找的是目标说话人相关历史。

emotion 检索：
保证找的是当前声学状态相近的历史。
```

也就是说，EvoTSE 不只是问“是不是同一个人”，还问“是不是这个人在当前类似状态下的声音”。

---

## 7. 为什么不直接用整个 bank

一个容易想到的替代方案是：既然 bank 里都是目标说话人的历史，那干脆全部拼上。

论文实验说明这样不好。原因有两个：

第一，整个 bank 中有很多与当前片段不相关的状态。当前目标说话人如果是愤怒状态，平静和悲伤状态的大量历史片段可能反而干扰模型判断。

第二，bank 并不保证绝对干净。即使有 reliability filtering，也可能有轻微伪影、残留干扰或低质量估计。全量使用会把这些噪声一起带进 enrollment。

所以 EvoTSE 强调的是 **local relevant context**，即只取当前最相关的一小部分历史，而不是全局聚合整个历史。

论文在 ESD-test 上的检索数量消融也支持这一点：

$$
\begin{array}{c|c|c}
k & \text{SI-SDRi} & \text{NSR} \\
\hline
1 & 10.09\,\mathrm{dB} & 9.6\% \\
3 & 10.73\,\mathrm{dB} & 8.1\% \\
12 & 11.63\,\mathrm{dB} & 5.9\% \\
24 & 11.34\,\mathrm{dB} & 6.4\% \\
64 & 9.09\,\mathrm{dB} & 11.6\%
\end{array}
$$

可以看到，$k=1$ 已经明显超过 static baseline，$k=12$ 或 $k=24$ 较好，但 $k=64$ 反而下降。这说明：**历史信息有用，但不是越多越好，关键是相关。**

---

## 8. 训练为什么要专门设计

到这里为止，我们讲的是推理。现在要看训练。

如果只看推理，似乎可以直接拿一个训练好的 TSE 模型，然后在外面套一个 bank 机制。但论文发现这样不行，原因是训练和推理分布不一致。

传统训练时，enrollment 通常是干净真实语音：

$$
\text{training enrollment} = \text{clean target speech}
$$

但 EvoTSE 推理时，动态 enrollment 中的历史片段来自模型自己的输出：

$$
\text{inference enrollment} = \text{estimated speech with artifacts}
$$

这些估计语音可能包含：

- 神经网络伪影。
- 轻微失真。
- 残留干扰说话人。
- 频谱细节损失。

所以如果模型训练时只见过干净 enrollment，推理时突然让它使用带伪影的自生成 enrollment，它可能不适应。

这就是为什么 EvoTSE 需要 **Artifact-aware Learning**。

---

## 9. 训练究竟怎么做

训练分两阶段。理解这两阶段时，不要把它看成简单 fine-tuning，而要看成“先学会基本提取，再学会在自演化闭环里工作”。

### 9.1 Stage I：先训练一个普通 TSE 模型

第一阶段就是标准静态训练：

$$
\hat{s} = F(x, r)
$$

这个阶段的目的很朴素：先让 backbone 学会根据混合语音和 enrollment 提取目标说话人。

如果没有这个基础能力，后面的 bank 也无从谈起。因为 bank 里的历史估计本身来自模型输出，模型一开始必须能提取出还不错的目标语音。

### 9.2 Stage II：按序列模拟 EvoTSE 推理

第二阶段才是 EvoTSE 的关键。训练样本不再是单个独立三元组，而是一组连续片段：

$$
\begin{aligned}
\text{initial enrollment} &: r \\
\text{mixtures} &: \{x_1, x_2, \ldots, x_N\} \\
\text{targets} &: \{s_1, s_2, \ldots, s_N\}
\end{aligned}
$$

训练时按顺序处理：

```text
处理 x_1，得到估计 s_hat_1
判断并更新 memory
处理 x_2，从 memory 检索历史，构造动态 enrollment
得到估计 s_hat_2
继续更新 memory
...
处理 x_N
```

也就是说，Stage II 在训练中模拟推理时的 evolving loop。这样模型会在训练阶段就见到“由自己历史输出构造的 enrollment”，从而适应这些带伪影的参考语音。

整体 loss 对整组序列求平均：

$$
L_{\mathrm{total}}
=
\frac{1}{B \cdot N}
\sum_{b=1}^{B}
\sum_{n=1}^{N}
\mathrm{Loss}\left(\hat{s}_{b,n}, s_{b,n}\right)
$$

这里 $B$ 是 batch size，$N$ 是序列长度。

### 9.3 Stage II 的本质

Stage II 解决的是训练-推理不一致：

```text
没有 Stage II：
训练时只见干净 enrollment；
推理时却要用模型自己生成的带伪影 enrollment。

有 Stage II：
训练时就模拟 evolving inference；
模型学会从不完美 enrollment 中提取稳定身份线索。
```

论文消融证明这一点非常关键：

| 方法 | SI-SDRi | NSR | SI-SDRiC |
|---|---:|---:|---:|
| Static | 2.09 | 23.9% | 13.37 |
| EvoTSE w/o FT | 1.55 | 30.2% | 13.10 |
| EvoTSE w/ FT | 10.73 | 8.1% | 13.45 |

如果没有 Stage-II fine-tuning，EvoTSE 甚至比 static 更差。这说明 bank 机制不是简单外挂，模型必须被训练成能适应这个闭环。

---

## 10. 把训练和推理连起来看

EvoTSE 的完整逻辑可以这样理解：

```text
Stage I：
先训练一个能做普通 TSE 的 backbone。

Stage II：
用序列数据模拟推理过程，让模型适应动态 enrollment 和自生成历史片段。

Inference：
按时间顺序处理长音频；每一步检索 bank、构造动态 enrollment、提取目标语音、验证可靠性、更新 bank。
```

更具体地说，推理闭环是：

```text
当前片段 x_n
  -> 用 x_n 查询 memory bank
  -> 检索 speaker / emotion 相关的历史片段
  -> 拼接初始 enrollment 和检索结果，得到 r_n
  -> 用 r_n 提取目标语音 s_hat_n
  -> 判断 s_hat_n 是否可靠
  -> 可靠则进入 bank
  -> bank 满了则删除最冗余条目
  -> 处理下一个片段
```

这就是论文题目中 **Evolving Enrollment** 的含义：enrollment 不再是一段固定音频，而是一个随着会话推进不断被检索、过滤、扩展和压缩的动态记忆。

---

## 11. 实验在验证什么

实验不是孤立数字，而是在验证上面的每一步设计是否必要。

### 11.1 主实验：动态 bank 是否真的减少抽错人

最关键场景是 WSJ 训练、ESD 测试。这个设置是 OOD，因为训练语音较标准，测试语音有明显情绪变化。

| 方法 | SI-SDRi | NSR | SI-SDRiC |
|---|---:|---:|---:|
| USEF-TFGridNet Static | 2.09 dB | 23.9% | 13.37 dB |
| EvoTSE k=3 | 10.73 dB | 8.1% | 13.45 dB |
| EvoTSE k=24 | 11.34 dB | 6.4% | 13.59 dB |

这里最重要的是 NSR 从 $23.9\%$ 降到 $8.1\%$ 或 $6.4\%$。NSR 可以近似看作 speaker confusion 的比例，所以这个结果说明 EvoTSE 主要改善的是“抽对人”。

同时 SI-SDRiC 基本不变。这说明当模型已经抽对人时，backbone 的分离质量没有本质变化。EvoTSE 的收益主要来自动态 enrollment 降低 speaker confusion，而不是 separator 本身突然变强。

### 11.2 初始 enrollment 变差时，bank 是否能修正

论文按初始 enrollment 的情绪拆分 ESD 测试集。结果显示，static baseline 对初始情绪很敏感，而 EvoTSE 稳定得多。

| 初始情绪 | Static SI-SDRi | Static NSR | EvoTSE SI-SDRi | EvoTSE NSR |
|---|---:|---:|---:|---:|
| Angry | -0.39 | 28.0% | 11.24 | 6.7% |
| Happy | -1.17 | 29.5% | 10.26 | 8.7% |
| Neutral | 5.90 | 16.6% | 10.43 | 8.9% |
| Sad | 6.21 | 16.6% | 10.86 | 8.2% |
| Surprise | -0.07 | 28.5% | 10.84 | 7.6% |

这验证了 bank 的一个核心价值：即使一开始的 enrollment 不理想，系统也可以通过后续可靠历史逐步修正目标说话人画像。

### 11.3 为什么不能无脑更新 bank

阈值 $\tau$ 的实验验证了 reliability filtering 的必要性。

$$
\begin{array}{c|c|c}
\tau & \text{SI-SDRi} & \text{NSR} \\
\hline
0.0 & 1.03\,\mathrm{dB} & 26.8\% \\
0.5 & 10.73\,\mathrm{dB} & 8.1\% \\
1.0 & 2.09\,\mathrm{dB} & 23.9\%
\end{array}
$$

当 $\tau=0$ 时，所有估计都进入 bank，性能很差，说明 memory poisoning 真实存在。

当 $\tau=1$ 时，几乎不接受新片段，系统退化成 static baseline。

当 $\tau=0.5$ 时，既能接收有用新信息，又能过滤明显错误，效果最好。

### 11.4 为什么动态检索比多个静态 enrollment 更有效

论文还比较了多 enrollment 和 EvoTSE。

| Enrollment 类型 | SI-SDRi | NSR | SI-SDRiC |
|---|---:|---:|---:|
| Static | 2.09 | 23.9% | 13.37 |
| Multiple k=24 | 5.59 | 17.0% | 13.88 |
| EvoTSE k=24 | 11.34 | 6.4% | 13.59 |
| Oracle Label | 14.95 | 0.1% | 14.97 |

多个静态 enrollment 有帮助，但远不如 EvoTSE。这说明问题不只是“参考语音数量太少”，而是“参考语音必须和当前片段相关”。动态检索比随机拼多个参考更有效。

---

## 12. 这篇论文真正证明了什么

可以把结论压缩成三句话。

第一，TSE 在长音频和情绪变化场景中的主要瓶颈之一是 speaker confusion，而不只是分离网络重建质量。

第二，固定 enrollment 是 speaker confusion 的重要来源，因为它无法覆盖目标说话人的动态声学变化。

第三，一个有效的 evolving TSE 系统必须同时满足三件事：

```text
能积累历史：
用 memory bank 保存可靠目标说话人历史片段。

能选择历史：
只检索当前最相关的 speaker / emotion 上下文。

能控制风险：
用可靠性过滤和 artifact-aware training 防止错误累积和训练推理不一致。
```

---

## 13. 优点和局限

### 优点

EvoTSE 的优点是思路很贴近真实部署。长音频里，目标说话人的声音状态确实会变化，固定 enrollment 很容易不够用。EvoTSE 把目标说话人参考从单段音频扩展成动态 memory，这是一个很自然也很有效的方向。

它还不依赖额外人工标注的 enrollment，而是从模型自己的高置信度历史估计中更新。并且它不是绑定某个特定 separator 的结构创新，而更像一个可以加到现有 TSE backbone 上的推理框架。

### 局限

它的代价也明显。推理时要维护 bank，要跑 speaker encoder 和 emotion encoder，还要做 Top-k 检索，因此会增加计算和延迟。

另外，可靠性阈值 $\tau$ 很关键。阈值太低会污染 memory，太高又退化成 static。不同数据集和模型下，阈值是否稳定还需要进一步验证。

还有一点是，论文主要在两人、无噪声、无混响的简化设置下分析 speaker confusion。真实场景中可能有多干扰者、噪声、混响、目标说话人间歇出现等问题，这些都需要进一步实验。

---

## 14. 最后用一句话总结

EvoTSE 的本质不是提出一个更复杂的分离网络，而是把 TSE 的推理方式从“固定 enrollment 的独立片段处理”改成“带 memory bank 的连续自适应跟踪”。

它让系统从：

```text
我只根据最开始那段参考音频找你。
```

变成：

```text
我先根据最开始那段参考音频认识你；
之后每当我比较确定抽到了你的声音，就把它加入记忆；
下次再找你时，我会从记忆中挑出最像当前状态的片段来辅助判断。
```

这就是 **Evolving Enrollment** 的核心含义。
