<p align="center">
<a href="https://github.com/nari-labs/dia">
<img src="./dia/static/images/banner.png">
</a>
</p>
<p align="center">
<a href="https://tally.so/r/meokbo" target="_blank"><img alt="Static Badge" src="https://img.shields.io/badge/Join-Waitlist-white?style=for-the-badge"></a>
<a href="https://discord.gg/bJq6vjRRKv" target="_blank"><img src="https://img.shields.io/badge/Discord-Join%20Chat-7289DA?logo=discord&style=for-the-badge"></a>
<a href="https://github.com/nari-labs/dia/blob/main/LICENSE" target="_blank"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=for-the-badge" alt="LICENSE"></a>
</p>
<p align="center">
<a href="https://huggingface.co/nari-labs/Dia-1.6B-0626"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-lg-dark.svg" alt="Model on HuggingFace" height=42 ></a>
<a href="https://huggingface.co/spaces/nari-labs/Dia-1.6B"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-lg-dark.svg" alt="Space on HuggingFace" height=38></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

Dia 是由 Nari Labs 打造的 16 亿（1.6B）参数文本转语音模型。

**更新 🤗(06/27)**：Dia 现已正式接入 [Hugging Face Transformers](https://github.com/huggingface/transformers)！

**更新 🚀(11/19)**：Dia2 已在 GitHub 与 Hugging Face 正式发布（[链接](https://github.com/nari-labs/dia2)）！

Dia **可直接根据对话文本生成极具真实感的语音对话**。支持以参考音频作为条件输入，从而灵活控制情绪与语气。该模型还能生成非语言副语言表达，例如笑声、咳嗽、清嗓等。

为加速社区研究，Nari Labs 开源了预训练模型权重与推理代码。模型权重托管于 [Hugging Face](https://huggingface.co/nari-labs/Dia-1.6B-0626)。当前模型仅支持英文语音生成。

官方还提供了[演示页面](https://yummy-fir-7a4.notion.site/dia)，展示与 [ElevenLabs Studio](https://elevenlabs.io/studio) 和 [Sesame CSM-1B](https://github.com/SesameAILabs/csm) 的效果对比。

- 官方已上线 ZeroGPU Space 在线体验，点击[此处](https://huggingface.co/spaces/nari-labs/Dia-1.6B-0626)即可试用。感谢 Hugging Face 团队的大力支持 :)
- 欢迎加入 [Discord 服务器](https://discord.gg/bJq6vjRRKv) 获取社区支持并抢先体验新特性。
- 体验更大规模版本的 Dia：生成趣味对话、混剪创作并与好友分享。🔮 欢迎加入[候补名单 (Waitlist)](https://tally.so/r/meokbo) 申请抢先体验。

## 生成规范与技巧

- 控制输入文本长度适中：
    - 过短的输入（对应不足 5 秒音频）听起来会不够自然；
    - 过长的输入（对应超过 20 秒音频）会导致语速异常加快。
- 请节制使用 README 中列出的非语言标签。过度使用或使用未列出的标签可能会产生异常音频伪影。
- 输入文本必须始终以 `[S1]` 开头，并在 `[S1]` 与 `[S2]` 之间严格交替（例如连续出现 `[S1]`... `[S1]`... 效果不佳）。
- 使用音频提示词（语音克隆）时，请严格遵循以下说明：
    - 在待生成文本之前，先附上待克隆参考音频对应的文字稿。
    - 文字稿必须正确标注 `[S1]`、`[S2]` 说话人标签（即单说话人为 `[S1]`...，双说话人为 `[S1]`... `[S2]`...）。
    - 参考音频时长建议控制在 5~10 秒以获得最佳效果。
        （参考换算：1 秒 ≈ 86 个 tokens）
- 在文本末尾附上 `[S1]` 或 `[S2]`（倒数第二个说话人的标签），可提升音频结尾段的音质表现。

## 快速开始

### Transformers 支持

Dia 现已提供 [Hugging Face Transformers](https://github.com/huggingface/transformers) 原生实现！请安装 `transformers` 的 `main` 分支以使用。详情请参阅 [hf.py](hf.py)。

<details>
<summary>查看详细用法</summary>

安装 `transformers` 的 `main` 分支：

```bash
pip install git+https://github.com/huggingface/transformers.git
# 或使用 uv 安装
uv pip install git+https://github.com/huggingface/transformers.git
```

运行 `hf.py`，示例代码如下：

```python
from transformers import AutoProcessor, DiaForConditionalGeneration


torch_device = "cuda"
model_checkpoint = "nari-labs/Dia-1.6B-0626"

text = [
    "[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. [S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face."
]
processor = AutoProcessor.from_pretrained(model_checkpoint)
inputs = processor(text=text, padding=True, return_tensors="pt").to(torch_device)

model = DiaForConditionalGeneration.from_pretrained(model_checkpoint).to(torch_device)
outputs = model.generate(
    **inputs, max_new_tokens=3072, guidance_scale=3.0, temperature=1.8, top_p=0.90, top_k=45
)

outputs = processor.batch_decode(outputs)
processor.save_audio(outputs, "example.mp3")
```

</details>

### 通过本仓库运行

<details>
<summary>使用 pip 安装</summary>

```bash
# 克隆本仓库
git clone https://github.com/nari-labs/dia.git
cd dia

# 可选：创建虚拟环境
python -m venv .venv && source .venv/bin/activate

# 安装 dia
pip install -e .
```

也可不克隆直接安装：

```bash
# 直接从 GitHub 安装
pip install git+https://github.com/nari-labs/dia.git
```

随后运行示例脚本：

```bash
python example/simple.py
```
</details>


<details>
<summary>使用 uv 安装</summary>

需要预先安装 [uv](https://docs.astral.sh/uv/)。

```bash
# 克隆本仓库
git clone https://github.com/nari-labs/dia.git
cd dia
```

直接运行示例脚本：

```bash
uv run example/simple.py
```

</details>

<details>
<summary>运行 Gradio 交互界面</summary>

```bash
python app.py

# 若已安装 uv
uv run app.py
```

</details>

<details>
<summary>通过 CLI 命令行运行</summary>

```bash
python cli.py --help

# 若已安装 uv
uv run cli.py --help
```

</details>

> [!NOTE]
> 该模型并未针对特定音色进行微调，因此每次运行模型生成的音色都可能不同。
> 可通过提供参考音频提示词（audio prompt）或固定随机种子（seed）来保持说话人音色一致性。

> [!IMPORTANT]
> 如使用 RTX 5000 系列 GPU，请安装 PyTorch 2.8 nightly 版本。详情请参阅 Issue [#26](https://github.com/nari-labs/dia/issues/26)。

## 核心特性

- 通过 `[S1]` 和 `[S2]` 标签生成双人对话语音
- 支持生成 `(laughs)`、`(coughs)` 等非语言声音效果
  - 模型可识别以下全部非语言标签，但部分标签可能产生预期之外的效果：
  - `(laughs), (clears throat), (sighs), (gasps), (coughs), (singing), (sings), (mumbles), (beep), (groans), (sniffs), (claps), (screams), (inhales), (exhales), (applause), (burps), (humming), (sneezes), (chuckle), (whistles)`
- 语音克隆（Voice Cloning）：详见 [`example/voice_clone.py`](example/voice_clone.py)。
  - 在 Hugging Face Space 中，上传想要克隆的参考音频，并在待合成文本前填入该音频对应的文字稿即可（请确保文字稿严格符合规定格式）。模型随后将仅输出待合成脚本对应的语音。


## 💻 硬件需求与推理速度

Dia 目前仅在 GPU 环境下完成测试（PyTorch 2.0+、CUDA 12.6）。CPU 支持将于近期补充。
首次运行时需下载 Descript Audio Codec 编解码器，耗时会稍长。

以下为 RTX 4090 上的实测推理速度基准：

| 精度 | 开启 compile 的实时率（RTF） | 关闭 compile 的实时率（RTF） | 显存占用（VRAM） |
|:-:|:-:|:-:|:-:|
| `bfloat16` | x2.1 | x1.5 | ~4.4GB |
| `float16` | x2.2 | x1.3 | ~4.4GB |
| `float32` | x1 | x0.9 | ~7.9GB |

未来还将推出量化版本。

如暂无本地 GPU 硬件条件或希望体验更大规模的模型版本，欢迎前往[此处](https://tally.so/r/meokbo)加入候补名单。

## 🪪 开源许可证

本项目基于 Apache License 2.0 许可证开源——详情请参阅 [LICENSE](LICENSE) 文件。

## ⚠️ 免责声明

本项目旨在为科研与教育用途提供高保真语音生成模型。**严禁**将本模型用于以下用途：

- **身份冒用**：未经本人许可，不得生成与真实人物相似的语音。
- **欺骗性内容**：不得使用本模型生成误导性内容（例如虚假新闻）。
- **非法或恶意用途**：不得将本模型用于违法或旨在造成伤害的活动。

使用本模型即表示使用者同意遵守相关法律规范与伦理责任。对于任何滥用行为，开发团队**概不承担任何责任**，并坚决反对将该技术用于任何违背道德伦理的场景。

## 🔭 后续规划 (TODO / Future Work)

- 支持 ARM 架构与 macOS 的 Docker 容器化部署
- 优化推理速度
- 引入模型量化以降低显存占用

## 🤝 参与贡献

研发团队规模精简，由 1 名全职研究工程师与 1 名兼职研究工程师组成，非常欢迎社区成员的任何贡献！
欢迎加入 [Discord 服务器](https://discord.gg/bJq6vjRRKv) 参与技术讨论。

## 🤗 致谢

- 感谢 [Google TPU Research Cloud 计划](https://sites.research.google/trc/about/) 提供算力资源支持。
- 本工作深受 [SoundStorm](https://arxiv.org/abs/2305.09636)、[Parakeet](https://jordandarefsky.com/blog/2024/parakeet/) 与 [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) 的启发。
- 感谢 Hugging Face 提供 ZeroGPU 算力资助。
- "Nari" 源自纯正韩语词汇，意为“百合花”。
- 感谢 Jason Y. 在数据清洗与筛选方面提供的帮助。


## ⭐ Star 增长历史

<a href="https://www.star-history.com/#nari-labs/dia&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=nari-labs/dia&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=nari-labs/dia&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=nari-labs/dia&type=Date" />
 </picture>
</a>

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月12日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
