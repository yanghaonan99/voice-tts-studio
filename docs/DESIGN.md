# Voice TTS Studio — 多声源专属 TTS 炼丹与文字配音工坊设计文档

> 日期：2026-12-29  
> 位置：`D:\hn的代码仓库\voice-tts-studio`

## 1. 设计目标与复用原则
- **多声源长期复用**：所有角色声源按 `<speaker_id>`（首个示例：`yermu` 曳尔沐）独立存放在 Google Drive `MyDrive/voice_tts_studio/speakers/<speaker_id>/` 下，新增任何角色只需修改 `SPEAKER_ID`，无需改代码。
- **核心引擎**：`RVC-Boss/GPT-SoVITS`（v2 / v2Pro），支持 3～15 分钟干净干声快速微调，支持中/英/日混合及多情绪参考音热切换。
- **本地开发 + Colab Pro 算力解耦**：本地运行轻量文字配音工作室与批量导出脚本（无需本地装 PyTorch/CUDA）；Colab Pro 负责数据清洗、微调炼丹和异步推理。

## 2. 针对实战 TTS 坑的 6 项内置护栏
1. **声纹相似度 + 音高双重过滤**（`01_prepare_dataset.ipynb`）：先由用户选 1 条 100% 纯净的目标角色锚点句，再计算全部切片与锚点句的声纹余弦相似度，同时剔除男声、其他女声与残余技能特效音。
2. **发音规范化词典**（`core/text_normalizer.py` + `data/pronunciation_dict.json`）：合成前自动替换多音字、二游专有名词与符号（如 `薄暮区 → 博暮区`、`360° → 三百六十度`），支持在网页端实时编辑和预览读音文本。
3. **防过拟合微调 + 盲听对比**（`02_train_gpt_sovits.ipynb`）：保守小数据集超参（GPT 10–15 epoch、SoVITS 8 epoch），训练前先出 v2Pro 零样本基线，训练后自动用多轮次权重同句合成供用户盲听挑出最稳版本。
4. **多情绪参考音管理（`refs/`）**：每个声源独立维护多条 4～8 秒高纯净情绪参考音（如 `normal` 俏皮、`troll` 嘲讽、`excited` 惊喜）及精确台词文本。
5. **长文本智能切句 + 统一响度后处理**（`core/audio_post.py`）：长段视频旁白按标点分段合成并自然停顿拼接，全部音频经 FFmpeg `loudnorm` 统一响度（默认 `-16 LUFS`），支持导出 `.wav / .mp3 / .opus`。
6. **Colab 与 Windows 网络韧性**：3GB 预训练底模持久化缓存到 Google Drive（软链接秒挂载）；跳过 Colab 冲突依赖（`torch/protobuf`）、禁用 `USE_TF=0`；本地客户端内置 Windows 代理直连/代理双回退与 Cloudflare 断连自动重试。

## 3. Google Drive 持久化目录规范
```text
/content/drive/MyDrive/voice_tts_studio/
├── pretrained_models/             # GPT-SoVITS 预训练底模持久化缓存（软链接复用）
├── hf_cache/                      # HuggingFace / Whisper / SpeechBrain 缓存
└── speakers/
    └── <speaker_id>/              # 例如 yermu
        ├── profile.json           # 角色显示名、默认权重、默认参考音配置
        ├── raw/                   # 原始拉取音频与 Demucs 分离产物
        ├── dataset/               # 清洗后的 3-10s wav 切片 + list.txt
        ├── refs/                  # 精选情绪参考音 (normal.wav, troll.wav ...) + refs.json
        └── weights/               # 微调产出的 gpt.ckpt + sovits.pth
```
