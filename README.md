# 🎙️ Voice TTS Studio · 多声源专属 TTS 炼丹与文字配音工坊

一套可长期复用的**多角色专属 TTS 微调与文字配音系统**（基于 **GPT-SoVITS v2/v2Pro + Google Colab Pro**），既能在本地网页随时输入文字/大段视频旁白生成专属语音，也能一键给静态网页小游戏（如 `nte-tuxun` 的曳尔沐小助手）批量导出超轻离线语音包。

---

## 核心特性

- **多声源长期复用**：所有角色按 `<speaker_id>`（首个示例：`yermu` 曳尔沐）独立存在 Google Drive，以后想练任何新角色只需改一个 ID，全部流程直接复用。
- **声纹相似度提纯**：`01_prepare_dataset.ipynb` 内置 Demucs 去 BGM + Whisper 自动切句 + **Resemblyzer 声纹余弦相似度过滤**，从混杂男声/其他女声/音效的视频中一键提纯目标角色干声。
- **防过拟合微调 + 盲听选优**：`02_train_gpt_sovits.ipynb` 默认小数据集保守超参，3GB 预训练底模持久化缓存到 Google Drive 软链接秒挂，并自动提供多轮次权重 + 零样本同句盲听对比。
- **本地文字配音工作室**：内置**二游专有名词发音词典**（如 `薄暮区 → 博暮区`、`360° → 三百六十度`）、长旁白智能按标点分段、FFmpeg 统一响度（`-16 LUFS`）与 WAV / MP3 / Opus 导出。
- **一键批量导包**：支持通用 JSON/CSV 批量配音（含断点续传），以及 `scripts/export_nte_tuxun_pack.py` 直接读取 `nte-tuxun/data/spots.json` 生成整套曳尔沐提示语音包。

---

## 快速上手（3 步走完）

### 第 1 步：本地安装轻量依赖并启动网页工作室（不需要本地装 PyTorch / CUDA）

```powershell
cd D:\hn的代码仓库\voice-tts-studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/run_web.py
```

浏览器打开 `http://127.0.0.1:8010`（默认 Mock 模式，不连 Colab 也能先体验读音词典预览、切句和导出流程）。

### 第 2 步：在 GitHub 建新仓库并推送（供 Colab 一键打开）

在 GitHub 新建空仓库 `voice-tts-studio` 后执行：

```powershell
git remote add origin https://github.com/yanghaonan99/voice-tts-studio.git
git push -u origin main
```

推送完后，直接按顺序点击下方链接在 **Google Colab Pro（L4 / T4 GPU）** 打开 3 份 Notebook：
1. 🧹 [01 · 清洗素材 & 声纹提纯曳尔沐干声 (`01_prepare_dataset.ipynb`)](https://colab.research.google.com/github/yanghaonan99/voice-tts-studio/blob/main/notebooks/01_prepare_dataset.ipynb)（已预设 `BV1Euxf6aE4S/?p=4`）
2. 🔥 [02 · 微调专属权重 & 盲听挑最优版 (`02_train_gpt_sovits.ipynb`)](https://colab.research.google.com/github/yanghaonan99/voice-tts-studio/blob/main/notebooks/02_train_gpt_sovits.ipynb)
3. 🚀 [03 · 启动云端文字配音算力 (`03_colab_tts_worker.ipynb`)](https://colab.research.google.com/github/yanghaonan99/voice-tts-studio/blob/main/notebooks/03_colab_tts_worker.ipynb) → 复制 `WORKER_URL` 与 `WORKER_TOKEN` 粘贴到本地网页右上角「Colab 算力设置」即可！

### 第 3 步：一键批量导出 `nte-tuxun` 曳尔沐语音包

```powershell
# 先预览会生成哪些台词（不消耗算力）
python scripts/export_nte_tuxun_pack.py --dry-run

# 连上 Colab Pro 后正式批量合成超轻 Opus 语音包（支持断线断点续传）
python scripts/export_nte_tuxun_pack.py --speaker yermu --format opus
```

---

## 运行自动化测试

```powershell
pytest -v
```
