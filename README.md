# cpu-zh-tts-bench｜不用显卡离线做中文配音（纯 CPU 可商用 3 款模型实测与一键工具）

> 公众号「**开源AI玩家**」2026-12-29 实测《不用显卡做中文配音：我测了3款可商用开源模型，速度差54倍，最快款却把英文全吞了》官方配套开源仓库。
>
> 全员 **Apache-2.0 / MIT 可商用**，无需独立显卡，普通笔记本纯 CPU 离线跑通，附 **国内镜像高速下载器** 与 **80+ 科技/程序员高频英文补丁词典（`lexicon-tech-en.txt`）**。

---

## 一、Apple M4 纯 CPU（4 线程）同台隔离实测成绩

测试环境：Apple M4（16GB），`sherpa-onnx 2.0.4`，`provider="cpu"`，独立子进程 `ru_maxrss` 测峰值内存，5 组实战文案连跑 3 次取中位耗时。

| 模型配置 | 最小部署体积 | 峰值内存 (RSS) | 4 线程速度均值 | 单线程参考 | 采样率 / 音色数 | 商用开源协议 |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Matcha-TTS 中英双语** | 125.2 MB | 330.2 MiB | **63.05×** | **51.73×** | 16 kHz / 1 女声 | **Apache-2.0** |
| **Kokoro v1.1-zh (INT8)** | 168.2 MB | 512.5 MiB | **1.64×** | 1.00× | 24 kHz / **103 音色** | **Apache-2.0** |
| **MeloTTS 中英 (FP32 推荐)** | 169.3 MB | 420.7 MiB | **3.99×** | 1.50× | 44.1 kHz / 1 女声 | **MIT** |
| **MeloTTS 中英 (INT8 慎选)** | 57.8 MB | 317.1 MiB | 1.16× | 1.01× | 44.1 kHz / 1 女声 | **MIT** |

> 关键发现：
> 1. **Matcha-TTS** 3 步 Flow Matching + Vocos 16kHz 速度领先 Kokoro 38.4 倍、领先 MeloTTS INT8 54.6 倍，但在 `sherpa-onnx >= 2.0` 移除 GPLv3 的 `espeak-ng` 后会跳过全部英文词（`OOV word skipped`），适合**纯中文高速批量配音**。
> 2. **Kokoro v1.1-zh** 24kHz 人声最自然、11 处高频多音字 11/11 全对，内置 55 个中文女声（`sid=3~57`）+ 45 个中文男声（`sid=58~102`）。本仓库默认自动为其挂载 `lexicon-tech-en.txt`（仅 2.5 KB），彻底解决吞掉 `API / Cloudflare / MCP / JSON / CPU / GPU / LLM / GitHub` 等科技英文的问题，且 100% 保持纯 Apache-2.0 零 GPL 污染。
> 3. **MeloTTS** 在 Apple Silicon / 纯 CPU 上原版 FP32（`model.onnx`）比 INT8 快 **3.45 倍**，因此 `download_models.py melotts` 默认拉取 FP32 原版。

---

## 二、3 行命令快速上手（纯 CPU 离线）

```bash
# 1. 安装轻量依赖（无需 PyTorch / CUDA）
pip install -r requirements.txt

# 2. 国内镜像高速下载模型（支持 kokoro / matcha / melotts / all）
python download_models.py kokoro

# 3. 合成中文配音（女声 sid=3，男声 sid=58，自动挂载科技英文补丁词典）
python tts_cli.py --model kokoro --sid 3 \
  --text "下周一我们把后端 API 迁到 Cloudflare，用 Python 接入 MCP，断网也能直接商用。" \
  -o out.wav
```

### 更多常用指令

```bash
# 查看 Kokoro v1.1 全部 103 个内置音色编号
python tts_cli.py --list-kokoro-voices

# 用 Kokoro 青年男声（sid=58）合成科技解说
python tts_cli.py --model kokoro --sid 58 --file script.txt -o male_demo.wav

# 用 Matcha-TTS 63 倍速极速合成纯中文有声书
python download_models.py matcha
python tts_cli.py --model matcha --file book_ch1.txt -o ch1.wav

# 用 MeloTTS FP32 合成中英混读保底
python download_models.py melotts
python tts_cli.py --model melotts --text "测试 API 与 MCP 混读。" -o melo.wav
```

---

## 三、自定义扩展科技英文词典

如果你需要 Kokoro 读出更多专属品牌词或行业缩写，直接在 [lexicon-tech-en.txt](./lexicon-tech-en.txt) 末尾按 `小写英文词 <空格> Kokoro美式音素` 格式追加一行即可，无需重新训练模型，也不引入任何 GPL 依赖。

---

## 四、上游模型来源与开源协议

- **Kokoro v1.1-zh**：`hexgrad/Kokoro-82M-v1.1-zh`（ONNX 导出：`csukuangfj/kokoro-int8-multi-lang-v1_1`）— **Apache-2.0**
- **Matcha-TTS 中英双语 + Vocos 16kHz**：ModelScope `dengcunqin/matcha_tts_zh_en_20251010`（ONNX：`csukuangfj/matcha-icefall-zh-en`）— **Apache-2.0**
- **MeloTTS 中英混读**：`myshell-ai/MeloTTS`（ONNX：`csukuangfj/vits-melo-tts-zh_en`）— **MIT**
- **本仓库脚本与补丁词典**：**MIT License**
