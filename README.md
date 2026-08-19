# Meeting Transcriber

面向 Apple Silicon 的本地会议录音转录 CLI。当前版本接受 Apple 设备生成的
M4A 文件，输出带时间戳和说话人标签的 UTF-8 TXT，并可与已有 TXT 基准生成
字符级对比报告。

推理模型使用微软 `VibeVoice-ASR-7B` 的
`mlx-community/VibeVoice-ASR-4bit` 转换版本。选择 MLX 是为了在 M 系列芯片上
保留 VibeVoice 的转录、时间戳和说话人区分能力，同时把模型常驻内存控制在
约 7.4 GB。`VibeVoice-ASR-BitNet` 仅保证纯文本输出，不适合本项目的说话人区分要求。

## 环境准备

- Apple Silicon Mac，建议 16 GB 或更多内存
- [uv](https://docs.astral.sh/uv/)
- FFmpeg：`brew install ffmpeg`
- 首次运行需要联网下载约 5.7 GB 的 VibeVoice 模型；之后使用本地模型缓存

```bash
cd /Users/jeanhh/Documents/微软语音转录VibeVoice
uv lock --check
uv sync --dev
uv run python -c 'import sherpa_onnx; print(sherpa_onnx.__version__)'
```

项目已在 `pyproject.toml` 和 `uv.lock` 中固定 `sherpa-onnx==1.13.4`。最后一条命令应输出
`1.13.4`；它只检查已安装的 Python 包，不下载说话人模型权重。

## 最简用法

基础流程只有三个动作：指定录音，运行本地转录，取得旁路生成的 TXT。省略 `--output`
时，程序会在录音所在目录生成 `文件名转录.txt`。

```bash
uv run meeting-transcribe \
  "/Users/jeanhh/Downloads/会议语音.m4a"
```

默认使用 VibeVoice 的原始说话人标签，并输出带时间戳的 UTF-8 TXT。常用的可选参数如下：

```bash
uv run meeting-transcribe \
  "/Users/jeanhh/Downloads/会议语音.m4a" \
  --output "/Users/jeanhh/Downloads/会议语音转录.txt" \
  --hotwords "AGV,EAP,RFID,派工系统"
```

热词只影响识别上下文，不会对生成的 TXT 做文本替换。也可以使用一行一个词的可复用文件：

```bash
mkdir -p "$HOME/.config/meeting-transcriber"
cat > "$HOME/.config/meeting-transcriber/hotwords.txt" <<'EOF'
AGV
EAP
RFID
派工系统
EOF

uv run meeting-transcribe "/Users/jeanhh/Downloads/会议语音.m4a"
```

程序会自动读取 `~/.config/meeting-transcriber/hotwords.txt`。命令行中的 `--hotwords`
优先于默认词表。

提供 `--reference PATH` 后，会在 TXT 旁生成字符级对比报告；不需要评估时可省略。

## Web UI

服务已配置为 macOS 常驻服务（LaunchAgent，开机自启），并监听局域网。需要手动启动时的等价命令：

```bash
uv run uvicorn meeting_transcriber.web:app --host 0.0.0.0 --port 8898
```

- 本机打开：<http://127.0.0.1:8898/>
- 手机（与 Mac 同一 Wi-Fi）：<http://192.168.31.136:8898/>

页面支持拖拽或选择 M4A 文件、编辑并保存热词、查看转录进度，完成后直接下载 TXT。上传文件和转录任务保存在
项目目录的 `.meeting-transcriber-web/`；任务完成后可手动清理该目录。页面不依赖云端服务。

8898 Web 流程当前默认使用本机 Qwen3-ASR 1.7B 进行语音识别，并继续复用本项目的热词、3D-Speaker
声纹分离、讲话人匹配和 TXT 导出链路。Qwen ASR 完成全部 180 秒分块后会退出，再由独立进程加载
`Qwen3-ForcedAligner-0.6B` 生成逐字时间戳，最后才启动 3D-Speaker 进行讲话人分配，避免 ASR、对齐和
声纹模型同时占用内存。ForcedAligner 默认从 Hugging Face 本地缓存自动发现，也可以通过
`MEETING_FORCED_ALIGNER_MODEL` 指定模型目录。需要临时回退到 VibeVoice 时，可在 LaunchAgent 环境中设置
`MEETING_ASR_BACKEND=vibevoice`；CLI 仍默认使用 VibeVoice。

### 讲话人声纹匹配

Web 转录支持可选的 3D-Speaker 声纹模型。模型存在时，系统会先为本次转录中的每个讲话人提取
声纹，再与本地声纹库匹配；匹配成功时，TXT 标题会直接使用已登记的姓名。声纹库保存在
`~/.config/meeting-transcriber/speaker-profiles.json`，首次匹配阈值为余弦相似度 `> 0.55`，未达到阈值时保留
`SPEAKER_00` 这类原始标签。

在 Web 编辑器中把讲话人标签替换为姓名并保存后，系统会把对应时间段的声纹样本自动登记到声纹库。
同一姓名再次登记时会合并样本，后续新的录音可以自动匹配。只有“替换讲话人并保存”才会登记，直接修改正文不会登记。

模型文件可以使用下面独立说话人分离章节中下载的
`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx`。将它放到：

```text
~/.config/meeting-transcriber/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

也可以在 LaunchAgent 的环境变量中指定其他绝对路径：

```text
MEETING_VOICEPRINT_MODEL=/absolute/path/to/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

修改 LaunchAgent 后需重启服务。未配置或未找到声纹模型时，Web 仍按 ASR 原始标签流程转录，不会影响普通任务。

当本地声纹库至少登记 2 位讲话人，且独立分离模型目录完整时，Web 会额外按已登记人数运行独立
diarization，再把时间段对齐回转录文本。这样可以修正 ASR 在长录音中跨分块合并或漂移的讲话人 ID。
没有足够的已登记声纹时不会自动启用这一步，避免未知人数模式产生过度切分。

会议纪要邮件发送优先使用本机已授权的 `gog gmail send`。本机保存了多个 Gmail 账户时，必须设置
`MEETING_GOG_ACCOUNT` 指定发件账户；找不到 `gog` 时才回退到 SMTP 配置。

### 在 iPhone 上使用

流程：语音备忘录录音 → 分享存储到「文件」App → Safari 打开局域网地址 → 选择录音上传 → 等待转录 →
点击「下载 TXT」保存到手机。

1. iPhone 录完会议后，在「语音备忘录」点分享 → 「存储到文件」，存到任意位置（如 iCloud Drive）。
2. Safari 打开 `http://192.168.31.136:8898/`，点击上传区域，从「文件」App 选择刚存的 M4A。
3. 点击「开始转录」。转录在 Mac 上后台执行，可以关掉 Safari；重新打开同一页面会自动恢复最近任务，
   完成后点「下载 TXT」，文件会自动存进 iPhone「文件」App（下载目录）。
4. 热词在手机页面上直接编辑并保存即可，对新任务生效，手机和 Mac 共用同一份热词表。

可选：用「快捷指令」实现一键自动化（语音备忘录分享菜单直接触发，转完自动存到指定文件夹）：

1. 新建快捷指令，勾选「在共享表单中显示」。
2. 添加「获取 URL 内容」：URL `http://192.168.31.136:8898/api/jobs/raw`，方法 POST，
   请求体选「文件」并指向「快捷指令输入」，添加请求头 `Content-Type: audio/x-m4a`。
3. 添加「获取字典值」，键 `job_id`，得到任务 ID。
4. 添加「重复」（如 120 次）：「等待」5 秒 → 「获取 URL 内容」GET
   `http://192.168.31.136:8898/api/jobs/任务ID` → 「获取字典值」键 `status`；
   「如果」`status` 等于 `done` → 「获取 URL 内容」GET
   `http://192.168.31.136:8898/api/jobs/任务ID/download` → 「存储文件」到 iCloud Drive 的
   「会议转录」文件夹（若已存在则覆盖）→ 「停止此快捷指令」。
5. 之后在语音备忘录分享录音时选择该快捷指令即可。快捷指令本体需在 iPhone 上按步骤配置；
   服务端接口已在 Mac 上验证。

### 服务管理与安全

- 常驻服务标签：`com.jeanhh.vibevoice-transcribe-web`；日志在项目目录 `web-server.log` 和
  `web-server.err.log`。
- 停止：`launchctl bootout gui/$(id -u)/com.jeanhh.vibevoice-transcribe-web`
- 启动：`launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.jeanhh.vibevoice-transcribe-web.plist`
- 服务对局域网开放且无密码：同一 Wi-Fi 下的任何设备都能上传录音并查看转录文本。请在可信网络使用，
  离开时建议用上面的命令停止服务。

## 可选的本地独立说话人分离

默认命令仍只使用 VibeVoice，不需要下面的 sherpa-onnx 模型。只有传入
`--diarization-model-dir` 时，程序才会在本地运行独立的说话人分离，并把结果按时间重叠
对齐到 VibeVoice 的已有文本段；不会改写或拆分文本。

### 下载官方模型资产

下面的命令把两个官方 sherpa-onnx release asset 放入明确的 `MODEL_DIR`。目录名可以改成
其他位置，但后续命令必须使用同一个变量：

```bash
MODEL_DIR="/Users/jeanhh/Downloads/meeting-transcriber-diarization-model"
mkdir -p "$MODEL_DIR"

curl -fL \
  -o "$MODEL_DIR/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
tar -xjf "$MODEL_DIR/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" -C "$MODEL_DIR"

curl -fL \
  -o "$MODEL_DIR/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" \
  "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"

test -f "$MODEL_DIR/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
test -f "$MODEL_DIR/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
```

运行前必须存在这两个精确路径：

```text
MODEL_DIR/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx
MODEL_DIR/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

这些文件是官方 sherpa-onnx release asset。重新分发前，请读者自行检查上游的模型来源和
license 条款；本项目不替这些模型声明或臆造 license。

### 可复现的 V3 命令

模型准备完成后，在同一个 shell 中执行：

```bash
MODEL_DIR="/Users/jeanhh/Downloads/meeting-transcriber-diarization-model"
uv run meeting-transcribe \
  "/Users/jeanhh/Downloads/会议语音.m4a" \
  --output "/Users/jeanhh/Downloads/会议语音转录V3.txt" \
  --reference "/Users/jeanhh/Downloads/会议语音转录V0.txt" \
  --diarization-model-dir "$MODEL_DIR"
```

CLI 独立分离命令固定使用 `num_clusters=-1` 和 `threshold=0.5`。Web 在有至少 2 个已登记讲话人时使用
声纹库人数作为 `num_clusters`，避免长录音被切成大量伪 speaker。独立分离命令生成的说话人标签仍是
运行时标签，不是姓名映射，也不会写入 Web 声纹库。Web 的声纹 enrollment 属于单独的可选流程：
它只在配置声纹模型并保存讲话人替换后生效。Web 当前由 Qwen 负责转录文本，V0 只用于评估比较，
绝不会参与运行时说话人标签分配。

### 回退和错误恢复

- 不传 `--diarization-model-dir` 时，当前 VibeVoice-only 路径保持启用，不需要任何
  diarization 权重。
- 传入该 flag 后，程序会在 FFmpeg 和输出文件创建前检查目录、两个文件和 sherpa-onnx
  配置。缺失、空文件或无效资产会直接失败；修正 `MODEL_DIR` 或重新取得官方资产后再试。
- 不传 `--reference` 时仍会写请求的 TXT，但不会生成对比报告；CLI 仍会显示分离是否启用、
  分配段落数、回退段落数和说话人分布。
- 分离结果只是独立标签的描述性输出，不代表说话人识别准确率提升。

### 可恢复清理

确认已经保存所需的输出和证据后，不要静默删除下载目录。先检查 `MODEL_DIR` 指向的内容，
再把整个模型目录移动到 macOS 废纸篓：

```bash
TRASH_TARGET="$HOME/.Trash/meeting-transcriber-diarization-model-$(date +%Y%m%d-%H%M%S)"
mv "$MODEL_DIR" "$TRASH_TARGET"
```

这一步可从废纸篓恢复；不要对用户的 Downloads 文件或 V0/V2/V3 输出使用不可恢复的删除
命令。程序运行期间生成的 WAV 和原始转录文件位于 `TemporaryDirectory`，正常结束时会由
程序自动清理。

## 转录 M4A

```bash
uv run meeting-transcribe \
  /Users/jeanhh/Downloads/会议语音.m4a \
  --output /Users/jeanhh/Downloads/会议语音转录V2.txt \
  --reference /Users/jeanhh/Downloads/会议语音转录V0.txt
```

`--reference` 可省略。提供后会在输出文件旁生成
`会议语音转录V2_对比报告.txt`。报告还会列出说话人段落分布、说话人切换次数和
主说话人占比；当单一说话人占有效语音段达到 85% 时，会明确提示人工复核标签。

TXT 格式：

```text
SPEAKER_00 0:00:00
第一位说话人的内容。
SPEAKER_01 0:00:05
第二位说话人的内容。
```

## 当前样本结果

- 录音时长：4 分 37 秒
- 识别说话人：2
- 有效语音段：29
- 与 V0 的归一化字符相似度：63.70%
- 说话人段落分布：`SPEAKER_00=25`、`SPEAKER_01=4`
- 说话人切换次数：8
- MLX 4-bit 峰值内存：约 7.4 GB

无说话人的 `[Noise]`、`[Environmental Sounds]` 和
`[Unintelligible Speech]` 占位段不会写入 TXT。其他缺失说话人标签的真实文本会
让命令失败，避免把无法确认的标签伪装成可靠结果。

当前样本的 V2 TXT 与 V1 文本相同；V2 阶段新增了质量可见性，而没有根据 V0 的时间
段落强行重写说话人。对照测试还发现 `VibeVoice-ASR-8bit` 在同一录音上只输出 1
个说话人、字符相似度 63.57%；官方 Transformers 原始模型在 40 秒片段上也只输出
1 个说话人，并需要约 17 GB 权重和约 20 分钟加载，因此默认仍保留 MLX 4-bit。
当报告出现“说话人标签需要人工复核”时，应把 TXT 当作可编辑初稿，而不是最终的
自动会议纪要。

## 开发验证

```bash
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run basedpyright src tests
```
