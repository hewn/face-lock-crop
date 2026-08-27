# face-lock-crop 🔒📸

**批量合影里锁定你，按统一构图裁剪——轻松做出自己的"健身变化"视频。**

训练一年，照片攒了几百张，想剪个变身视频，却发现每张里你的位置、大小都不一样，
剪辑时脸到处乱跳？这个 skill 就是为此而生：

- **facelock 模式（招牌功能）**：所有照片里你的脸锁定在画面同一位置、同一大小。
  成品按顺序拖进剪辑软件，脸纹丝不动，只有身材和状态在变。
- **fullbody 模式**：全身优先、人物居中的 3:4 裁剪，适合看身材线条变化。

## 效果示意

facelock 模式输出的 277 张成品，脸部区域对齐效果（红点为基准眼位）：

```
你的脸在每一张里都精确落在同一位置、同一大小
┌──────────┬──────────┬──────────┐
│   😀     │   😀     │   😀     │   ← 眼位一致
│  /█▓█\   │  /█▓█\   │  /█▓█\   │   ← 眼距一致（脸大小相同）
└──────────┴──────────┴──────────┘
```

## 这是什么

一个 [AI 编码代理](https://github.com/anthropics/skills)用的 **Agent Skill**
（适用于 ZCode 及兼容 `.agents/skills/` 规范的工具）。装好之后对着 agent 说一句
"帮我把这些合影裁成变身视频素材，脸要锁在同一位置"，它会走完整个流程：
认识你 → 人脸识别定位 → 按基准构图统一裁剪 → 逐张质检 → 交付。

也可以不用 agent，直接命令行运行 `scripts/crop.py`（参数见下文）。

## 安装

```bash
# 1. 复制到你的 agent skills 目录
git clone https://github.com/hewn/face-lock-crop.git ~/.agents/skills/face-lock-crop

# 2. 在照片文件夹里初始化环境（幂等，自动装依赖+下载模型）
cd <你的照片文件夹>
bash ~/.agents/skills/face-lock-crop/scripts/setup_env.sh --work-dir _work
# fullbody 模式需要额外装 YOLO（体积较大）：
bash ~/.agents/skills/face-lock-crop/scripts/setup_env.sh --work-dir _work --fullbody
```

要求：macOS 或 Linux，[uv](https://docs.astral.sh/uv/)，Python 3.12。
国内网络默认走清华 PyPI 镜像，海外加 `--direct`。

## 用法（命令行）

```bash
# facelock：先人工确认 2-4 张含目标人物的脸部裁剪图放入 _work/（如 confirm_1.jpg），
# 再准备一张"理想构图"参考图（用任意工具调好一张，如 base_副本.jpg）
.venv/bin/python ~/.agents/skills/face-lock-crop/scripts/crop.py \
  --photos-dir . --work-dir _work --out-dir 裁剪输出 \
  --mode facelock \
  --ref-faces '_work/confirm_*.jpg' \
  --ref-frame base_副本.jpg          # 没有参考图可省略，用默认构图或 --eye-x/--eye-y/--eye-dist 自定

# fullbody：全身优先、人物居中
... --mode fullbody
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--pattern 'IMG_*.jpg'` | 照片文件名模式（默认扫描目录下全部图片，只认 jpg/jpeg/png/webp） |
| `--sort birthtime` | 处理顺序：`name`（默认，按文件名）/ `mtime`（修改时间）/ `birthtime`（文件创建时间）。变身视频需要时间顺序，文件名不代表拍摄时间时用 birthtime |
| `--eye-x/--eye-y/--eye-dist` | facelock 构图基准（眼中点位置与脸大小） |
| `--force-index 文件名:索引` | 相似度低但确认有目标人物的照片，强制指定人脸 |
| `--exclude 文件名` | 确认不含目标人物的照片 |
| `--limit N` | 只处理前 N 张（快速验证） |

> 照片顺序：运行时会打印找到的照片总数和首末照片及其日期。视频要按时间变化排序，
> 如果你的文件名不是按时间命名的，先按创建时间批量重命名，或直接 `--sort birthtime`。

## 输出

- `裁剪输出/`：统一 1440×1920（3:4）JPG，文件名与原图一致，按名排序导入剪辑软件即可。
- `_work/manifest_face_align.csv`：每张照片的相似度、输出眼位/眼距、放大倍数、异常标记。
- 异常标记：`padded`（目标在照片边缘，窗口用背景延展补齐）、`scale_capped`（特写照脸偏大）、
  upscale>2x（目标在原图太远，画质略软）。

## 质量保障

人脸识别偶尔会认错人（合影里总有长得像的），所以流程里内置了两道防线：
低置信度照片列出来让用户确认，产出后生成审计拼图逐张人工核对。
如果你通过 agent 使用，它会引导你完成这两步——别嫌麻烦，这能避免视频里混进别人的脸。

## 隐私

全部处理在你的电脑本地完成：照片不上传，人脸特征只在内存中计算、不落盘。
仅有的网络请求是安装依赖和下载开源模型（来自 [opencv_zoo](https://github.com/opencv/opencv_zoo)）。

## 致谢

本 skill 由 ZCode 智能编程助手中的 **GLM-5.3-Flash** 模型端到端生成——
包括流程设计、人脸识别/裁剪代码与全部文档。

## License

[MIT](LICENSE)
