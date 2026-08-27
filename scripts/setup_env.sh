#!/usr/bin/env bash
# 环境安装（幂等）：venv + 依赖 + YuNet/SFace 模型下载与校验
# 用法: bash setup_env.sh --work-dir <dir> [--fullbody] [--direct]
#   --fullbody  额外安装 ultralytics（含 torch，体积大），fullbody 模式必需
#   --direct    不走清华镜像（海外网络）
set -euo pipefail

WORK_DIR="."
FULLBODY=0
MIRROR=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="$2"; shift 2;;
    --fullbody) FULLBODY=1; shift;;
    --direct) MIRROR=0; shift;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done
mkdir -p "$WORK_DIR"

PKGS=(numpy pillow "opencv-python-headless==4.12.0.88")
if [[ $FULLBODY -eq 1 ]]; then PKGS+=(ultralytics); fi

if [[ ! -x .venv/bin/python ]]; then
  uv venv .venv --python 3.12
fi
export UV_HTTP_TIMEOUT=300
if [[ $MIRROR -eq 1 ]]; then
  uv pip install --python .venv/bin/python \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple "${PKGS[@]}"
else
  uv pip install --python .venv/bin/python "${PKGS[@]}"
fi

# 模型下载（弱网下 github raw 常截断，校验大小不符则重试，最多 5 次）
fetch() { # $1=url $2=dst $3=min_bytes
  local want=$3
  for i in 1 2 3 4 5; do
    local size=0
    [[ -f $2 ]] && size=$(stat -f%z "$2")
    if [[ $size -ge $want ]]; then echo "OK $2 ($size bytes)"; return 0; fi
    echo "download $2 (try $i, have $size want >=$want)"
    curl -sfL --retry 2 --max-time 300 -o "$2" "$1" || true
  done
  echo "FAILED to download $2" >&2; exit 1
}
fetch "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
  "$WORK_DIR/yunet.onnx" 200000
fetch "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
  "$WORK_DIR/sface.onnx" 38000000

YUNET_PATH="$WORK_DIR/yunet.onnx" SFACE_PATH="$WORK_DIR/sface.onnx" \
  .venv/bin/python - <<'EOF'
import os, cv2
cv2.FaceDetectorYN.create(os.environ["YUNET_PATH"], "", (320, 320))
cv2.FaceRecognizerSF.create(os.environ["SFACE_PATH"], "")
print("models load OK")
EOF
echo "setup done"
