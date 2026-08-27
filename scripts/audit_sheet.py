#!/usr/bin/env python3
"""审计拼图：把输出成品的锁定区域拼成大图，逐张人工核对目标人物身份。

facelock 模式取基准眼位周围区域（选错脸/未对齐一眼可见）；
fullbody 模式取整帧缩略图（核对人物居中与身份）。
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--mode", choices=["facelock", "fullbody"], default="facelock")
    p.add_argument("--eye-x", type=float, default=0.512)
    p.add_argument("--eye-y", type=float, default=0.113)
    p.add_argument("--per-sheet", type=int, default=24)
    p.add_argument("--cols", type=int, default=6)
    args = p.parse_args()

    files = sorted(Path(args.out_dir).iterdir())
    files = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg")]
    if not files:
        raise SystemExit("no outputs found")

    if args.mode == "facelock":
        tw, th = 300, 220
        px, py = int(args.eye_x * 1440), int(args.eye_y * 1920)
        def tile(img):
            return img[max(py - th // 2, 0):py - th // 2 + th,
                       px - tw // 2:px + tw // 2]
    else:
        tw, th = 180, 240
        def tile(img):
            return cv2.resize(img, (tw, th))

    per, cols = args.per_sheet, args.cols
    sheets = 0
    for sid, start in enumerate(range(0, len(files), per)):
        cells = []
        for f in files[start:start + per]:
            img = cv2.imread(str(f))
            t = tile(img)
            cv2.putText(t, f.stem[-6:], (4, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            cells.append(t)
        while len(cells) % cols:
            cells.append(np.zeros((th, tw, 3), np.uint8))
        rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
        out = Path(args.work_dir) / f"id_audit_{sid}.jpg"
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 87])
        print(out)
        sheets += 1
    print(f"{len(files)} files -> {sheets} sheets")


if __name__ == "__main__":
    main()
