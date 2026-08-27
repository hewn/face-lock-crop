#!/usr/bin/env python3
"""批量照片目标人物裁剪。

mode=facelock  脸部锁定：所有人脸眼中点/眼距统一（变身视频）。
mode=fullbody  全身优先：YOLO 人体框定身体范围，人物居中裁 3:4。
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--photos-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", choices=["facelock", "fullbody"], default="facelock")
    p.add_argument("--ref-faces", required=True,
                   help="含目标人物的人脸裁剪图 glob（相对 photos-dir，如 '_work/confirm_*.jpg'），"
                        "每张取最大人脸做基准特征")
    p.add_argument("--ref-frame", default=None,
                   help="facelock 构图基准图（如用户调好的 xxx_副本.JPG）；"
                        "不给则用 --eye-x/--eye-y/--eye-dist 默认值")
    p.add_argument("--eye-x", type=float, default=0.512,
                   help="facelock 眼中点水平位置（输出宽度比例）")
    p.add_argument("--eye-y", type=float, default=0.113)
    p.add_argument("--eye-dist", type=float, default=65.0,
                   help="facelock 目标眼距（输出宽度下像素）")
    p.add_argument("--out-width", type=int, default=1440)
    p.add_argument("--out-height", type=int, default=1920)
    p.add_argument("--sim-pass", type=float, default=0.40)
    p.add_argument("--sim-review", type=float, default=0.34,
                   help="低于此值跳过（0~sim_review 之间也算 skip，可用 --force-index 强制）")
    p.add_argument("--force-index", nargs="*", default=[],
                   help="用户确认过、相似度低的照片：文件名:人脸索引，如 xunlian00215.JPG:6")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="确认不含目标人物的照片文件名")
    p.add_argument("--det-width", type=int, default=1600)
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试）")
    p.add_argument("--person-conf", type=float, default=0.25,
                   help="fullbody 模式 YOLO 置信度")
    p.add_argument("--pattern", default=None,
                   help="照片 glob（相对 photos-dir，如 'IMG_*.jpg'）。默认扫描目录下"
                        "全部图片（jpg/jpeg/png/webp，不含子目录）")
    p.add_argument("--sort", choices=["name", "mtime", "birthtime"], default="name",
                   help="处理顺序：name=按文件名（默认）；mtime=按修改时间；"
                        "birthtime=按文件创建时间（macOS；Linux 上无创建时间时回退 mtime）。"
                        "变身视频需要时间顺序，文件名不代表时间时用 birthtime")
    return p.parse_args()


IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def sort_key(p, mode):
    st = p.stat()
    if mode == "name":
        return p.name
    if mode == "birthtime":
        t = getattr(st, "st_birthtime", None)
        return t if t is not None else st.st_mtime
    return st.st_mtime


def make_detector(work, det_w):
    yunet = str(work / "yunet.onnx")
    sface = str(work / "sface.onnx")
    det = cv2.FaceDetectorYN.create(yunet, "", (320, 320), score_threshold=0.60,
                                    nms_threshold=0.3, top_k=5000)
    rec = cv2.FaceRecognizerSF.create(sface, "")
    return det, rec, det_w


def detect(det, img, det_w):
    h, w = img.shape[:2]
    s = min(1.0, det_w / w)
    im = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
    det.setInputSize((im.shape[1], im.shape[0]))
    _, faces = det.detect(im)
    if faces is None:
        faces = np.zeros((0, 15), dtype=np.float32)
    return faces, s


def feature_of(rec, img, row, s):
    f = row.copy()
    f[0:14] /= s
    ft = rec.feature(rec.alignCrop(img, f)).ravel()
    return ft / np.linalg.norm(ft)  # 必须归一化，否则 cosine 会飘出 [0,1]


def eyes_of(row, s):
    """YuNet 行: [x,y,w,h, 右眼x,y, 左眼x,y, 鼻, 嘴右, 嘴左, score]"""
    rx, ry, lx, ly = (row[i] / s for i in (4, 5, 6, 7))
    return ((rx + lx) / 2, (ry + ly) / 2), float(np.hypot(rx - lx, ry - ly))


def best_face(rec, img, faces, s, ref_mean, ref_mat):
    best_sim, best = -1.0, None
    for row in faces:
        ft = feature_of(rec, img, row, s)
        sim = float(max(np.dot(ft, ref_mean), (ref_mat @ ft).max()))
        if sim > best_sim:
            best_sim, best = sim, row
    return best_sim, best


def crop_facelock(img, eyes, d, px, py, K, tw, th):
    """窗口越界用边缘延展补齐（保证脸的位置/大小不变），返回 crop, flags"""
    H, W = img.shape[:2]
    (mx, my) = eyes
    cw, ch = d * tw / K, d * tw / K * th / tw
    flags = []
    if cw > W or ch > H:  # 脸比标准窗口还大（特写），按画布撑满
        if W * th >= H * tw:
            cw, ch = W, W * th / tw
        else:
            ch, cw = H, H * tw / th
        if cw > W:
            cw, ch = W, W * th / tw
        flags.append("scale_capped")
    x0, y0 = mx - px * cw, my - py * ch
    l, t = max(0.0, -x0), max(0.0, -y0)
    r, b = max(0.0, x0 + cw - W), max(0.0, y0 + ch - H)
    if l or t or r or b:
        flags.append("padded")
        img = cv2.copyMakeBorder(img, int(t), int(b), int(l), int(r),
                                 cv2.BORDER_REPLICATE)
    x0, y0, cw, ch = int(round(x0 + l)), int(round(y0 + t)), int(round(cw)), int(round(ch))
    crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (tw, th),
                      interpolation=cv2.INTER_LANCZOS4)
    ox, oy, od = (mx - (x0 - l)) / cw * tw, (my - (y0 - t)) / ch * th, d / cw * tw
    return crop, flags, (ox, oy, od)


def pick_person_box(person_model, img, face_cx, fy, conf):
    """含人脸中心的人体框（取面积最小者），无则 None"""
    res = person_model.predict(img, classes=[0], conf=conf, verbose=False)
    cands = []
    for b in res[0].boxes:
        x0, y0, x1, y1 = (float(v) for v in b.xyxy[0])
        if x0 - 0.1 * (x1 - x0) <= face_cx <= x1 + 0.1 * (x1 - x0) and y1 > fy:
            cands.append((x0, y0, x1, y1))
    return min(cands, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if cands else None


def crop_fullbody(img, face_row, s, person_model, conf, tw, th):
    H, W = img.shape[:2]
    fx, fy, fw, fh = (face_row[i] / s for i in range(4))
    body = None
    if person_model is not None:
        body = pick_person_box(person_model, img, fx + fw / 2, fy, conf)
    if body is None:  # 比例回退：身高≈头高7.3倍（站姿近似）
        head_h = fh * 1.5
        head_top = fy - (head_h - fh) * 0.8
        body = (fx - fw, head_top, fx + 2 * fw, min(H - 1.0, head_top + head_h * 7.3))
    bx0, by0, bx1, by1 = body
    bw, bh = bx1 - bx0, by1 - by0
    cw = bw * 1.20
    ch_need = bh * 1.14
    if cw * th / tw < ch_need:
        ch, cw = ch_need, ch_need * tw / th
    else:
        ch = cw * th / tw
    cw, ch = min(cw, W), min(ch, H)
    if cw * th / tw > ch:
        ch = min(cw * th / tw, H)
        cw = ch * tw / th
    x0 = min(max((bx0 + bx1) / 2 - cw / 2, 0), W - cw)
    y0 = min(max(by0 - 0.06 * ch, 0), H - ch)
    x0, y0, cw, ch = int(round(x0)), int(round(y0)), int(round(cw)), int(round(ch))
    crop = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (tw, th),
                      interpolation=cv2.INTER_LANCZOS4)
    return crop, ("yes" if by1 <= y0 + ch * 0.97 else "clipped")


def main():
    a = parse_args()
    root, work, out = Path(a.photos_dir), Path(a.work_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    det, rec, det_w = make_detector(work, a.det_width)

    # 基准特征
    ref_paths = sorted(root.glob(a.ref_faces))
    if not ref_paths:
        raise SystemExit(f"no ref faces match: {a.ref_faces}")
    refs = []
    for p in ref_paths:
        img = cv2.imread(str(p))
        faces, s = detect(det, img, det_w)
        if not len(faces):
            raise SystemExit(f"no face in ref crop: {p}")
        row = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
        refs.append(feature_of(rec, img, row, s))
    ref_mat = np.vstack(refs)
    ref_mean = ref_mat.mean(0)
    ref_mean /= np.linalg.norm(ref_mean)

    # facelock 构图基准
    px, py, K = a.eye_x, a.eye_y, a.eye_dist
    if a.mode == "facelock" and a.ref_frame:
        img = cv2.imread(a.ref_frame)
        faces, s = detect(det, img, det_w)
        sim, row = best_face(rec, img, faces, s, ref_mean, ref_mat)
        (mx, my), d = eyes_of(row, s)
        px, py, K = mx / img.shape[1], my / img.shape[0], d
        print(f"ref-frame baseline: sim={sim:.3f} eye=({px:.3f},{py:.3f}) dist={K:.1f}px")

    person_model = None
    if a.mode == "fullbody":
        from ultralytics import YOLO  # 仅 fullbody 需要
        person_model = YOLO(str(work / "yolov8n.pt"))

    force = {}
    for spec in a.force_index:
        name, idx = spec.rsplit(":", 1)
        force[name] = int(idx)
    exclude = set(a.exclude)

    if a.pattern:
        photos = sorted(p for p in root.glob(a.pattern)
                        if p.suffix.lower() in IMG_EXTS)
    else:
        photos = sorted(p for p in root.iterdir()
                        if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if a.ref_frame:
        # 构图基准图（如 xxx_副本.JPG）不是待处理照片
        photos = [p for p in photos if p.resolve() != Path(a.ref_frame).resolve()]
    photos = sorted(photos, key=lambda p: sort_key(p, a.sort))
    if not photos:
        raise SystemExit(
            f"[face-lock-crop] 在 {root} 没找到照片（pattern={a.pattern or '全部图片'}）。请检查：\n"
            "  1) 文件扩展名是否为 jpg/jpeg/png/webp（HEIC 需先转格式）\n"
            "  2) 照片是否在子目录里——本工具不递归，可传 --pattern '子目录/*.jpg'\n"
            "  3) 文件名不规则时用 --pattern 指定，如 --pattern 'IMG_*.jpg'")
    import time
    def date_of(p):
        st = p.stat()
        t = getattr(st, "st_birthtime", None) or st.st_mtime
        return time.strftime("%Y-%m-%d", time.localtime(t))
    n_base = "（已排除构图基准图）" if a.ref_frame else ""
    print(f"[face-lock-crop] 在 {root.resolve().name}/ 找到 {len(photos)} 张照片{n_base}。"
          f"只认 jpg/jpeg/png/webp 照片，其它文件（视频/文档/副本等）一律忽略。")
    print(f"  顺序={a.sort}：首张 {photos[0].name}（{date_of(photos[0])}），"
          f"末张 {photos[-1].name}（{date_of(photos[-1])}）。")
    print(f"  变身视频需要时间顺序：文件名不代表拍摄时间时，用 --sort birthtime 按创建时间排序，"
          f"或先按创建时间批量重命名文件名；不该处理的用 --exclude 排除。")
    if a.limit:
        photos = photos[:a.limit]

    rows, ok = [], 0
    for p in photos:
        if p.name in exclude:
            rows.append([p.name, "excluded", "", "", "", "", ""])
            continue
        img = cv2.imread(str(p))
        if img is None:
            rows.append([p.name, "read_error", "文件损坏或格式不支持", "", "", "", ""])
            continue
        H, W = img.shape[:2]
        faces, s = detect(det, img, det_w)
        sim, row = best_face(rec, img, faces, s, ref_mean, ref_mat)
        status = "ok"
        if p.name in force:
            row, sim = faces[force[p.name]], float("nan")
        elif sim < a.sim_review or row is None:
            rows.append([p.name, "skip", f"{sim:.3f}", "", "", "", ""])
            continue
        flags = []
        extra = ""
        if a.mode == "facelock":
            eyes, d = eyes_of(row, s)
            crop, flags, (ox, oy, od) = crop_facelock(img, eyes, d, px, py, K,
                                                      a.out_width, a.out_height)
            metric = f"{ox:.0f},{oy:.0f}|{od:.1f}"
        else:
            crop, full = crop_fullbody(img, row, s, person_model,
                                       a.person_conf, a.out_width, a.out_height)
            metric, flags = full, []
        note = f"{sim:.3f}" if sim == sim else "forced"
        cv2.imwrite(str(out / p.name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append([p.name, status, note, metric, ";".join(flags),
                     f"{a.out_width / (row[2] / s):.2f}" if a.mode == "facelock" else "",
                     f"{len(faces)}"])
        ok += 1
        if ok % 40 == 0:
            print(f"[{ok}]")

    name = "manifest_face_align.csv" if a.mode == "facelock" else "manifest.csv"
    with open(work / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "status", "sim", "metric", "flags", "upscale", "n_faces"])
        w.writerows(rows)

    oks = [r for r in rows if r[1] == "ok"]
    bad = [r[0] for r in rows if r[1] == "read_error"]
    if bad:
        print(f"[face-lock-crop] {len(bad)} 张无法读取（损坏/HEIC 等）：{bad[:10]}"
              f"{'...' if len(bad) > 10 else ''}")
    print(json.dumps({
        "total": len(photos), "ok": len(oks),
        "skip": [r[0] for r in rows if r[1] == "skip"],
        "forced": [r[0] for r in rows if r[2] == "forced"],
        "read_error": bad,
        "flags": {fl: sum(1 for r in oks if fl in r[4])
                  for fl in ("padded", "scale_capped", "clipped")},
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
