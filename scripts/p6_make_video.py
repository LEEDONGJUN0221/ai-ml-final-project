
# 데모 영상: 원본 영상(2D 골격) | Unity 캐릭터 | 예측 라벨과 신뢰도 | 구간별 확률 그래프를 한 화면에 그렸다.
# p4가 저장한 results/test/<영상>.json을 읽어 테스트 영상을 차례로 이어 붙인다.
# 테스트 영상은 YouTube CC BY 영상이라 클립마다 화면 아래에 출처를 표시했다(data/영상_목록.csv).

from pathlib import Path
import sys
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results" / "test"
UNITY_DIR = ROOT / "results" / "unity"
OUTPUT_PATH = ROOT / "results" / "video" / "demo.mp4"

OUT_FPS = 30
CANVAS_W = 1920
PANEL_H = 720
BANNER_H = 70
BAR_H = 170
CREDIT_H = 40
FONT_FILES = ["C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc"]
TITLE_SEC = 3
COLORS = {"squat": (224, 125, 37), "jump_squat": (48, 114, 244), "lunge": (148, 184, 0)}
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]


def frame_probabilities(window_prob, n_frames, fps, window_sec, stride_sec):
    window_prob = np.asarray(window_prob)
    out = np.zeros((n_frames, window_prob.shape[1]))
    count = np.zeros(n_frames)
    for k, prob in enumerate(window_prob):
        a = int(round(k * stride_sec * fps))
        b = min(n_frames, int(round((k * stride_sec + window_sec) * fps)))
        out[a:b] += prob
        count[a:b] += 1
    last = int(np.max(np.nonzero(count))) if count.any() else 0
    out[last + 1:] = out[last]
    count[last + 1:] = count[last]
    return out / np.maximum(count, 1)[:, None]


def draw_skeleton(frame, pts):
    h, w = frame.shape[:2]
    p = [(int(x * w), int(y * h)) for x, y in pts]
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, p[a], p[b], (255, 255, 255), 3, cv2.LINE_AA)
    for q in p[11:33]:
        cv2.circle(frame, q, 4, (0, 200, 255), -1, cv2.LINE_AA)


def draw_bar(probs, t_index, class_names, true_label):
    bar = np.full((BAR_H, CANVAS_W, 3), 250, np.uint8)
    x = np.linspace(20, CANVAS_W - 20, len(probs)).astype(int)
    top, bottom = 15, BAR_H - 35
    wrong = probs.argmax(1) != class_names.index(true_label)
    for i in np.nonzero(wrong)[0]:
        cv2.line(bar, (x[i], top), (x[i], bottom), (215, 215, 255), 2)
    for c, name in enumerate(class_names):
        y = (bottom - probs[:, c] * (bottom - top)).astype(int)
        cv2.polylines(bar, [np.stack([x, y], 1)], False, COLORS[name], 2, cv2.LINE_AA)
        cv2.putText(bar, name, (20 + 180 * c, BAR_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[name], 2, cv2.LINE_AA)
    put_text(bar, "red: wrong prediction", (CANVAS_W - 20, BAR_H - 10), 0.6, (90, 90, 220), 2, "right")
    cv2.line(bar, (x[t_index], top - 10), (x[t_index], bottom + 5), (0, 0, 0), 2)
    return bar


def put_text(img, text, org, scale, color, thickness, align="left"):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = org[0] - w if align == "right" else org[0] - w // 2 if align == "center" else org[0]
    cv2.putText(img, text, (x, org[1]), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def fit_width(view):
    if view.shape[1] > CANVAS_W:
        view = cv2.resize(view, (CANVAS_W, int(view.shape[0] * CANVAS_W / view.shape[1])))
    canvas = np.zeros((PANEL_H, CANVAS_W, 3), np.uint8)
    y0 = (PANEL_H - view.shape[0]) // 2
    x0 = (CANVAS_W - view.shape[1]) // 2
    canvas[y0:y0 + view.shape[0], x0:x0 + view.shape[1]] = view
    return canvas


def load_sources():
    with open(ROOT / "data" / "영상_목록.csv", encoding="utf-8-sig") as f:
        return {Path(r["local_clip"]).stem: r for r in csv.DictReader(f)}


def credit_strip(row):
    strip = Image.new("RGB", (CANVAS_W, CREDIT_H), (30, 30, 30))
    if row is not None:
        text = (f"Source: \"{row['source_title']}\" by {row['uploader']} (youtube.com/watch?v={row['source_id']}), "
                f"CC BY. Trimmed to {row['source_start_s']}-{row['source_end_s']} s, skeleton drawn.")
        text = "".join(ch for ch in text if ord(ch) <= 0xFFFF)  # 이모지는 글꼴에 없어 뺀다.
        font = next((ImageFont.truetype(p, 20) for p in FONT_FILES if Path(p).exists()), ImageFont.load_default())
        ImageDraw.Draw(strip).text((20, 8), text, font=font, fill=(220, 220, 220))
    return np.array(strip)[:, :, ::-1]


def title_frame(class_names):
    frame = np.full((BANNER_H + PANEL_H + BAR_H + CREDIT_H, CANVAS_W, 3), 30, np.uint8)
    h = frame.shape[0]
    put_text(frame, "Bodyweight exercise classification (test videos)", (CANVAS_W // 2, h // 2 - 60),
             1.8, (240, 240, 240), 3, "center")
    for c, name in enumerate(class_names):
        put_text(frame, name, (CANVAS_W * (c + 1) // (len(class_names) + 1), h // 2 + 80),
                 1.6, COLORS[name], 3, "center")
    return frame


def clip_frames(pred, source):
    true_label = pred["true_label"]
    class_names = pred["class_names"]
    stem = pred["video"]
    video_path = ROOT / "data" / "raw_videos" / "test" / true_label / f"{stem}.mp4"
    kp = np.load(ROOT / "data" / "test_keypoints" / true_label / f"{stem}.npz", allow_pickle=True)
    image = kp["image"]
    detected = image[::33, 0].astype(int)
    image = image[:, 2:4].astype(float).reshape(-1, 33, 2)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    probs = frame_probabilities(pred["window_prob"], len(detected), fps, pred["window_sec"], pred["stride_sec"])

    credit = credit_strip(source)
    t = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t += 1
        k = min(int(np.searchsorted(detected, t)), len(detected) - 1)
        if detected[k] == t:
            draw_skeleton(frame, image[k])
        frame = cv2.resize(frame, (int(frame.shape[1] * PANEL_H / frame.shape[0]), PANEL_H))
        panels = [frame]
        render_path = UNITY_DIR / stem / f"{k:05d}.png"
        if render_path.exists():
            render = cv2.imdecode(np.fromfile(str(render_path), np.uint8), cv2.IMREAD_COLOR)  # cv2.imread는 한글 경로를 읽지 못한다.
            panels.append(cv2.resize(render, (int(render.shape[1] * PANEL_H / render.shape[0]), PANEL_H)))
        view = fit_width(np.hstack(panels))

        c = int(probs[k].argmax())
        correct = class_names[c] == true_label
        color = (40, 170, 40) if correct else (40, 40, 220)
        banner = np.full((BANNER_H, CANVAS_W, 3), 30, np.uint8)
        put_text(banner, f"Pred: {class_names[c]}  {probs[k, c] * 100:.0f}%", (20, 50), 1.4, color, 3)
        put_text(banner, f"True: {true_label}   ({stem})", (CANVAS_W - 20, 50), 1.1, (230, 230, 230), 2, "right")
        out = np.vstack([banner, view, draw_bar(probs, k, class_names, true_label), credit])
        if not correct:
            cv2.rectangle(out, (0, 0), (CANVAS_W - 1, BANNER_H + PANEL_H - 1), (40, 40, 220), 8)

        # 원본 fps가 영상마다 달라 30fps에 맞춰 프레임을 건너뛰거나 반복했다.
        repeat = int((t + 1) * OUT_FPS / fps) - int(t * OUT_FPS / fps)
        for _ in range(repeat):
            yield out
    cap.release()


def main():
    stems = sys.argv[1:] or [p.stem for p in sorted(PRED_DIR.glob("*.json")) if p.stem != "test_summary"]
    if not stems:
        raise RuntimeError(f"No predictions found: {PRED_DIR} (run p4_predict.py first)")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sources = load_sources()
    writer = None
    for stem in stems:
        with open(PRED_DIR / f"{stem}.json", encoding="utf-8") as f:
            pred = json.load(f)
        if writer is None:
            title = title_frame(pred["class_names"])
            writer = cv2.VideoWriter(str(OUTPUT_PATH), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS,
                                     (title.shape[1], title.shape[0]))
            for _ in range(TITLE_SEC * OUT_FPS):
                writer.write(title)
        for frame in clip_frames(pred, sources.get(stem)):
            writer.write(frame)
        print(f"Added: {stem} ({pred['predicted_label']})")

    writer.release()
    print(f"Saved video: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
