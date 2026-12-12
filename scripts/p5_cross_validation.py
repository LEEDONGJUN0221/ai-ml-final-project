
# 실험 비교: 영상 단위 4겹 교차 검증을 시드 3개로 반복해 평균과 표준편차를 냈다.
# 겹마다 클래스별 영상 2편을 검증으로 두고, 30에포크를 마친 모델로 평가했다.

from pathlib import Path
import sys
import json
import csv
from importlib import import_module

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import confusion_matrix, f1_score, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

p1_2 = import_module("p1_2_post_processing")
p2 = import_module("p2_create_dataset")
p3 = import_module("p3_train_mlp")

RESULT_DIR = ROOT / "results" / "cv"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 4
SEEDS = [0, 1, 2]


def load_videos():
    videos = []
    class_dirs = sorted(p for p in p2.INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    for class_dir in class_dirs:
        for path in sorted(class_dir.glob("*.npz")):
            image, fps = p2.load_image_keypoints(path)
            videos.append({
                "name": path.stem,
                "label": labels[class_dir.name],
                "motion": p2.load_raw_keypoints(path),
                "image": image,
                "fps": fps,
            })
    return videos, labels


def assign_folds(videos):
    rng = np.random.default_rng(p2.SEED)
    for label in sorted({v["label"] for v in videos}):
        idx = [i for i, v in enumerate(videos) if v["label"] == label]
        idx = [idx[i] for i in rng.permutation(len(idx))]
        for k, i in enumerate(idx):
            videos[i]["fold"] = k % N_FOLDS


def make_windows(features):
    windows = []
    for start in range(0, len(features) - p2.SEQ_LENGTH + 1, p2.STRIDE):
        windows.append(features[start:start + p2.SEQ_LENGTH])
    return windows


def still_windows(v, fps):
    lift = image_height(p2.resample(v["image"], fps))[:, 1]
    return [w.max() < p2.STILL_LIFT for w in make_windows(lift)]


def build_split(videos, feature_fn, fold, speeds=(1.0,), drop_label=None):
    X_train, y_train, X_val, y_val, val_video = [], [], [], [], []
    for vi, v in enumerate(videos):
        if v["fold"] == fold:
            windows = make_windows(feature_fn(v["motion"], v["image"], v["fps"]))
            X_val += windows
            y_val += [v["label"]] * len(windows)
            val_video += [vi] * len(windows)
        else:
            # 속도 증강: fps를 바꿔 읽으면 30fps로 맞출 때 동작이 느리거나 빠르게 늘어난다.
            for speed in speeds:
                windows = make_windows(feature_fn(v["motion"], v["image"], v["fps"] * speed))
                if v["label"] == drop_label:
                    # p2와 같이 발이 뜨지 않은 점프 스쿼트 구간은 학습에서 뺀다. 검증 구간은 그대로 둔다.
                    windows = [w for w, still in zip(windows, still_windows(v, v["fps"] * speed)) if not still]
                X_train += windows
                y_train += [v["label"]] * len(windows)
    return (np.asarray(X_train, np.float32), np.asarray(y_train, np.int64),
            np.asarray(X_val, np.float32), np.asarray(y_val, np.int64),
            np.asarray(val_video))


def train_model(model, X_train, y_train, seed):
    torch.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=p3.BATCH_SIZE, shuffle=True
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=p3.LEARNING_RATE)
    for _ in range(p3.EPOCHS):
        model.train()
        for X, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def standardize(X_train, X_val):
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-6
    return ((X_train - mean) / std).astype(np.float32), ((X_val - mean) / std).astype(np.float32)


def run(name, feature_fn, model_fn, videos, labels, scale=False, speeds=(1.0,), drop_still=False):
    n_cls = len(labels)
    drop_label = labels["jump_squat"] if drop_still else None
    runs = []
    for seed in SEEDS:
        win_true, win_pred, vid_true, vid_pred, per_video = [], [], [], [], []
        for fold in range(N_FOLDS):
            X_tr, y_tr, X_va, y_va, va_vid = build_split(videos, feature_fn, fold, speeds, drop_label)
            if scale:
                X_tr, X_va = standardize(X_tr, X_va)
            torch.manual_seed(seed)
            model = train_model(model_fn(X_tr.shape[1:], n_cls), X_tr, y_tr, seed)
            prob = predict(model, X_va)
            win_true += y_va.tolist()
            win_pred += prob.argmax(1).tolist()
            for vi in np.unique(va_vid):
                mean_prob = prob[va_vid == vi].mean(0)
                vid_true.append(videos[vi]["label"])
                vid_pred.append(int(mean_prob.argmax()))
                per_video.append({
                    "video": videos[vi]["name"],
                    "window_acc": float((prob[va_vid == vi].argmax(1) == videos[vi]["label"]).mean()),
                    "mean_prob": [round(float(p), 3) for p in mean_prob],
                    "window_prob": np.round(prob[va_vid == vi], 3).tolist(),
                })
        runs.append({
            "win_acc": float(np.mean(np.array(win_true) == np.array(win_pred))),
            "win_f1": float(f1_score(win_true, win_pred, average="macro")),
            "vid_acc": float(np.mean(np.array(vid_true) == np.array(vid_pred))),
            "cm": confusion_matrix(win_true, win_pred, labels=list(range(n_cls))).tolist(),
            "vid_cm": confusion_matrix(vid_true, vid_pred, labels=list(range(n_cls))).tolist(),
            "per_video": per_video,
        })
    summary = {
        "name": name,
        "labels": labels,
        "input_shape": list(X_tr.shape[1:]),
        **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in ["win_acc", "win_f1", "vid_acc"]},
        **{f"{k}_std": float(np.std([r[k] for r in runs])) for k in ["win_acc", "win_f1", "vid_acc"]},
        "cm_sum": np.sum([r["cm"] for r in runs], axis=0).tolist(),
        "vid_cm_sum": np.sum([r["vid_cm"] for r in runs], axis=0).tolist(),
        "runs": runs,
    }
    with open(RESULT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    class_names = sorted(labels, key=labels.get)
    ConfusionMatrixDisplay(np.array(summary["cm_sum"]), display_labels=class_names).plot(cmap="Blues")
    plt.title(f"{name}\n(30-frame windows, 4 folds x {len(SEEDS)} seeds)")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{name}_cm.png", dpi=150)
    plt.close()
    print(f"{name}: window acc {summary['win_acc_mean']:.3f}±{summary['win_acc_std']:.3f} | "
          f"macro F1 {summary['win_f1_mean']:.3f}±{summary['win_f1_std']:.3f} | "
          f"video acc {summary['vid_acc_mean']:.3f}±{summary['vid_acc_std']:.3f}", flush=True)
    return summary


def image_height(image):
    y = image[:, :, 1]
    feet = y[:, 29:33].max(axis=1)
    ground = np.percentile(feet, 95)
    hip = y[:, [23, 24]].mean(axis=1)
    shoulder = y[:, [11, 12]].mean(axis=1)
    torso = np.median(hip - shoulder)
    return np.stack([(ground - hip) / torso, (ground - feet) / torso], axis=1)


def make_features(fps30=False, height=False, velocity=False, image=False, body=False,
                  world=True, image_pose=False, body_xz=False, legs=False):
    def feature_fn(motion, image_kp, fps):
        if fps30:
            motion, image_kp, fps = p2.resample(motion, fps), p2.resample(image_kp, fps), p2.TARGET_FPS
        if height:
            motion = p1_2.create_height_corrected_target(motion)
        if body:
            motion = motion[:, p2.BODY_JOINTS]
        x = motion.reshape(len(motion), -1) if world else np.zeros((len(motion), 0))
        if body_xz:
            joints = p2.LEG_JOINTS if legs else p2.BODY_JOINTS
            x = np.concatenate([x, p2.body_frame(motion, joints), p2.image_pose(image_kp, joints)[:, len(joints):]], axis=1)
        if image_pose:
            x = np.concatenate([x, p2.image_pose(image_kp)], axis=1)
        if image:
            x = np.concatenate([x, image_height(image_kp)], axis=1)
        if velocity:
            v = np.diff(x, axis=0, prepend=x[:1]) * fps
            x = np.concatenate([x, v], axis=1)
        return x
    return feature_fn


def mlp(input_shape, n_cls):
    return p3.ActionMLP(input_size=int(np.prod(input_shape)), num_classes=n_cls)


def lstm(input_shape, n_cls):
    return p3.ActionLSTM(input_size=input_shape[-1], num_classes=n_cls)


SPEEDS = (0.8, 1.0, 1.25)
IMAGE_POSE = dict(fps30=True, velocity=True, world=False, image_pose=True)
BODY_XZ = dict(fps30=True, velocity=True, world=False, body_xz=True)
FINAL = dict(fps30=True, velocity=True, world=False, body_xz=True, legs=True)

EXPERIMENTS = {
    "E0_baseline_mlp": dict(feature_fn=make_features(), model_fn=mlp),
    "E1_lstm": dict(feature_fn=make_features(), model_fn=lstm),
    "E2_velocity": dict(feature_fn=make_features(velocity=True), model_fn=mlp),
    "E3_fps30": dict(feature_fn=make_features(fps30=True, velocity=True), model_fn=mlp),
    "E4_p1_2_height": dict(feature_fn=make_features(fps30=True, height=True, velocity=True), model_fn=mlp),
    "E5_image_height": dict(feature_fn=make_features(fps30=True, velocity=True, image=True), model_fn=mlp),
    "E6_standardize": dict(feature_fn=make_features(fps30=True, velocity=True, image=True), model_fn=mlp,
                           scale=True),
    "E7_body_joints": dict(feature_fn=make_features(fps30=True, velocity=True, image=True, body=True), model_fn=mlp),
    "E8_speed_aug": dict(feature_fn=make_features(fps30=True, velocity=True, image=True, body=True), model_fn=mlp,
                         speeds=SPEEDS),
    "E9_image_pose": dict(feature_fn=make_features(**IMAGE_POSE), model_fn=mlp),
    "E10_image_pose_lstm": dict(feature_fn=make_features(**IMAGE_POSE), model_fn=lstm),
    "E11_image_pose_speed_aug": dict(feature_fn=make_features(**IMAGE_POSE), model_fn=mlp, speeds=SPEEDS),
    "E12_drop_still_jump": dict(feature_fn=make_features(**IMAGE_POSE), model_fn=mlp, drop_still=True),
    "E13_body_frame": dict(feature_fn=make_features(**BODY_XZ), model_fn=mlp, drop_still=True),
    "E14_leg_joints": dict(feature_fn=make_features(**FINAL), model_fn=mlp, drop_still=True),
    "E15_leg_joints_lstm": dict(feature_fn=make_features(**FINAL), model_fn=lstm, drop_still=True),
}


def write_summary():
    rows = []
    for name in EXPERIMENTS:
        path = RESULT_DIR / f"{name}.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        rows.append([name, "x".join(map(str, s["input_shape"])),
                     f"{s['win_acc_mean']:.3f}", f"{s['win_acc_std']:.3f}",
                     f"{s['win_f1_mean']:.3f}", f"{s['win_f1_std']:.3f}",
                     f"{s['vid_acc_mean']:.3f}", f"{s['vid_acc_std']:.3f}"])
    with open(RESULT_DIR / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "input_shape", "window_acc_mean", "window_acc_std",
                         "macro_f1_mean", "macro_f1_std", "video_acc_mean", "video_acc_std"])
        writer.writerows(rows)


if __name__ == "__main__":
    videos, labels = load_videos()
    assign_folds(videos)
    print("labels:", labels)
    for k in range(N_FOLDS):
        print(f"fold {k}:", [v["name"] for v in videos if v["fold"] == k])
    names = sys.argv[1:] or list(EXPERIMENTS)
    for name in names:
        run(name, videos=videos, labels=labels, **EXPERIMENTS[name])
    write_summary()
