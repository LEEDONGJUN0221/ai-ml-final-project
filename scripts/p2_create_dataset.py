
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
TARGET_FPS = 30  # [4]
BODY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]  # [4]
LEG_JOINTS = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]  # [12] 팔을 흔드는 스쿼트를 점프로 봐서 팔 관절은 뺐다.
N_FEATURES = len(LEG_JOINTS) * 6  # [4][11][12] 관절마다 x·z·y 위치와 속도
STILL_LIFT = 0.05  # [10] 스쿼트 구간에서 발 들림 최댓값은 몸통 길이의 0.039배였다.
FOOT = [2 * len(LEG_JOINTS) + LEG_JOINTS.index(j) for j in (29, 30, 31, 32)]  # [10][11] 특징에서 발 관절 y의 열

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)


# [4] 월드 좌표는 골반이 원점이라 몸 전체가 뜨는 높이가 없다. 화면 좌표의 관절을
#     지면과 몸통 길이 기준으로 바꾸고, 30fps로 맞춘 뒤 속도를 붙였다.
def load_image_keypoints(path):
    data = np.load(path, allow_pickle=True)
    image = data["image"]
    n_frames = len(np.unique(image[:, 0]))
    return image[:, 2:4].astype(np.float64).reshape(n_frames, 33, 2), float(data["fps"])


def resample(seq, fps):
    t = np.arange(len(seq)) / fps
    t_new = np.arange(0, t[-1] + 1e-9, 1 / TARGET_FPS)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_new, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_new),) + seq.shape[1:])


def image_pose(image, joints=BODY_JOINTS):
    x, y = image[:, joints, 0], image[:, joints, 1]
    ground = np.percentile(image[:, 29:33, 1].max(axis=1), 95)
    hip_x = image[:, [23, 24], 0].mean(axis=1, keepdims=True)
    torso = np.median(image[:, [23, 24], 1].mean(axis=1) - image[:, [11, 12], 1].mean(axis=1))
    return np.concatenate([(x - hip_x) / torso, (ground - y) / torso], axis=1)


# [11] 화면 x는 촬영 각도에 따라 달라진다. 월드 좌표를 골반 선이 x축이 되게 돌려
#      좌우(x)·앞뒤(z) 위치를 얻고, 화면 x 대신 썼다.
def body_frame(motion, joints=BODY_JOINTS):
    hip = motion[:, 23] - motion[:, 24]
    angle = np.median(np.arctan2(hip[:, 2], hip[:, 0]))
    c, s = np.cos(angle), np.sin(angle)
    x = motion[:, :, 0] * c + motion[:, :, 2] * s
    z = motion[:, :, 2] * c - motion[:, :, 0] * s
    torso = np.median(np.linalg.norm(motion[:, [23, 24]].mean(axis=1) - motion[:, [11, 12]].mean(axis=1), axis=1))
    return np.concatenate([x[:, joints], z[:, joints]], axis=1) / torso


def create_features(path):
    image, fps = load_image_keypoints(path)
    motion = load_raw_keypoints(path)
    height = image_pose(resample(image, fps), LEG_JOINTS)[:, len(LEG_JOINTS):]
    pose = np.concatenate([body_frame(resample(motion, fps), LEG_JOINTS), height], axis=1)  # [11][12]
    velocity = np.diff(pose, axis=0, prepend=pose[:1]) * TARGET_FPS
    return np.concatenate([pose, velocity], axis=1)


def create_sequences(features):
    """
    features: (T, 60)  [4][11][12]
    return: (N, SEQ_LENGTH, 60)
    """
    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or Inf")

    sequences = []

    for start in range(0, len(features) - SEQ_LENGTH + 1, STRIDE):
        sequences.append(features[start:start + SEQ_LENGTH])

    return sequences


# [10] y 위치는 지면 기준이므로, 가장 낮은 발 관절의 값이 그 프레임의 발 들림이다.
def foot_lift(sequence):
    return sequence[:, FOOT].min(axis=1).max()


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                # motion = load_raw_keypoints(path)

                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                features = create_features(path)  # [4]

                sequences = create_sequences(features)

                # [10] 발이 뜨지 않은 점프 스쿼트 구간(뛰기 직전 등)은 학습에서 뺐다.
                if split == "train" and class_dir.name == "jump_squat":
                    sequences = [s for s in sequences if foot_lift(s) >= STILL_LIFT]

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
