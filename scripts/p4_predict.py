
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.viser_test import PoseViser
from importlib import import_module

# Import the same model used during training
ActionLSTM = import_module("p3_train_mlp").ActionLSTM  # [5]
p2 = import_module("p2_create_dataset")  # [4]
p1_2 = import_module("p1_2_post_processing")  # [7]

MODEL_PATH = ROOT / "checkpoints" / "best_lstm.pth"  # [5]
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# Change this to the keypoint file you want to test
INPUT_PATH = ROOT / "data" / "test_keypoints" / "forehand" / "Fonseca_side_view_practice_session.npz"
TEST_DIR = ROOT / "data" / "test_keypoints"  # [6]
RESULT_DIR = ROOT / "results" / "test"  # [6]

SEQ_LENGTH = 30
STRIDE = 15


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



def create_sequences(path):
    """[4] Convert keypoints to (N, 30, 60) with the same features as p2."""

    sequences = p2.create_sequences(p2.create_features(path))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


def predict(model, path, device):
    sequences = create_sequences(path)
    X = torch.from_numpy(sequences).to(device)

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    return probabilities.cpu().numpy()


def save_test_results(y_true, y_pred, win_true, win_pred, class_names):
    # [6] 테스트 영상 전체의 정확도와 혼동 행렬을 저장했다.
    from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = list(range(len(class_names)))
    summary = {
        "video_accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "window_accuracy": float(np.mean(np.array(win_true) == np.array(win_pred))),
        "video_confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
        "window_confusion_matrix": confusion_matrix(win_true, win_pred, labels=ids).tolist(),
        "window_report": classification_report(win_true, win_pred, labels=ids, target_names=class_names,
                                               output_dict=True, zero_division=0),
    }
    with open(RESULT_DIR / "test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(classification_report(win_true, win_pred, labels=ids, target_names=class_names, zero_division=0))
    print(f"Video accuracy: {summary['video_accuracy']:.3f}")

    cm = np.array(summary["window_confusion_matrix"])
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title("Test confusion matrix (30-frame windows)")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close()


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(labels))]

    # Load trained model
    # model = ActionMLP(num_classes=len(labels)).to(device)
    model = ActionLSTM(input_size=p2.N_FEATURES, num_classes=len(labels)).to(device)  # [5]
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    # [6] 인자가 없으면 test_keypoints의 영상을 모두 예측해 results/test에 저장한다.
    #     파일을 인자로 주면 그 영상만 예측한다. Viser 재생은 끝나지 않으므로 --view를 줄 때만 실행한다.
    args = [a for a in sys.argv[1:] if a != "--view"]
    input_paths = [Path(args[0])] if args else sorted(TEST_DIR.glob("*/*.npz"))
    if not input_paths:
        raise RuntimeError(f"No test keypoints found: {TEST_DIR}")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, win_true, win_pred = [], [], [], []

    for input_path in input_paths:
        motion = load_raw_keypoints(input_path)
        probabilities = predict(model, input_path, device)

        # Average probabilities across all windows
        avg_probabilities = probabilities.mean(axis=0)

        predicted_id = int(avg_probabilities.argmax())
        predicted_label = id_to_label[predicted_id]

        print(f"\nInput: {input_path.name}")
        print(f"Frames: {len(motion)}")
        print(f"Sequences: {len(probabilities)}")

        print("Prediction probabilities:")
        for i, probability in enumerate(avg_probabilities):
            print(f"  {id_to_label[i]}: {probability:.4f}")

        print(f"Predicted action: {predicted_label}")

        with open(RESULT_DIR / f"{input_path.stem}.json", "w", encoding="utf-8") as f:
            json.dump({
                "video": input_path.stem,
                "true_label": input_path.parent.name,
                "predicted_label": predicted_label,
                "class_names": class_names,
                "mean_prob": avg_probabilities.round(4).tolist(),
                "window_prob": probabilities.round(4).tolist(),
                "window_sec": SEQ_LENGTH / p2.TARGET_FPS,
                "stride_sec": STRIDE / p2.TARGET_FPS,
            }, f, indent=1, ensure_ascii=False)

        if input_path.parent.name in labels:
            true_id = labels[input_path.parent.name]
            y_true.append(true_id)
            y_pred.append(predicted_id)
            win_true += [true_id] * len(probabilities)
            win_pred += probabilities.argmax(axis=1).tolist()

        # Export keypoints for Unity
        OUTPUT_PATH = (
            ROOT / "data" / "output" /
            f"{input_path.stem}_{predicted_label}.csv"
        )

        # [7] 월드 좌표는 골반이 원점이라 그대로 내보내면 Unity 캐릭터의 다리가 바닥 아래로 내려간다.
        #     p1_2의 높이 보정으로 발끝을 바닥에 맞춘 뒤 내보냈다.
        export_unity_csv(p1_2.create_height_corrected_target(motion), OUTPUT_PATH)

    if not args and y_true:
        save_test_results(y_true, y_pred, win_true, win_pred, class_names)

    if "--view" not in sys.argv:
        return

    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id]),
        disabled=True
    )

    vis.play_sequence(motion)


if __name__ == "__main__":
    main()
