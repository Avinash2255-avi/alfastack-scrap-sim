import argparse
import os
import csv
import time
import yaml
from glob import glob
from datetime import datetime

import onnxruntime as ort
import numpy as np
from PIL import Image

from utils import get_infer_transform, load_class_names


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def main(folder, onnx_path, out_csv, cfg_path, interval, threshold):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    img_size = int(cfg["img_size"])
    class_names = load_class_names(cfg["class_names_file"])

    if threshold is None:
        threshold = float(cfg.get("confidence_threshold", 0.60))

    tf = get_infer_transform(img_size)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    images = sorted(glob(os.path.join(folder, "*")))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "filename", "pred_class", "confidence", "low_conf"])

        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            x = tf(img).unsqueeze(0).numpy()
            logits = sess.run(["logits"], {"input": x})[0]

            probs = softmax(logits)
            idx = int(np.argmax(probs, axis=1)[0])
            conf = float(probs[0, idx])
            pred = class_names[idx]

            low_conf = conf < threshold
            ts = datetime.now().isoformat(timespec="seconds")

            print(f"[{ts}] {os.path.basename(img_path)} -> {pred} ({conf:.3f})"
                  + ("  [LOW CONF]" if low_conf else ""))

            writer.writerow([ts, os.path.basename(img_path), pred, f"{conf:.4f}", str(low_conf)])
            f.flush()

            time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, default="./data/sim_frames")
    parser.add_argument("--onnx", type=str, default="./models/model.onnx")
    parser.add_argument("--out_csv", type=str, default="./results/sim_results.csv")
    parser.add_argument("--cfg", type=str, default="./src/configs/default.yaml")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between frames")
    parser.add_argument("--threshold", type=float, default=None, help="low confidence threshold")
    args = parser.parse_args()

    main(args.folder, args.onnx, args.out_csv, args.cfg, args.interval, args.threshold)
