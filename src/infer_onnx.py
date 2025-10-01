import argparse
import onnxruntime as ort
import numpy as np
import yaml
import torch
import os
import time
from PIL import Image
from torchvision import transforms

from utils import get_infer_transform, load_class_names


def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def main(onnx_path, img_path, cfg_path):
    
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    img_size = int(cfg["img_size"])
    class_names = load_class_names(cfg["class_names_file"])

    
    tf = get_infer_transform(img_size)
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).numpy()

    
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    t0 = time.time()
    logits = sess.run(["logits"], {"input": x})[0]
    dt = (time.time() - t0) * 1000

    
    probs = softmax(logits)
    idx = int(np.argmax(probs, axis=1)[0])
    conf = float(probs[0, idx])

    print(f"Predicted: {class_names[idx]}  confidence={conf:.3f}  latency_ms={dt:.2f}")
    return class_names[idx], conf, dt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, default="./models/model.onnx")
    parser.add_argument("--img", type=str, required=True)
    parser.add_argument("--cfg", type=str, default="./src/configs/default.yaml")
    args = parser.parse_args()

    main(args.onnx, args.img, args.cfg)
