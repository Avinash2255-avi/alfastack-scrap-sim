import argparse
import os
import torch
import yaml

from models import create_model


def main(cfg_path, ckpt_path, onnx_out):
    
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    num_classes = int(cfg["num_classes"])
    model_name = cfg["model_name"]
    img_size = int(cfg["img_size"])

    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = create_model(model_name, num_classes=num_classes, pretrained=False)

    if "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    
    dummy = torch.randn(1, 3, img_size, img_size)

    
    torch.onnx.export(
        model,
        dummy,
        onnx_out,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    print(f"✅ Exported ONNX model to: {onnx_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./src/configs/default.yaml")
    parser.add_argument("--ckpt", type=str, default="./models/best_model.pth")
    parser.add_argument("--out", type=str, default="./models/model.onnx")
    args = parser.parse_args()

    main(args.cfg, args.ckpt, args.out)
