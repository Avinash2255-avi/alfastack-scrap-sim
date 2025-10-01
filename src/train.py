import argparse, os, yaml, time
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
import pandas as pd
from tqdm import tqdm

from utils import get_device, get_train_transform, get_infer_transform
from models import create_model


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = []
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, device, class_names):
    model.eval()
    preds, gts = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device)
        logits = model(x)
        p = torch.argmax(logits, dim=1).cpu().numpy()
        preds.extend(list(p))
        gts.extend(list(y.numpy()))
    acc = accuracy_score(gts, preds)
    prec = precision_score(gts, preds, average="macro", zero_division=0)
    rec = recall_score(gts, preds, average="macro", zero_division=0)
    cm = confusion_matrix(gts, preds, labels=list(range(len(class_names))))
    report = classification_report(
        gts, preds, target_names=class_names, zero_division=0
    )
    return acc, prec, rec, cm, report


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), va="center", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = cfg["data_dir"]
    train_dir = cfg.get("train_dir", os.path.join(data_dir, "train"))
    val_dir = cfg.get("val_dir", os.path.join(data_dir, "val"))
    out_dir = cfg.get("out_dir", ".")
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "models"))
    ensure_dir(os.path.join(out_dir, "results"))

    num_classes = int(cfg["num_classes"])
    class_names_file = cfg.get("class_names_file", os.path.join(data_dir, "classes.txt"))
    if os.path.exists(class_names_file):
        with open(class_names_file, "r", encoding="utf-8") as f:
            class_names = [ln.strip() for ln in f if ln.strip()]
    else:
        
        class_names = sorted(
            [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
        )
        with open(class_names_file, "w", encoding="utf-8") as f:
            for c in class_names:
                f.write(c + "\n")
    assert (
        len(class_names) == num_classes
    ), f"num_classes={num_classes} but found {len(class_names)} classes."

    img_size = int(cfg["img_size"])
    batch_size = int(cfg["batch_size"])
    num_workers = int(cfg["num_workers"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    patience = int(cfg["patience"])
    model_name = cfg["model_name"]

    device = get_device()
    print(f"Using device: {device}")

    
    train_tf = get_train_transform(img_size)
    val_tf = get_infer_transform(img_size)

    if os.path.exists(val_dir) and len(os.listdir(val_dir)) > 0:
        ds_train = datasets.ImageFolder(train_dir, transform=train_tf)
        ds_val = datasets.ImageFolder(val_dir, transform=val_tf)
    else:
        ds_all = datasets.ImageFolder(train_dir, transform=train_tf)
        n_total = len(ds_all)
        n_val = max(1, int(0.15 * n_total))
        n_train = n_total - n_val
        ds_train, ds_val = random_split(ds_all, [n_train, n_val])
        ds_val.dataset.transform = val_tf

    dl_train = DataLoader(
        ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    dl_val = DataLoader(
        ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model = create_model(model_name, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )

    best_acc = 0.0
    best_path = os.path.join(out_dir, "models", "best_model.pth")
    history = []

    no_improve = 0
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        tr_loss = train_one_epoch(model, dl_train, criterion, optimizer, device)
        acc, prec, rec, cm, report = evaluate(model, dl_val, device, class_names)
        scheduler.step(acc)

        print(
            f"train_loss={tr_loss:.4f}  val_acc={acc:.4f}  precision={prec:.4f}  recall={rec:.4f}"
        )
        print(report)

        
        cm_path = os.path.join(out_dir, "results", f"confusion_matrix_epoch{epoch}.png")
        plot_confusion_matrix(cm, class_names, cm_path)

        history.append(
            {"epoch": epoch, "train_loss": tr_loss, "val_acc": acc, "precision": prec, "recall": rec}
        )
        pd.DataFrame(history).to_csv(
            os.path.join(out_dir, "results", "training_history.csv"), index=False
        )

        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": img_size,
                },
                best_path,
            )
            no_improve = 0
            print(f"Saved new best model to {best_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print("Early stopping.")
                break

    print(f"Best val_acc: {best_acc:.4f}")
    torch.save(
        model.state_dict(), os.path.join(out_dir, "models", "last_model_state_only.pth")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="./src/configs/default.yaml")
    args = parser.parse_args()
    main(args.cfg)
