import os
import csv
import shutil


def main(csv_path, frames_root="./data/sim_frames",
         out_dir="./results/overrides", retrain_queue="./data/retrain_queue"):

    
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(retrain_queue, exist_ok=True)

    
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    corrected = []

    for row in rows:
        fname = row["filename"]
        pred = row["pred_class"]
        conf = row["confidence"]
        low = row["low_conf"]

        print(f"\nFile: {fname}  Pred: {pred}  Conf: {conf}  LowConf: {low}")

        ans = input("Is prediction correct? [Y/n]: ").strip().lower() or "y"
        if ans == "y":
            continue

        true_cls = input("Enter correct class name: ").strip()
        corrected.append({**row, "correct_class": true_cls})

        
        src = os.path.join(frames_root, fname)
        dst = os.path.join(retrain_queue, true_cls)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(src, os.path.join(dst, fname))

    
    if corrected:
        out_csv = os.path.join(out_dir, "manual_overrides.csv")
        fieldnames = list(corrected[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(corrected)
        print(f"\n✅ Saved corrections to {out_csv}")
    else:
        print("\nNo overrides recorded.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="./results/sim_results.csv")
    parser.add_argument("--frames_root", type=str, default="./data/sim_frames")
    parser.add_argument("--out_dir", type=str, default="./results/overrides")
    parser.add_argument("--retrain_queue", type=str, default="./data/retrain_queue")
    args = parser.parse_args()

    main(args.csv, args.frames_root, args.out_dir, args.retrain_queue)
