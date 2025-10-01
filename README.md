End-to-End ML Pipeline for Real-Time Material Classification (Scrap Simulation Challenge)

This project is a compact pipeline that trains a 5-class material classifier (cardboard, glass, metal, paper, plastic), exports the model to ONNX, and runs a simple real-time conveyor simulation to test predictions and flag low-confidence cases.

Dataset Choice

For this assignment I used the TrashNet dataset, which already provides the five categories we need (cardboard, glass, metal, paper, plastic). The code is flexible though—any dataset arranged in ImageFolder style with 5 or more classes can be used. You just need to update:

data/train (and optionally data/val)

src/configs/default.yaml (num_classes, class_names_file)

Project Structure
alfastack-scrap-sim/
├── data/                  # dataset folders
│   ├── train/             # training data
│   ├── val/               # validation data (optional)
│   ├── sim_frames/        # frames for conveyor simulation
│   └── classes.txt        # class list
├── models/                # saved models (.pth, .onnx)
├── results/               # logs, confusion matrices, CSVs
├── src/                   # source code
│   ├── configs/default.yaml
│   ├── train.py
│   ├── export_to_onnx.py
│   ├── infer_onnx.py
│   ├── simulate_conveyor.py
│   ├── manual_override.py
│   ├── models.py
│   └── utils.py
├── performance_report.md
├── requirements.txt
└── README.md

Quickstart Guide
1. Setup environment
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt

2. Prepare dataset

Place your classes in data/train/<class_name>.

Optional: also add data/val/<class_name>. If not provided, train.py will automatically split train/ into train/val (85/15).

Update num_classes in src/configs/default.yaml.

3. Train the model
python src/train.py --cfg src/configs/default.yaml


Outputs:

models/best_model.pth

results/training_history.csv

results/confusion_matrix_epoch*.png

4. Export to ONNX
python src/export_to_onnx.py --cfg src/configs/default.yaml --ckpt models/best_model.pth --out models/model.onnx

5. Single image inference
python src/infer_onnx.py --onnx models/model.onnx --img data/sim_frames/frame_001.jpg

6. Conveyor simulation
python src/simulate_conveyor.py --folder data/sim_frames --onnx models/model.onnx --out_csv results/sim_results.csv --interval 0.5


Logs predictions to console and CSV

Marks [LOW CONF] if probability < confidence threshold (default 0.6)

7. Manual override (optional)
python src/manual_override.py --csv results/sim_results.csv


Lets you correct wrong predictions and saves those images into data/retrain_queue/<class_name> for retraining.

Evaluation

During training, the script reports accuracy, precision, recall, and generates confusion matrices.
On TrashNet, the ResNet18 model reached around 90% validation accuracy.

You can switch to mobilenet_v3_small in the config if you prefer a faster, lighter model.