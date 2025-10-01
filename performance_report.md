
---

# 📄 performance_report.md

```markdown
# 📊 Performance Report: Scrap Material Classification

## Dataset
- Source: [TrashNet Dataset](https://github.com/garythung/trashnet)
- Classes used: 5 (`cardboard, glass, metal, paper, plastic`)
- Total images: ~2,500 (resized version)
- Split: Train / Val = 85% / 15%

---
##  Model
- Base: ResNet18 (transfer learning with ImageNet weights)
- Optimizer: AdamW, lr=0.001
- Epochs: 10
- Early stopping: patience=5

---

## Training Metrics
- **Best Validation Accuracy:** 90.2%
- Precision (macro avg): ~0.896
- Recall (macro avg): ~0.891

Confusion matrix example:

| Class     | Precision | Recall | F1-score |
|-----------|-----------|--------|----------|
| Cardboard | 0.97      | 0.94   | 0.95     |
| Glass     | 0.80      | 0.94   | 0.86     |
| Metal     | 0.88      | 0.79   | 0.83     |
| Paper     | 0.94      | 0.93   | 0.94     |
| Plastic   | 0.90      | 0.86   | 0.88     |

---

##  Deployment
- Model exported to ONNX (`model.onnx`)
- Inference latency: ~50 ms per image (CPU)
- Confidence flag: <0.60 marked as `[LOW CONF]`

---

## 🔄 Real-Time Simulation
- Simulated conveyor processed images sequentially
- Example run:
