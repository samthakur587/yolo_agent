# YOLO LangChain Agent - Quick Start Guide

## 🚀 5-Minute Setup

### Step 1: Install Dependencies (2 minutes)

```bash
pip install -r requirements.txt
```

### Step 2: Set API Key (1 minute)

```bash
export OPENAI_API_KEY='your-openai-api-key-here'
```

### Step 3: Verify Installation (1 minute)

```bash
python setup_test.py
```

### Step 4: Run Your First Training (1 minute)

```python
from yolo_agent_complete import create_yolo_langchain_agent

# Create agent
agent = create_yolo_langchain_agent()

# Train with natural language!
result = agent.invoke({
    "input": "Train a nano YOLO model on my dataset at /data/custom"
})

print(result['output'])
```

---

## 📝 Common Tasks

### Task 1: Train a Model

```python
from yolo_agent_complete import YOLOAgentTools
import json

tools = YOLOAgentTools()

# 1. Configure dataset
tools.create_dataset_config(json.dumps({
    "dataset_path": "/path/to/dataset",
    "train_path": "images/train",
    "val_path": "images/val",
    "class_names": ["class1", "class2", "class3"]
}))

# 2. Load model
tools.load_yolo_model("yolov8n.pt")

# 3. Train
tools.train_yolo_model(json.dumps({
    "epochs": 100,
    "imgsz": 640,
    "batch": 16
}))
```

### Task 2: Run Inference

```python
tools.run_inference(json.dumps({
    "source": "test_images/",
    "conf": 0.25,
    "save": True
}))
```

### Task 3: Export Model

```python
tools.export_yolo_model(json.dumps({
    "weights_path": "runs/train/exp/weights/best.pt",
    "format": "onnx"
}))
```

---

## 🎯 Dataset Preparation

Your dataset should look like this:

```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/
│       ├── img1.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
    └── val/
        ├── img1.txt
        └── ...
```

**Label Format (YOLO):**
Each `.txt` file contains one line per object:
```
<class_id> <x_center> <y_center> <width> <height>
```
All values are normalized to [0, 1].

Example:
```
0 0.5 0.5 0.2 0.3
1 0.3 0.7 0.15 0.25
```

---

## 💡 Tips for Better Results

### 1. Model Selection
- **yolov8n.pt** → Fast inference, lower accuracy (5MB)
- **yolov8s.pt** → Balanced (11MB) ⭐ **Recommended for most use cases**
- **yolov8m.pt** → Better accuracy, slower (26MB)
- **yolov8l.pt** → High accuracy (44MB)
- **yolov8x.pt** → Best accuracy, slowest (68MB)

### 2. Training Parameters

```python
# For small datasets (<1000 images)
{
    "epochs": 150,
    "batch": 16,
    "patience": 50
}

# For medium datasets (1000-5000 images)
{
    "epochs": 100,
    "batch": 32,
    "patience": 50
}

# For large datasets (>5000 images)
{
    "epochs": 50,
    "batch": 64,
    "patience": 30
}
```

### 3. GPU Memory Issues?

Reduce batch size:
```python
{"batch": 8}  # or even 4
```

Or reduce image size:
```python
{"imgsz": 416}  # instead of 640
```

### 4. Improving Accuracy

1. **More data** (most important!)
2. **Data augmentation** (enabled by default)
3. **Larger model** (yolov8s → yolov8m)
4. **More epochs** (but watch for overfitting)
5. **Lower learning rate** for fine-tuning: `{"lr0": 0.001}`

---

## 🔍 Monitoring Training

Training outputs are saved to `runs/train/exp*/`:

```
runs/train/exp/
├── weights/
│   ├── best.pt      ← Best checkpoint
│   └── last.pt      ← Latest checkpoint
├── results.png      ← Training curves
├── confusion_matrix.png
├── F1_curve.png
├── P_curve.png
├── R_curve.png
└── PR_curve.png
```

View results:
```python
from PIL import Image
Image.open('runs/train/exp/results.png').show()
```

---

## 📊 Understanding Metrics

- **mAP@0.5**: Mean Average Precision at 50% IoU threshold
  - Good: > 0.8
  - Acceptable: > 0.6
  - Needs improvement: < 0.5

- **mAP@0.5:0.95**: Average across IoU thresholds 0.5-0.95
  - Good: > 0.6
  - Acceptable: > 0.4
  - Needs improvement: < 0.3

- **Precision**: How many detections were correct
  - High precision = Few false positives

- **Recall**: How many objects were detected
  - High recall = Few false negatives

---

## 🐛 Troubleshooting

### Problem: "CUDA out of memory"
**Solution:**
```python
{"batch": 8, "imgsz": 416}
```

### Problem: "No such file or directory"
**Solution:** Check your dataset paths are correct
```python
import os
print(os.path.exists("/path/to/dataset"))
```

### Problem: "Training not improving"
**Solutions:**
1. Check label format is correct
2. Verify class IDs match class_names
3. Try longer training: `{"epochs": 200}`
4. Try different learning rate: `{"lr0": 0.001}`

### Problem: "Model detects everything as one class"
**Solutions:**
1. Check dataset is balanced
2. Increase training epochs
3. Use a larger model

---

## 📚 Next Steps

1. ✅ Setup complete
2. ✅ First training done
3. ✅ Understand metrics

**Now try:**
- [ ] Train on your custom dataset
- [ ] Experiment with different model sizes
- [ ] Export to ONNX for deployment
- [ ] Run inference on videos
- [ ] Fine-tune hyperparameters

**Advanced:**
- [ ] Multi-GPU training
- [ ] Custom data augmentation
- [ ] Ensemble models
- [ ] Transfer learning from custom weights

---

## 🆘 Need Help?

1. Check `README.md` for detailed documentation
2. Run `python example_usage.py` for examples
3. Review `config_template.yaml` for all options
4. Check Ultralytics docs: https://docs.ultralytics.com
5. Check LangChain docs: https://python.langchain.com

---

## 🎉 You're Ready!

Start training your YOLO models with AI assistance:

```python
from yolo_agent_complete import create_yolo_langchain_agent

agent = create_yolo_langchain_agent()
result = agent.invoke({
    "input": "Your natural language command here"
})
```

**Happy detecting! 🚀**
