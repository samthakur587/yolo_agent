# YOLO LangChain Agent 🤖🔍

A powerful LangChain agent that integrates Ultralytics YOLO with OpenAI for intelligent object detection model training, validation, and deployment.

## 🌟 Features

- **Intelligent Dataset Management**: Automatic YAML configuration generation
- **Model Training**: Train YOLO models with customizable parameters
- **Validation & Metrics**: Comprehensive model evaluation
- **Inference**: Run predictions on images, videos, or directories
- **Model Export**: Export to ONNX, TorchScript, TFLite, CoreML, and more
- **Natural Language Interface**: Control everything through conversational commands

## 📋 Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- OpenAI API key

## 🚀 Installation

### 1. Clone or download the project files

```bash
# Create project directory
mkdir yolo-langchain-agent
cd yolo-langchain-agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up API key

```bash
export OPENAI_API_KEY='your_openai_api_key_here'
```

Or create a `.env` file:
```
OPENAI_API_KEY=your-openai-api-key-here
```

## 📁 Project Structure

```
yolo-langchain-agent/
├── requirements.txt                 # Python dependencies
├── yolo_agent_complete.py          # Complete agent implementation
├── yolo_langchain_agent.py         # Standalone tools class
├── README.md                       # This file
├── example_usage.py                # Usage examples
└── yolo_workspace/                 # Working directory (created automatically)
    ├── dataset.yaml                # Dataset configuration
    └── runs/                       # Training/inference outputs
```

## 🎯 Quick Start

### Basic Usage

```python
from yolo_agent_complete import create_yolo_langchain_agent

# Create the agent
agent = create_yolo_langchain_agent(verbose=True)

# Use natural language to train a model
result = agent.invoke({
    "input": "Train a YOLO model to detect cats and dogs. My dataset is at /data/pets"
})

print(result['output'])
```

### Step-by-Step Training

```python
from yolo_agent_complete import YOLOAgentTools

# Initialize tools
tools = YOLOAgentTools()

# 1. Create dataset configuration
tools.create_dataset_config(json.dumps({
    "dataset_path": "/path/to/dataset",
    "train_path": "images/train",
    "val_path": "images/val",
    "class_names": ["person", "car", "bicycle"]
}))

# 2. Load model
tools.load_yolo_model("yolov8n.pt")

# 3. Train model
tools.train_yolo_model(json.dumps({
    "epochs": 100,
    "imgsz": 640,
    "batch": 16,
    "device": "0"
}))

# 4. Validate model
tools.validate_yolo_model(json.dumps({
    "split": "val"
}))

# 5. Run inference
tools.run_inference(json.dumps({
    "source": "test_images/",
    "conf": 0.25
}))
```

## 🛠️ Available Tools

### 1. create_dataset_config
Creates YOLO dataset configuration file.

**Parameters:**
```json
{
    "dataset_path": "/path/to/dataset",
    "train_path": "images/train",
    "val_path": "images/val",
    "test_path": "images/test",  // optional
    "class_names": ["class1", "class2"]
}
```

### 2. load_yolo_model
Loads a YOLO model for training or inference.

**Available models:**
- `yolov8n.pt` - Nano (fastest, smallest)
- `yolov8s.pt` - Small
- `yolov8m.pt` - Medium
- `yolov8l.pt` - Large
- `yolov8x.pt` - Extra Large (most accurate)

**Example:**
```python
"yolov8n.pt"
```

### 3. train_yolo_model
Trains the loaded YOLO model.

**Parameters:**
```json
{
    "epochs": 100,
    "imgsz": 640,
    "batch": 16,
    "device": "0",  // "0" for GPU, "cpu" for CPU
    "optimizer": "auto",  // "SGD", "Adam", "AdamW"
    "lr0": 0.01,
    "patience": 50,
    "project": "runs/train",
    "name": "exp"
}
```

### 4. validate_yolo_model
Validates model performance.

**Parameters:**
```json
{
    "weights_path": "runs/train/exp/weights/best.pt",  // optional
    "split": "val"  // "val" or "test"
}
```

### 5. run_inference
Runs inference on new data.

**Parameters:**
```json
{
    "source": "path/to/images",
    "weights_path": "best.pt",  // optional
    "conf": 0.25,
    "iou": 0.7,
    "save": true,
    "project": "runs/predict",
    "name": "exp"
}
```

### 6. export_yolo_model
Exports model to various formats.

**Parameters:**
```json
{
    "weights_path": "best.pt",
    "format": "onnx",  // "onnx", "torchscript", "tflite", "coreml", etc.
    "imgsz": 640,
    "half": false  // Use FP16 precision
}
```

### 7. get_model_details
Gets model architecture information.

**Parameters:**
```json
{
    "weights_path": "best.pt"  // optional
}
```

## 💡 Usage Examples

### Example 1: Complete Training Pipeline

```python
agent = create_yolo_langchain_agent()

query = """
I have a custom dataset for detecting traffic signs at /data/traffic_signs.
The dataset has train/ and val/ folders with images and labels.
The classes are: stop_sign, speed_limit, yield, no_entry.
Please train a medium-sized YOLO model for 50 epochs with batch size 32.
"""

result = agent.invoke({"input": query})
```

### Example 2: Resume Training

```python
query = """
Load the model from runs/train/exp/weights/last.pt and continue training
for another 50 epochs with the same dataset configuration.
"""

result = agent.invoke({"input": query})
```

### Example 3: Inference on New Data

```python
query = """
Use the trained model at runs/train/exp/weights/best.pt to detect objects
in the images at /data/test_images/. Use a confidence threshold of 0.3.
"""

result = agent.invoke({"input": query})
```

### Example 4: Model Export

```python
query = """
Export the best model to ONNX format for deployment with FP16 precision.
"""

result = agent.invoke({"input": query})
```

## 📊 Dataset Format

Your dataset should follow this structure:

```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   ├── val/
│   │   ├── img1.jpg
│   │   └── ...
│   └── test/  (optional)
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
    ├── val/
    │   └── ...
    └── test/  (optional)
        └── ...
```

**Label format (YOLO format):**
```
<class_id> <x_center> <y_center> <width> <height>
```
All values are normalized to [0, 1].

## 🎓 Training Tips

1. **Start small**: Use `yolov8n.pt` for quick experiments
2. **Batch size**: Adjust based on your GPU memory (16-32 typical)
3. **Image size**: 640 is standard, use 1280 for better accuracy
4. **Epochs**: Start with 50-100, monitor for overfitting
5. **Learning rate**: 0.01 is a good default
6. **Patience**: Early stopping after 50 epochs of no improvement

## 🔧 Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size
{"batch": 8}  # instead of 16

# Or reduce image size
{"imgsz": 416}  # instead of 640
```

### Training Not Improving
- Check if dataset is balanced
- Verify label format is correct
- Try different learning rates
- Increase model size (yolov8s.pt → yolov8m.pt)

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## 📈 Performance Metrics

The agent tracks these metrics during training/validation:

- **mAP@0.5**: Mean Average Precision at IoU=0.5
- **mAP@0.5:0.95**: Mean Average Precision at IoU=0.5 to 0.95
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean of precision and recall

## 🌐 Deployment

### ONNX Export (Recommended)
```python
tools.export_yolo_model(json.dumps({
    "weights_path": "best.pt",
    "format": "onnx",
    "imgsz": 640
}))
```

### TensorFlow Lite
```python
tools.export_yolo_model(json.dumps({
    "weights_path": "best.pt",
    "format": "tflite",
    "imgsz": 640
}))
```

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 📄 License

This project uses:
- Ultralytics YOLO (AGPL-3.0)
- LangChain (MIT)
- Anthropic Claude API

## 🙏 Acknowledgments

- Ultralytics for YOLO implementation
- LangChain for agent framework
- Anthropic for Claude AI

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review Ultralytics YOLO docs: https://docs.ultralytics.com
3. Review LangChain docs: https://python.langchain.com

## 🔮 Future Enhancements

- [ ] Multi-GPU training support
- [ ] Hyperparameter tuning automation
- [ ] Dataset augmentation suggestions
- [ ] Real-time training monitoring dashboard
- [ ] Model benchmarking tools
- [ ] Automated dataset quality checks

---

**Happy Training! 🚀**
