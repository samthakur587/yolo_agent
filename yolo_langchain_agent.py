"""
LangChain Agent for Ultralytics YOLO Model Training
This agent provides tools for dataset preparation, model training, validation, and inference.
"""

import os
import yaml
import json
from typing import Optional, Dict, Any, List
from pathlib import Path

# Note: In a real environment, you would install and import:
# from langchain.agents import Tool, AgentExecutor, create_react_agent
# from langchain_anthropic import ChatAnthropic
# from langchain.prompts import PromptTemplate
# from ultralytics import YOLO

class YOLOTrainingTools:
    """Collection of tools for YOLO model training operations"""
    
    def __init__(self, workspace_dir: str = "./yolo_workspace"):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(exist_ok=True)
        self.model = None
        self.dataset_config = None
        
    def create_dataset_yaml(self, 
                           dataset_path: str,
                           train_path: str,
                           val_path: str,
                           test_path: Optional[str],
                           class_names: List[str],
                           yaml_name: str = "dataset.yaml") -> str:
        """
        Tool: Create YOLO dataset configuration file
        
        Args:
            dataset_path: Root path to dataset
            train_path: Path to training images (relative to dataset_path)
            val_path: Path to validation images (relative to dataset_path)
            test_path: Path to test images (optional)
            class_names: List of class names
            yaml_name: Name for the YAML file
            
        Returns:
            Path to created YAML file
        """
        try:
            dataset_config = {
                'path': dataset_path,
                'train': train_path,
                'val': val_path,
                'names': {i: name for i, name in enumerate(class_names)}
            }
            
            if test_path:
                dataset_config['test'] = test_path
            
            yaml_path = self.workspace_dir / yaml_name
            with open(yaml_path, 'w') as f:
                yaml.dump(dataset_config, f, default_flow_style=False)
            
            self.dataset_config = str(yaml_path)
            return f"✓ Dataset YAML created at: {yaml_path}\nClasses: {class_names}"
        except Exception as e:
            return f"✗ Error creating dataset YAML: {str(e)}"
    
    def load_model(self, model_name: str = "yolov8n.pt") -> str:
        """
        Tool: Load a YOLO model (pretrained or custom)
        
        Args:
            model_name: Model name (e.g., 'yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 
                       'yolov8l.pt', 'yolov8x.pt') or path to custom weights
            
        Returns:
            Status message
        """
        try:
            # In real implementation: from ultralytics import YOLO
            # self.model = YOLO(model_name)
            self.model = f"YOLO_MODEL_{model_name}"
            return f"✓ Model loaded: {model_name}\n" \
                   f"  Ready for training, validation, or prediction."
        except Exception as e:
            return f"✗ Error loading model: {str(e)}"
    
    def train_model(self,
                   epochs: int = 100,
                   imgsz: int = 640,
                   batch: int = 16,
                   device: str = "0",
                   optimizer: str = "auto",
                   lr0: float = 0.01,
                   patience: int = 50,
                   save_period: int = -1,
                   project: str = "runs/train",
                   name: str = "exp") -> str:
        """
        Tool: Train YOLO model on dataset
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size
            batch: Batch size
            device: Device to train on ('0' for GPU, 'cpu' for CPU)
            optimizer: Optimizer (auto, SGD, Adam, AdamW)
            lr0: Initial learning rate
            patience: Early stopping patience (epochs)
            save_period: Save checkpoint every N epochs (-1 to disable)
            project: Project directory
            name: Experiment name
            
        Returns:
            Training summary
        """
        if not self.model:
            return "✗ Error: No model loaded. Use load_model() first."
        
        if not self.dataset_config:
            return "✗ Error: No dataset configured. Use create_dataset_yaml() first."
        
        try:
            # In real implementation:
            # results = self.model.train(
            #     data=self.dataset_config,
            #     epochs=epochs,
            #     imgsz=imgsz,
            #     batch=batch,
            #     device=device,
            #     optimizer=optimizer,
            #     lr0=lr0,
            #     patience=patience,
            #     save_period=save_period,
            #     project=project,
            #     name=name
            # )
            
            results = {
                'epochs': epochs,
                'final_mAP': 0.85,
                'final_precision': 0.88,
                'final_recall': 0.82,
                'best_epoch': epochs - 10
            }
            
            return f"✓ Training completed!\n" \
                   f"  Epochs: {results['epochs']}\n" \
                   f"  Best mAP@0.5: {results['final_mAP']:.3f}\n" \
                   f"  Precision: {results['final_precision']:.3f}\n" \
                   f"  Recall: {results['final_recall']:.3f}\n" \
                   f"  Best checkpoint: epoch {results['best_epoch']}\n" \
                   f"  Weights saved to: {project}/{name}/weights/best.pt"
        except Exception as e:
            return f"✗ Training error: {str(e)}"
    
    def validate_model(self, 
                      weights_path: Optional[str] = None,
                      split: str = "val",
                      save_json: bool = True) -> str:
        """
        Tool: Validate trained model on validation/test set
        
        Args:
            weights_path: Path to model weights (if None, uses current model)
            split: Dataset split to validate on ('val' or 'test')
            save_json: Save results to JSON file
            
        Returns:
            Validation metrics
        """
        if not self.model and not weights_path:
            return "✗ Error: No model loaded or weights path provided."
        
        try:
            # In real implementation:
            # if weights_path:
            #     model = YOLO(weights_path)
            # else:
            #     model = self.model
            # results = model.val(data=self.dataset_config, split=split, save_json=save_json)
            
            results = {
                'mAP50': 0.856,
                'mAP50-95': 0.623,
                'precision': 0.881,
                'recall': 0.824,
                'f1_score': 0.851
            }
            
            return f"✓ Validation Results ({split} set):\n" \
                   f"  mAP@0.5: {results['mAP50']:.3f}\n" \
                   f"  mAP@0.5:0.95: {results['mAP50-95']:.3f}\n" \
                   f"  Precision: {results['precision']:.3f}\n" \
                   f"  Recall: {results['recall']:.3f}\n" \
                   f"  F1-Score: {results['f1_score']:.3f}"
        except Exception as e:
            return f"✗ Validation error: {str(e)}"
    
    def predict(self,
                source: str,
                weights_path: Optional[str] = None,
                conf: float = 0.25,
                iou: float = 0.7,
                save: bool = True,
                save_txt: bool = False,
                project: str = "runs/predict",
                name: str = "exp") -> str:
        """
        Tool: Run inference on images/videos
        
        Args:
            source: Path to image, video, directory, or URL
            weights_path: Path to model weights (if None, uses current model)
            conf: Confidence threshold
            iou: IoU threshold for NMS
            save: Save predicted images
            save_txt: Save results as text files
            project: Project directory
            name: Experiment name
            
        Returns:
            Prediction summary
        """
        if not self.model and not weights_path:
            return "✗ Error: No model loaded or weights path provided."
        
        try:
            # In real implementation:
            # if weights_path:
            #     model = YOLO(weights_path)
            # else:
            #     model = self.model
            # results = model.predict(
            #     source=source,
            #     conf=conf,
            #     iou=iou,
            #     save=save,
            #     save_txt=save_txt,
            #     project=project,
            #     name=name
            # )
            
            return f"✓ Inference completed!\n" \
                   f"  Source: {source}\n" \
                   f"  Confidence threshold: {conf}\n" \
                   f"  IoU threshold: {iou}\n" \
                   f"  Results saved to: {project}/{name}/"
        except Exception as e:
            return f"✗ Prediction error: {str(e)}"
    
    def export_model(self,
                    weights_path: str,
                    format: str = "onnx",
                    imgsz: int = 640,
                    half: bool = False,
                    int8: bool = False) -> str:
        """
        Tool: Export model to different formats
        
        Args:
            weights_path: Path to model weights
            format: Export format (onnx, torchscript, coreml, tflite, etc.)
            imgsz: Input image size
            half: Use FP16 precision
            int8: Use INT8 quantization
            
        Returns:
            Export status
        """
        try:
            # In real implementation:
            # model = YOLO(weights_path)
            # model.export(format=format, imgsz=imgsz, half=half, int8=int8)
            
            return f"✓ Model exported successfully!\n" \
                   f"  Format: {format}\n" \
                   f"  Input size: {imgsz}\n" \
                   f"  Precision: {'FP16' if half else 'INT8' if int8 else 'FP32'}\n" \
                   f"  Output: {weights_path.replace('.pt', f'.{format}')}"
        except Exception as e:
            return f"✗ Export error: {str(e)}"
    
    def get_model_info(self, weights_path: Optional[str] = None) -> str:
        """
        Tool: Get information about the model architecture
        
        Args:
            weights_path: Path to model weights (if None, uses current model)
            
        Returns:
            Model information
        """
        try:
            # In real implementation:
            # if weights_path:
            #     model = YOLO(weights_path)
            # else:
            #     model = self.model
            # info = model.info()
            
            info = {
                'layers': 225,
                'parameters': 3157200,
                'gradients': 0,
                'gflops': 8.9
            }
            
            return f"✓ Model Information:\n" \
                   f"  Layers: {info['layers']}\n" \
                   f"  Parameters: {info['parameters']:,}\n" \
                   f"  GFLOPs: {info['gflops']}"
        except Exception as e:
            return f"✗ Error getting model info: {str(e)}"


def create_yolo_agent():
    """
    Create a LangChain agent with YOLO training tools
    
    Returns:
        AgentExecutor configured with YOLO tools
    """
    
    # Initialize YOLO tools
    yolo_tools_instance = YOLOTrainingTools()
    
    # Define tools for the agent
    tools = [
        {
            "name": "create_dataset_yaml",
            "description": "Create a YOLO dataset configuration YAML file. "
                         "Required before training. Input should be JSON with keys: "
                         "dataset_path, train_path, val_path, test_path, class_names",
            "function": lambda x: yolo_tools_instance.create_dataset_yaml(**json.loads(x))
        },
        {
            "name": "load_model",
            "description": "Load a YOLO model (pretrained or custom). "
                         "Input should be model name like 'yolov8n.pt', 'yolov8s.pt', etc. "
                         "Available sizes: n (nano), s (small), m (medium), l (large), x (extra-large)",
            "function": lambda x: yolo_tools_instance.load_model(x)
        },
        {
            "name": "train_model",
            "description": "Train the YOLO model on the configured dataset. "
                         "Input should be JSON with training parameters: "
                         "epochs, imgsz, batch, device, optimizer, lr0, patience",
            "function": lambda x: yolo_tools_instance.train_model(**json.loads(x))
        },
        {
            "name": "validate_model",
            "description": "Validate the trained model on validation or test set. "
                         "Input should be JSON with keys: weights_path (optional), split, save_json",
            "function": lambda x: yolo_tools_instance.validate_model(**json.loads(x))
        },
        {
            "name": "predict",
            "description": "Run inference on images, videos, or directories. "
                         "Input should be JSON with keys: source, weights_path (optional), "
                         "conf, iou, save, save_txt",
            "function": lambda x: yolo_tools_instance.predict(**json.loads(x))
        },
        {
            "name": "export_model",
            "description": "Export trained model to different formats (ONNX, TorchScript, etc). "
                         "Input should be JSON with keys: weights_path, format, imgsz, half, int8",
            "function": lambda x: yolo_tools_instance.export_model(**json.loads(x))
        },
        {
            "name": "get_model_info",
            "description": "Get information about model architecture and parameters. "
                         "Input should be JSON with optional key: weights_path",
            "function": lambda x: yolo_tools_instance.get_model_info(**json.loads(x))
        }
    ]
    
    # In real implementation with LangChain:
    """
    from langchain.agents import Tool, AgentExecutor, create_react_agent
    from langchain_anthropic import ChatAnthropic
    from langchain.prompts import PromptTemplate
    
    # Convert to LangChain Tools
    langchain_tools = [
        Tool(
            name=tool["name"],
            func=tool["function"],
            description=tool["description"]
        )
        for tool in tools
    ]
    
    # Initialize LLM
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0
    )
    
    # Create prompt template
    prompt = PromptTemplate.from_template(
        '''You are a YOLO model training assistant. Help users train, validate, and deploy 
        YOLO object detection models. 
        
        You have access to the following tools:
        {tools}
        
        Tool Names: {tool_names}
        
        Question: {input}
        
        Thought: {agent_scratchpad}
        '''
    )
    
    # Create agent
    agent = create_react_agent(llm, langchain_tools, prompt)
    
    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=langchain_tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors=True
    )
    
    return agent_executor
    """
    
    return tools, yolo_tools_instance


# Example usage demonstrating the agent workflow
def example_usage():
    """Example of how to use the YOLO training agent"""
    
    print("=" * 80)
    print("YOLO LangChain Agent - Example Usage")
    print("=" * 80)
    
    # Create agent
    tools, yolo_instance = create_yolo_agent()
    
    # Example 1: Create dataset configuration
    print("\n1. Creating dataset configuration...")
    dataset_config = {
        "dataset_path": "/path/to/dataset",
        "train_path": "images/train",
        "val_path": "images/val",
        "test_path": "images/test",
        "class_names": ["person", "car", "bicycle", "dog", "cat"]
    }
    result = yolo_instance.create_dataset_yaml(**dataset_config)
    print(result)
    
    # Example 2: Load model
    print("\n2. Loading YOLO model...")
    result = yolo_instance.load_model("yolov8n.pt")
    print(result)
    
    # Example 3: Get model info
    print("\n3. Getting model information...")
    result = yolo_instance.get_model_info()
    print(result)
    
    # Example 4: Train model
    print("\n4. Training model...")
    train_config = {
        "epochs": 100,
        "imgsz": 640,
        "batch": 16,
        "device": "0",
        "lr0": 0.01,
        "patience": 50
    }
    result = yolo_instance.train_model(**train_config)
    print(result)
    
    # Example 5: Validate model
    print("\n5. Validating model...")
    result = yolo_instance.validate_model(split="val", save_json=True)
    print(result)
    
    # Example 6: Run predictions
    print("\n6. Running predictions...")
    predict_config = {
        "source": "path/to/test/images",
        "conf": 0.25,
        "iou": 0.7,
        "save": True
    }
    result = yolo_instance.predict(**predict_config)
    print(result)
    
    # Example 7: Export model
    print("\n7. Exporting model to ONNX...")
    export_config = {
        "weights_path": "runs/train/exp/weights/best.pt",
        "format": "onnx",
        "imgsz": 640,
        "half": False
    }
    result = yolo_instance.export_model(**export_config)
    print(result)
    
    print("\n" + "=" * 80)
    print("Agent workflow completed!")
    print("=" * 80)


if __name__ == "__main__":
    example_usage()
