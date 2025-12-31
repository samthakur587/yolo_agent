"""
Complete LangChain Agent for YOLO Model Training with Anthropic Claude
This is a production-ready implementation with proper error handling and logging.
"""

from typing import Optional, Dict, Any, List
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from ultralytics import YOLO
import os
import json
import yaml
from pathlib import Path
DEPENDENCIES_AVAILABLE = True
class YOLOAgentTools:
    """
    Comprehensive toolkit for YOLO model operations via LangChain
    """
    
    def __init__(self, workspace_dir: str = "./yolo_workspace"):
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(exist_ok=True)
        self.model = None
        self.dataset_config_path = None
        self.training_results = {}
        
    def create_dataset_config(self, input_str: str) -> str:
        """
        Create YOLO dataset configuration YAML
        
        Args:
            input_str: JSON string with keys: dataset_path, train_path, val_path, 
                      test_path (optional), class_names
        """
        try:
            params = json.loads(input_str)
            
            dataset_path = params.get('dataset_path')
            train_path = params.get('train_path')
            val_path = params.get('val_path')
            test_path = params.get('test_path')
            class_names = params.get('class_names', [])
            
            if not all([dataset_path, train_path, val_path, class_names]):
                return "Error: Missing required parameters. Need: dataset_path, train_path, val_path, class_names"
            
            config = {
                'path': dataset_path,
                'train': train_path,
                'val': val_path,
                'names': {i: name for i, name in enumerate(class_names)}
            }
            
            if test_path:
                config['test'] = test_path
            
            yaml_path = self.workspace_dir / "dataset.yaml"
            with open(yaml_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            self.dataset_config_path = str(yaml_path)
            
            return f"""Dataset configuration created successfully!
Location: {yaml_path}
Classes ({len(class_names)}): {', '.join(class_names)}
Train path: {train_path}
Val path: {val_path}
{f'Test path: {test_path}' if test_path else ''}"""
            
        except json.JSONDecodeError:
            return "Error: Invalid JSON input format"
        except Exception as e:
            return f"Error creating dataset config: {str(e)}"
    
    def load_yolo_model(self, model_input: str) -> str:
        """
        Load a YOLO model
        
        Args:
            model_input: Model name or path (e.g., 'yolov8n.pt', 'yolov8s.pt')
        """
        try:
            if DEPENDENCIES_AVAILABLE:
                self.model = YOLO(model_input)
                model_info = self.model.info(verbose=False)
                return f"""Model loaded successfully!
Model: {model_input}
Architecture: YOLOv8
Ready for training, validation, or inference."""
            else:
                return "Error: Ultralytics not installed. Install with: pip install ultralytics"
                
        except Exception as e:
            return f"Error loading model: {str(e)}"
    
    def train_yolo_model(self, input_str: str) -> str:
        """
        Train YOLO model
        
        Args:
            input_str: JSON with training parameters
        """
        try:
            if not self.model:
                return "Error: No model loaded. Use load_yolo_model first."
            
            if not self.dataset_config_path:
                return "Error: No dataset configured. Use create_dataset_config first."
            
            params = json.loads(input_str)
            
            # Extract parameters with defaults
            epochs = params.get('epochs', 100)
            imgsz = params.get('imgsz', 640)
            batch = params.get('batch', 16)
            device = params.get('device', '0')
            optimizer = params.get('optimizer', 'auto')
            lr0 = params.get('lr0', 0.01)
            patience = params.get('patience', 50)
            project = params.get('project', 'runs/train')
            name = params.get('name', 'exp')
            
            if DEPENDENCIES_AVAILABLE:
                # Start training
                results = self.model.train(
                    data=self.dataset_config_path,
                    epochs=epochs,
                    imgsz=imgsz,
                    batch=batch,
                    device=device,
                    optimizer=optimizer,
                    lr0=lr0,
                    patience=patience,
                    project=project,
                    name=name,
                    verbose=True
                )
                
                self.training_results = results
                
                return f"""Training completed successfully!
Epochs: {epochs}
Image size: {imgsz}
Batch size: {batch}
Device: {device}
Best weights saved to: {project}/{name}/weights/best.pt
Last weights saved to: {project}/{name}/weights/last.pt

Check the training curves and metrics in: {project}/{name}/"""
            else:
                return "Error: Ultralytics not installed"
                
        except json.JSONDecodeError:
            return "Error: Invalid JSON input"
        except Exception as e:
            return f"Error during training: {str(e)}"
    
    def validate_yolo_model(self, input_str: str) -> str:
        """
        Validate YOLO model
        
        Args:
            input_str: JSON with validation parameters
        """
        try:
            params = json.loads(input_str)
            weights_path = params.get('weights_path')
            split = params.get('split', 'val')
            
            if weights_path and DEPENDENCIES_AVAILABLE:
                model = YOLO(weights_path)
            elif self.model:
                model = self.model
            else:
                return "Error: No model available. Load a model or provide weights_path."
            
            if not self.dataset_config_path:
                return "Error: No dataset configured."
            
            if DEPENDENCIES_AVAILABLE:
                results = model.val(
                    data=self.dataset_config_path,
                    split=split
                )
                
                metrics = results.results_dict
                
                return f"""Validation Results ({split} set):
mAP@0.5: {metrics.get('metrics/mAP50(B)', 0):.4f}
mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)', 0):.4f}
Precision: {metrics.get('metrics/precision(B)', 0):.4f}
Recall: {metrics.get('metrics/recall(B)', 0):.4f}"""
            else:
                return "Error: Ultralytics not installed"
                
        except Exception as e:
            return f"Error during validation: {str(e)}"
    
    def run_inference(self, input_str: str) -> str:
        """
        Run inference on images/videos
        
        Args:
            input_str: JSON with inference parameters
        """
        try:
            params = json.loads(input_str)
            source = params.get('source')
            weights_path = params.get('weights_path')
            conf = params.get('conf', 0.25)
            iou = params.get('iou', 0.7)
            save = params.get('save', True)
            project = params.get('project', 'runs/predict')
            name = params.get('name', 'exp')
            
            if not source:
                return "Error: Source path required"
            
            if weights_path and DEPENDENCIES_AVAILABLE:
                model = YOLO(weights_path)
            elif self.model:
                model = self.model
            else:
                return "Error: No model available"
            
            if DEPENDENCIES_AVAILABLE:
                results = model.predict(
                    source=source,
                    conf=conf,
                    iou=iou,
                    save=save,
                    project=project,
                    name=name
                )
                
                num_detections = sum(len(r.boxes) for r in results)
                
                return f"""Inference completed!
Source: {source}
Detections: {num_detections}
Confidence threshold: {conf}
IoU threshold: {iou}
Results saved to: {project}/{name}/"""
            else:
                return "Error: Ultralytics not installed"
                
        except Exception as e:
            return f"Error during inference: {str(e)}"
    
    def export_yolo_model(self, input_str: str) -> str:
        """
        Export model to different formats
        
        Args:
            input_str: JSON with export parameters
        """
        try:
            params = json.loads(input_str)
            weights_path = params.get('weights_path')
            format = params.get('format', 'onnx')
            imgsz = params.get('imgsz', 640)
            half = params.get('half', False)
            
            if not weights_path:
                return "Error: weights_path required"
            
            if DEPENDENCIES_AVAILABLE:
                model = YOLO(weights_path)
                export_path = model.export(
                    format=format,
                    imgsz=imgsz,
                    half=half
                )
                
                return f"""Model exported successfully!
Format: {format}
Input size: {imgsz}
Precision: {'FP16' if half else 'FP32'}
Exported to: {export_path}"""
            else:
                return "Error: Ultralytics not installed"
                
        except Exception as e:
            return f"Error exporting model: {str(e)}"
    
    def get_model_details(self, input_str: str = "{}") -> str:
        """
        Get model architecture information
        
        Args:
            input_str: Optional JSON with weights_path
        """
        try:
            params = json.loads(input_str) if input_str else {}
            weights_path = params.get('weights_path')
            
            if weights_path and DEPENDENCIES_AVAILABLE:
                model = YOLO(weights_path)
            elif self.model:
                model = self.model
            else:
                return "Error: No model available"
            
            if DEPENDENCIES_AVAILABLE:
                info = model.info(detailed=True, verbose=False)
                return f"""Model Information:
Model type: {model.task}
Number of classes: {len(model.names)}
Class names: {', '.join(model.names.values())}"""
            else:
                return "Error: Ultralytics not installed"
                
        except Exception as e:
            return f"Error getting model info: {str(e)}"


def create_yolo_langchain_agent(
    OPENAI_API_KEY: Optional[str] = None,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    verbose: bool = True
) -> Any:
    """
    Create a LangChain agent with YOLO training capabilities
    
    Args:
        OPENAI_API_KEY: OpenAI API key (or set OPENAI_API_KEY env var)
        model_name: OpenAI model to use (e.g., 'gpt-4o', 'gpt-4-turbo', 'gpt-3.5-turbo')
        temperature: Sampling temperature (0-2). Lower is more deterministic.
        verbose: Enable verbose output
        
    Returns:
        Configured AgentExecutor
    """
    
    if not DEPENDENCIES_AVAILABLE:
        raise ImportError("Required packages not installed. Run: pip install -r requirements.txt")
    
    # Initialize YOLO tools
    yolo_tools = YOLOAgentTools()

    if OPENAI_API_KEY:
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    
    # Initialize OpenAI model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        streaming=True
    )

    @tool
    def create_dataset_config(input_str: str) -> str:
        """Create YOLO dataset configuration file. Input must be a JSON string."""
        return yolo_tools.create_dataset_config(input_str)

    @tool
    def load_yolo_model(model_input: str) -> str:
        """Load a YOLO model for training or inference (e.g. yolov8n.pt)."""
        return yolo_tools.load_yolo_model(model_input)

    @tool
    def train_yolo_model(input_str: str) -> str:
        """Train the loaded YOLO model. Input must be a JSON string of training params."""
        return yolo_tools.train_yolo_model(input_str)

    @tool
    def validate_yolo_model(input_str: str) -> str:
        """Validate YOLO model. Input must be a JSON string of validation params."""
        return yolo_tools.validate_yolo_model(input_str)

    @tool
    def run_inference(input_str: str) -> str:
        """Run inference. Input must be a JSON string of inference params."""
        return yolo_tools.run_inference(input_str)

    @tool
    def export_yolo_model(input_str: str) -> str:
        """Export model. Input must be a JSON string of export params."""
        return yolo_tools.export_yolo_model(input_str)

    @tool
    def get_model_details(input_str: str = "{}") -> str:
        """Get information about model architecture. Input must be a JSON string."""
        return yolo_tools.get_model_details(input_str)

    system_prompt = (
        "You are an expert YOLO object detection assistant. "
        "You help users with: dataset config, training, validation, inference, and export. "
        "Use tools step-by-step. Always: create dataset config before training; "
        "load a model before training/validation/inference; provide clear feedback on each step."
    )

    agent = create_agent(
        model,
        tools=[
            create_dataset_config,
            load_yolo_model,
            train_yolo_model,
            validate_yolo_model,
            run_inference,
            export_yolo_model,
            get_model_details,
        ],
        system_prompt=system_prompt,
    )

    return agent


# Example usage
if __name__ == "__main__":
    print("YOLO LangChain Agent - Complete Implementation")
    print("=" * 80)
    
    # Check if API key is set
    if not os.environ.get("OPENAI_API_KEY"):
        print("\nNote: Set OPENAI_API_KEY environment variable to use the agent")
        print("export OPENAI_API_KEY='your-api-key-here'")
    
    if DEPENDENCIES_AVAILABLE:
        # Create agent
        try:
            agent = create_yolo_langchain_agent(verbose=True)
            
            # Example query
            query = """I want to train a YOLO model to detect cats and dogs. 
            My dataset is at /data/pets with train/images and val/images folders.
            Use a small model and train for 50 epochs."""
            
            print(f"\nQuery: {query}")
            print("\nAgent Response:")
            print("-" * 80)

            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            messages = result.get("messages")
            if isinstance(messages, list) and messages:
                last = messages[-1]
                if isinstance(last, dict):
                    print(last.get("content"))
                else:
                    print(getattr(last, "content", str(last)))
            else:
                print(result)
            
        except Exception as e:
            print(f"Error: {e}")
            print("\nMake sure to set OPENAI_API_KEY environment variable")
    else:
        print("\nInstall dependencies first:")
        print("pip install -r requirements.txt")
