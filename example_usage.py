"""
Practical Examples for YOLO LangChain Agent
Demonstrates various use cases and workflows
"""

import os
import json

# Set API key (replace with your key or use environment variable)
# os.environ['OPENAI_API_KEY'] = 'your-api-key-here'


def _print_agent_result(result: dict) -> None:
    messages = result.get("messages")
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            content = last.get("content")
        else:
            content = getattr(last, "content", str(last))
        print(content)
        return
    print(result)

def example_1_complete_training_workflow():
    """
    Example 1: Complete training workflow from scratch
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Complete Training Workflow")
    print("="*80)
    
    try:
        from yolo_agent_complete import create_yolo_langchain_agent
        
        agent = create_yolo_langchain_agent(verbose=True)
        
        query = """
        I want to train a YOLO object detection model for my custom dataset.
        
        Dataset details:
        - Location: /home/sam/Downloads/zong.v3i.yolov8/
        - Training images: train/images/
        - Validation images: valid/images/
        - Classes: 'burn', 'crack', 'depainting', 'dirt', 'erosion'
        
        Training requirements:
        - Use a small YOLO model (fast training)
        - Train for 100 epochs
        - Image size: 640
        - Batch size: 16
        - Use GPU device 0
        
        Please set up the dataset configuration and start training.
        """

        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        print("\n" + "="*80)
        print("RESULT:")
        print("="*80)
        _print_agent_result(result)
        
    except Exception as e:
        print(f"Error: {e}")


def example_2_validation_and_inference():
    """
    Example 2: Validate trained model and run inference
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Validation and Inference")
    print("="*80)
    
    try:
        from yolo_agent_complete import create_yolo_langchain_agent
        
        agent = create_yolo_langchain_agent(verbose=True)
        
        query = """
        I have a trained YOLO model at runs/train/exp/weights/best.pt
        
        Please:
        1. Validate the model on the validation set
        2. Run inference on test images at /home/sam/Downloads/zong.v3i.yolov8/valid/images/
        3. Use confidence threshold of 0.3
        4. Save the prediction results
        
        Show me the validation metrics and inference results.
        """

        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        print("\n" + "="*80)
        print("RESULT:")
        print("="*80)
        _print_agent_result(result)
        
    except Exception as e:
        print(f"Error: {e}")


def example_3_model_export():
    """
    Example 3: Export model for deployment
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Model Export")
    print("="*80)
    
    try:
        from yolo_agent_complete import create_yolo_langchain_agent
        
        agent = create_yolo_langchain_agent(verbose=True)
        
        query = """
        I need to deploy my YOLO model on an edge device.
        
        Model path: runs/train/exp/weights/best.pt
        
        Please export the model to:
        1. ONNX format for general deployment
        2. TensorFlow Lite format for mobile devices
        
        Use FP16 precision to reduce model size.
        """

        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        print("\n" + "="*80)
        print("RESULT:")
        print("="*80)
        _print_agent_result(result)
        
    except Exception as e:
        print(f"Error: {e}")


def example_4_direct_tool_usage():
    """
    Example 4: Direct usage without agent (more control)
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Direct Tool Usage")
    print("="*80)
    
    try:
        from yolo_agent_complete import YOLOAgentTools
        
        # Initialize tools
        tools = YOLOAgentTools(workspace_dir="./my_yolo_project")
        
        print("\n1. Creating dataset configuration...")
        result = tools.create_dataset_config(json.dumps({
            "dataset_path": "/data/coco128",
            "train_path": "images/train",
            "val_path": "images/val",
            "class_names": ["person", "bicycle", "car", "motorcycle", "airplane"]
        }))
        print(result)
        
        print("\n2. Loading YOLO model...")
        result = tools.load_yolo_model("yolov8n.pt")
        print(result)
        
        print("\n3. Getting model information...")
        result = tools.get_model_details("{}")
        print(result)
        
        print("\n4. Starting training...")
        result = tools.train_yolo_model(json.dumps({
            "epochs": 10,  # Small number for demo
            "imgsz": 640,
            "batch": 16,
            "device": "0"
        }))
        print(result)
        
        print("\n5. Validating model...")
        result = tools.validate_yolo_model(json.dumps({
            "split": "val"
        }))
        print(result)
        
    except Exception as e:
        print(f"Error: {e}")


def example_5_multi_step_conversation():
    """
    Example 5: Multi-step conversation with the agent
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: Multi-Step Conversation")
    print("="*80)
    
    try:
        from yolo_agent_complete import create_yolo_langchain_agent
        
        agent = create_yolo_langchain_agent(verbose=True)
        
        # Step 1: Initial training
        print("\nStep 1: Initial training request")
        result1 = agent.invoke({"messages": [{"role": "user", "content": "Train a nano YOLO model on COCO128 dataset for 20 epochs"}]})
        _print_agent_result(result1)
        
        # Step 2: Ask about validation
        print("\nStep 2: Validation request")
        result2 = agent.invoke({"messages": [{"role": "user", "content": "Now validate the trained model and show me the metrics"}]})
        _print_agent_result(result2)
        
        # Step 3: Export model
        print("\nStep 3: Export request")
        result3 = agent.invoke({"messages": [{"role": "user", "content": "Export the best model to ONNX format"}]})
        _print_agent_result(result3)
        
    except Exception as e:
        print(f"Error: {e}")


def example_6_resume_training():
    """
    Example 6: Resume interrupted training
    """
    print("\n" + "="*80)
    print("EXAMPLE 6: Resume Training")
    print("="*80)
    
    try:
        from yolo_agent_complete import create_yolo_langchain_agent
        
        agent = create_yolo_langchain_agent(verbose=True)
        
        query = """
        My training was interrupted at epoch 45. 
        The checkpoint is saved at runs/train/exp/weights/last.pt
        
        Please:
        1. Load the checkpoint
        2. Resume training for another 55 epochs (total 100)
        3. Use the same hyperparameters
        4. Save checkpoints every 10 epochs
        """

        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        print("\n" + "="*80)
        print("RESULT:")
        print("="*80)
        _print_agent_result(result)
        
    except Exception as e:
        print(f"Error: {e}")


def example_7_batch_inference():
    """
    Example 7: Batch inference on multiple sources
    """
    print("\n" + "="*80)
    print("EXAMPLE 7: Batch Inference")
    print("="*80)
    
    try:
        from yolo_agent_complete import YOLOAgentTools
        
        tools = YOLOAgentTools()
        
        # Load model once
        print("Loading model...")
        tools.load_yolo_model("yolov8n.pt")
        
        # Run inference on multiple sources
        sources = [
            "/data/images/batch1/",
            "/data/images/batch2/",
            "/data/videos/test_video.mp4"
        ]
        
        for i, source in enumerate(sources, 1):
            print(f"\n{i}. Running inference on: {source}")
            result = tools.run_inference(json.dumps({
                "source": source,
                "conf": 0.25,
                "save": True,
                "name": f"batch_{i}"
            }))
            print(result)
        
    except Exception as e:
        print(f"Error: {e}")


def main():
    """
    Main function to run examples
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║                  YOLO LangChain Agent Examples                       ║
║                                                                      ║
║  These examples demonstrate various use cases and workflows          ║
╚══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check if API key is set
    if not os.environ.get('OPENAI_API_KEY'):
        print("\n⚠️  WARNING: OPENAI_API_KEY not set!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        print("\nRunning demonstration without actual API calls...")
    
    examples = {
        '1': ('Complete Training Workflow', example_1_complete_training_workflow),
        '2': ('Validation and Inference', example_2_validation_and_inference),
        '3': ('Model Export', example_3_model_export),
        '4': ('Direct Tool Usage', example_4_direct_tool_usage),
        '5': ('Multi-Step Conversation', example_5_multi_step_conversation),
        '6': ('Resume Training', example_6_resume_training),
        '7': ('Batch Inference', example_7_batch_inference),
    }
    
    print("\nAvailable Examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    
    print("\nOptions:")
    print("  Enter a number (1-7) to run specific example")
    print("  Enter 'all' to run all examples")
    print("  Enter 'quit' to exit")
    
    while True:
        choice = input("\nYour choice: ").strip().lower()
        
        if choice == 'quit':
            print("Goodbye!")
            break
        elif choice == 'all':
            for _, (_, func) in examples.items():
                func()
                input("\nPress Enter to continue to next example...")
        elif choice in examples:
            _, func = examples[choice]
            func()
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
