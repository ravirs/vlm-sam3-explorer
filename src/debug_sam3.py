import torch
import sys
import traceback
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

def test_load():
    print(f"Torch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Selected device: {device}")

    try:
        print("Attempting to build SAM 3 model (no args)...")
        model = build_sam3_image_model()
        print("Model built.")
        
        print(f"Moving to {device}...")
        model.to(device)
        print("Moved to device.")

        print("Initializing Processor...")
        processor = Sam3Processor(model, device=device)
        print("Processor initialized.")

        # Create dummy image
        import numpy as np
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
        print("Setting image...")
        state = processor.set_image(dummy_image)
        print("Image set.")

        print("Setting text prompt...")
        output = processor.set_text_prompt("a cat", state)
        print("Text prompt set.")
        
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    test_load()
