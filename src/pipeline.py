import os
import sys
import torch
from vlm_engine import VLMEngine
from sam3_engine import SAM3Engine
import argparse

def main():
    parser = argparse.ArgumentParser(description="VLM + SAM 3 Explorer")
    parser.add_argument("--image", type=str, default="data/sample_image.jpg", help="Path to image")
    parser.add_argument("--prompt", type=str, default="list the objects in the image", help="Prompt for VLM")
    parser.add_argument("--vlm-only", action="store_true", help="Run only VLM analysis, skip SAM 3")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"Error: Image not found at {args.image}")
        return

    # 1. Initialize Engines
    try:
        vlm = VLMEngine()
    except Exception as e:
        print(f"Failed to load VLM: {e}")
        return

    sam3 = None
    if not args.vlm_only:
        try:
            sam3 = SAM3Engine()
        except Exception as e:
            print(f"Warning: Failed to load SAM 3: {e}")
            print("Proceeding with VLM analysis only.")

    # 2. VLM Analysis
    print(f"Analyzing image with VLM: {args.image}")
    description = vlm.analyze_image(args.image, prompt=args.prompt)
    print(f"VLM Output: {description}")

    # 3. Parse Concepts (Simple Heuristic)
    # Assuming description is like "a cat sitting on a sofa" or "cat, sofa, remote"
    # We'll split by comma or just use the whole description as one concept if it's short
    # For better results, we might want to ask VLM to output a list.
    
    # Let's try to extract nouns or just use the whole sentence + split parts
    concepts = [c.strip() for c in description.split(',') if c.strip()]
    if len(concepts) == 1 and len(description.split()) > 5:
        # If it's a long sentence, maybe just pass the whole sentence as one concept
        # SAM 3 supports "concept prompts" which can be phrases.
        concepts = [description]
    
    print(f"Extracted Concepts for SAM 3: {concepts}")

    # 4. SAM 3 Segmentation
    if sam3:
        try:
            results = sam3.segment_concepts(args.image, concepts)

            # 5. Visualize
            output_path = "output_segmentation.png"
            sam3.visualize(args.image, results, output_path=output_path)
            print(f"Done! Check {output_path}")
        except Exception as e:
            print(f"Error during SAM 3 segmentation: {e}")
    else:
        print("Skipping SAM 3 segmentation (Model not loaded or --vlm-only flag used).")

if __name__ == "__main__":
    main()
