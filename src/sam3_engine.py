import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

class SAM3Engine:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"Loading SAM 3 on {device}...")
        self.model = build_sam3_image_model() # Assumes default checkpoint path or handling
        self.model.to(device)
        self.processor = Sam3Processor(self.model, device=device)
        print("SAM 3 Loaded.")

    def segment_concepts(self, image_path, concepts, box_nms_thresh=0.5, min_mask_area=0):
        """
        Segment the image based on a list of text concepts.
        """
        import torchvision
        image = Image.open(image_path).convert("RGB")
        inference_state = self.processor.set_image(image)
        
        results = {}
        for concept in concepts:
            print(f"Segmenting concept: {concept}")
            output = self.processor.set_text_prompt(state=inference_state, prompt=concept)
            
            masks = output["masks"]
            boxes = output["boxes"]
            scores = output["scores"]
            
            # Filter by NMS
            if box_nms_thresh < 1.0 and len(boxes) > 0:
                keep_indices = torchvision.ops.nms(boxes, scores, box_nms_thresh)
                masks = masks[keep_indices]
                boxes = boxes[keep_indices]
                scores = scores[keep_indices]
            
            # Filter by Area
            if min_mask_area > 0 and len(masks) > 0:
                # masks is [N, H, W] boolean
                areas = masks.sum(dim=(1, 2))
                keep_indices = areas >= min_mask_area
                masks = masks[keep_indices]
                boxes = boxes[keep_indices]
                scores = scores[keep_indices]

            results[concept] = {
                "masks": masks,
                "boxes": boxes,
                "scores": scores
            }
        
        return results

    def visualize(self, image_path, results, output_path="output.png"):
        from PIL import ImageDraw, ImageFont
        import random
        
        image = Image.open(image_path).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        # distinct colors
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), 
            (255, 255, 0), (0, 255, 255), (255, 0, 255),
            (255, 128, 0), (128, 0, 255), (0, 128, 255)
        ]
        
        for i, (concept, data) in enumerate(results.items()):
            masks = data["masks"]
            boxes = data["boxes"]
            scores = data["scores"]
            
            if isinstance(masks, torch.Tensor):
                masks = masks.cpu().numpy()
            if isinstance(boxes, torch.Tensor):
                boxes = boxes.cpu().numpy()
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
                
            color = colors[i % len(colors)]
            fill_color = color + (100,) # Semi-transparent
            outline_color = color + (255,)
            
            for j, mask in enumerate(masks):
                # Draw Mask
                if mask.ndim > 2:
                    mask = mask[0]
                
                # Create a mask image
                mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
                
                # Create a solid color image
                solid_color = Image.new("RGBA", image.size, fill_color)
                
                # Paste the solid color using the mask
                overlay.paste(solid_color, (0, 0), mask_img)
                
                # Draw Box
                if len(boxes) > j:
                    box = boxes[j] # x1, y1, x2, y2
                    draw.rectangle(box.tolist(), outline=outline_color, width=3)
                    
                    # Draw Label
                    score = scores[j] if len(scores) > j else 0.0
                    label = f"{concept} ({score:.2f})"
                    try:
                        # Try to load a font, fallback to default
                        font = ImageFont.truetype("arial.ttf", 15)
                    except IOError:
                        font = ImageFont.load_default()
                    
                    text_position = (box[0], max(0, box[1] - 15))
                    # Draw text background
                    bbox = draw.textbbox(text_position, label, font=font)
                    draw.rectangle(bbox, fill=outline_color)
                    draw.text(text_position, label, fill=(255, 255, 255), font=font)

        # Composite
        result = Image.alpha_composite(image, overlay)
        result.convert("RGB").save(output_path)
        print(f"Visualization saved to {output_path}")

if __name__ == "__main__":
    # Mock run
    pass
