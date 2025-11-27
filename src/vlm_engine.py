import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import logging

class VLMEngine:
    def __init__(self, model_id="vikhyatk/moondream2", device=None):
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.model_id = model_id
        print(f"Loading VLM: {model_id} on {device}...")
        # Moondream requires trust_remote_code=True
        self.model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        print("VLM Loaded.")

    def analyze_image(self, image_path, prompt="Describe this image."):
        image = Image.open(image_path).convert("RGB")
        enc_image = self.model.encode_image(image)
        description = self.model.answer_question(enc_image, prompt, self.tokenizer)
        return description

if __name__ == "__main__":
    vlm = VLMEngine()
    print(vlm.analyze_image("data/sample_image.jpg"))
