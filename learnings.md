# Learnings: Vision Language Models & SAM 3

## Vision Language Models (VLMs)
VLMs are models that can understand both images and text. They bridge the gap between computer vision and natural language processing.
- **How they work**: They typically have a vision encoder (like ViT or SigLIP) to process images and a language model (like LLaMA or Gemma) to process text. The visual features are projected into the language model's embedding space.
- **Capabilities**: Image captioning, Visual Question Answering (VQA), and sometimes object detection (if trained for it).
- **In this project**: We used **PaliGemma**, a small but powerful VLM from Google, to "see" the image and describe its contents.

## Segment Anything Model 3 (SAM 3)
SAM 3 is the latest evolution of the Segment Anything Model by Meta.
- **Key Innovation**: **Open-Vocabulary Concept Segmentation**. Unlike SAM 1 (geometric prompts like points/boxes) or SAM 2 (video tracking), SAM 3 can understand "concepts" directly from text.
- **How they work**: It aligns visual features with text embeddings, allowing you to ask for "a red car" or "the person in the back" and get a precise segmentation mask.
- **Architecture**: It uses a dual encoder-decoder transformer with a DETR-style detector and a SAM 2-inspired tracker.

## The Synergy
By combining a VLM and SAM 3, we create a powerful pipeline:
1.  **VLM** acts as the "Eyes and Brain" that scans the scene and lists what's there (e.g., "I see a cat and a sofa").
2.  **SAM 3** acts as the "Hands" that precisely locate and outline those specific objects.

This allows for fully automated, semantic understanding of images without predefined categories!
