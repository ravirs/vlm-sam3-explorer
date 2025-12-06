# Walkthrough: VLM & SAM 3 Explorer

## Overview
We have built a "Concept Segmentation Explorer" that combines the power of Vision Language Models (VLMs) and the new Segment Anything Model 3 (SAM 3).

## Components
1.  **VLM Engine (`src/vlm_engine.py`)**: Uses `Moondream2` (a small, fast VLM) to analyze images and generate text descriptions.
2.  **SAM 3 Engine (`src/sam3_engine.py`)**: Uses Meta's `SAM 3` to segment objects based on text concepts.
    > [!NOTE]
    > On macOS, we have patched the code to bypass `triton` and `decord` dependencies which are typically required for CUDA/Video support.
3.  **Pipeline (`src/pipeline.py`)**: Connects the two. It takes an image, asks the VLM what's in it, and then tells SAM 3 to segment those items.

## How to Run
1.  **Activate Environment**:
    ```bash
    source venv/bin/activate
    ```
2.  **Run Pipeline**:
    ```bash
    python src/pipeline.py --image data/sample_image.jpg
    ```
    You can also specify a custom prompt for the VLM:
    ```bash
    python src/pipeline.py --image data/sample_image.jpg --prompt "list the furniture"
    ```
3.  **Run VLM Only (No SAM 3)**:
    If you don't have access to SAM 3 yet, you can run the VLM part only:
    ```bash
    python src/pipeline.py --image data/sample_image.jpg --vlm-only
    ```

4.  **Run Streamlit App**:
    To launch the interactive UI:
    ```bash
    streamlit run src/app.py
    ```

## Expected Output
- The script will print the VLM's description.
- It will extract concepts (e.g., "cat", "sofa").
- It will generate an image `output_segmentation.png` with the segmented masks overlaid.

## Learnings
Check `learnings.md` for a deep dive into how VLMs and SAM 3 work together!
