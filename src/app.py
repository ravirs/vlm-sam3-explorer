import streamlit as st
import os
import sys
import torch
from PIL import Image
import numpy as np

# Add src to path so we can import engines
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.vlm_engine import VLMEngine
from src.sam3_engine import SAM3Engine
from src.measurements import MeasurementCalculator
import pandas as pd

st.set_page_config(page_title="VLM + SAM 3 Explorer", layout="wide")

@st.cache_resource
def load_vlm():
    return VLMEngine()

@st.cache_resource
def load_sam3():
    try:
        return SAM3Engine()
    except Exception as e:
        st.error(f"Failed to load SAM 3: {e}")
        return None

def main():
    st.title("VLM + SAM 3 Explorer")
    st.markdown("Upload an image, analyze it with a VLM, and segment objects with SAM 3.")

    # Sidebar
    st.sidebar.header("Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5)
    
    st.sidebar.subheader("Advanced Tuning")
    box_nms_thresh = st.sidebar.slider("Box NMS Threshold", 0.1, 1.0, 0.5, help="Lower value removes more overlapping boxes.")
    min_mask_area = st.sidebar.number_input("Min Mask Area (pixels)", min_value=0, value=0, help="Remove small noise masks.")
    
    st.sidebar.subheader("Calibration")
    enable_measurements = st.sidebar.checkbox("Enable Measurements", value=False)
    pixels_per_unit = 1.0
    unit_name = "px"
    if enable_measurements:
        pixels_per_unit = st.sidebar.number_input("Pixels per Unit", min_value=0.1, value=100.0, help="E.g., if 100 pixels = 1 cm, enter 100.")
        unit_name = st.sidebar.text_input("Unit Name", "cm")

    # Load Models
    with st.spinner("Loading Models..."):
        vlm = load_vlm()
        sam3 = load_sam3()

    if sam3:
        # Update confidence threshold if supported
        if hasattr(sam3.processor, "confidence_threshold"):
             sam3.processor.confidence_threshold = confidence_threshold

    # Main Area
    uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, width="stretch")

        # Analysis Section
        st.sidebar.subheader("Analysis")
        prompt = st.sidebar.text_input("VLM Prompt", "list the main objects in the image, separated by commas")
        
        if st.sidebar.button("Analyze Image"):
            with st.spinner("Analyzing..."):
                # Save temp image for VLM (it expects a path)
                temp_path = "temp_image.jpg"
                image.save(temp_path)
                
                description = vlm.analyze_image(temp_path, prompt=prompt)
                st.session_state['description'] = description
                st.session_state['concepts'] = [c.strip() for c in description.split(',') if c.strip()]
                if len(st.session_state['concepts']) == 1 and len(description.split()) > 5:
                     st.session_state['concepts'] = [description]
                
                st.success("Analysis Complete!")

        if 'description' in st.session_state:
            st.subheader("VLM Analysis")
            st.write(f"**Description:** {st.session_state['description']}")
            
            # Allow user to edit concepts
            concepts_str = ", ".join(st.session_state['concepts'])
            concepts_input = st.text_area("Extracted Concepts (Edit to refine segmentation)", value=concepts_str, help="Separate concepts by commas.")
            
            # Update session state concepts based on edit
            if concepts_input:
                st.session_state['concepts'] = [c.strip() for c in concepts_input.split(',') if c.strip()]

            st.write(f"**Concepts to Segment:** {st.session_state['concepts']}")

            # Segmentation Section
            if sam3:
                if st.button("Segment Objects"):
                    with st.spinner("Segmenting..."):
                        temp_path = "temp_image.jpg"
                        # Ensure temp image exists
                        if not os.path.exists(temp_path):
                            image.save(temp_path)
                            
                        results = sam3.segment_concepts(
                            temp_path, 
                            st.session_state['concepts'],
                            box_nms_thresh=box_nms_thresh,
                            min_mask_area=min_mask_area
                        )
                        
                        # Visualize
                        output_path = "output_segmentation_ui.png"
                        sam3.visualize(temp_path, results, output_path=output_path)
                        
                        result_image = Image.open(output_path)
                        with col2:
                            st.subheader("Segmented Image")
                            st.image(result_image, width="stretch")
                        
                        # Measurements
                        if enable_measurements:
                            st.subheader("Measurements")
                            calculator = MeasurementCalculator(pixels_per_unit, unit_name)
                            
                            all_measurements = []
                            for concept, data in results.items():
                                masks = data["masks"]
                                boxes = data["boxes"]
                                
                                # Convert to numpy if needed
                                if isinstance(masks, torch.Tensor): masks = masks.cpu().numpy()
                                if isinstance(boxes, torch.Tensor): boxes = boxes.cpu().numpy()
                                
                                for i in range(len(masks)):
                                    mask = masks[i]
                                    if mask.ndim > 2: mask = mask[0]
                                    box = boxes[i] if len(boxes) > i else None
                                    
                                    meas = calculator.calculate(mask, box)
                                    meas["Object"] = f"{concept} #{i+1}"
                                    all_measurements.append(meas)
                            
                            if all_measurements:
                                df = pd.DataFrame(all_measurements)
                                # Move Object column to front
                                cols = ['Object'] + [c for c in df.columns if c != 'Object']
                                df = df[cols]
                                st.dataframe(df)
            else:
                st.warning("SAM 3 is not available. Segmentation disabled.")

if __name__ == "__main__":
    main()
