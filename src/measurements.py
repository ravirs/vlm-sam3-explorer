import numpy as np
import math

class MeasurementCalculator:
    def __init__(self, pixels_per_unit: float = 1.0, unit_name: str = "px"):
        """
        Initialize with a calibration factor.
        :param pixels_per_unit: How many pixels correspond to 1 unit (e.g., 100 pixels = 1 cm).
        :param unit_name: The name of the unit (e.g., "cm", "mm", "in").
        """
        self.pixels_per_unit = pixels_per_unit
        self.unit_name = unit_name

    def calculate(self, mask: np.ndarray, box: np.ndarray) -> dict:
        """
        Calculate measurements for a single object.
        :param mask: Boolean numpy array of shape (H, W).
        :param box: Bounding box [x1, y1, x2, y2].
        :return: Dictionary of measurements.
        """
        measurements = {}
        
        # 1. Bounding Box Dimensions
        if box is not None and len(box) == 4:
            width_px = box[2] - box[0]
            height_px = box[3] - box[1]
            
            measurements[f"width ({self.unit_name})"] = width_px / self.pixels_per_unit
            measurements[f"height ({self.unit_name})"] = height_px / self.pixels_per_unit
            
        # 2. Mask Area
        if mask is not None:
            area_px = np.sum(mask)
            # Area scales with the square of the linear factor
            area_units = area_px / (self.pixels_per_unit ** 2)
            measurements[f"area ({self.unit_name}^2)"] = area_units
            
            # 3. Equivalent Radius (assuming circle)
            # Area = pi * r^2  =>  r = sqrt(Area / pi)
            radius_units = math.sqrt(area_units / math.pi)
            measurements[f"equiv_radius ({self.unit_name})"] = radius_units

        return measurements

    def format_results(self, results: dict) -> str:
        """Helper to format results as a string."""
        parts = []
        for k, v in results.items():
            parts.append(f"{k}: {v:.2f}")
        return ", ".join(parts)
