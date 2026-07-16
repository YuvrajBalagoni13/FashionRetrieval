import torch
import numpy as np
from PIL import Image
from typing import List
from ultralytics import YOLO

class Detector:
    """
    Extract crop of fashion attribute from the image using YOLO detection
    This detects person & prefers the crop which is close to center & has large area.
    Also keeps fixed crop aspect ration which is optional & useful for CLIP based models.
    """
    def __init__(self, model_name: str = 'yolov8n.pt', confidence_threshold: float = 0.5) -> None:
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.target_class_id = 0

    def extract_crops(self, image: Image.Image, fix_image_ratio: bool = True) -> List[Image.Image]:
        img_array = np.array(image.convert('RGB'))
        img_center_x, img_center_y = image.size[0] / 2.0, image.size[1] / 2.0

        results = self.model.predict(img_array, verbose=False)

        crops = []
        crops_info = []

        result = results[0]
        boxes = result.boxes

        for box in boxes:
            class_id = int(box.cls[0].item())
            confidence = box.conf[0].item()

            if class_id == self.target_class_id and confidence >= self.confidence_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                box_area = (y2 - y1) * (x2 - x1)

                box_center_distance = np.sqrt(
                    (((x1 + x2) / 2.0) - img_center_x) ** 2 + (((y1 + y2) / 2.0) - img_center_y) ** 2
                )

                crops_info.append({
                    "crop_coordinates": (x1, y1, x2, y2),
                    "area": box_area,
                    "center_distance": box_center_distance
                })
        
        if not crops_info: return image

        crops_info = sorted(
            crops_info,
            key = lambda x : (x['center_distance'] / (x['area'] ** 0.5 + 1e-5))
        )

        x1, y1, x2, y2 = crops_info[0]['crop_coordinates']
        cropped_img = image.crop((x1, y1, x2, y2))

        return self.fix_ratio(cropped_img) if fix_image_ratio else cropped_img
    
    @staticmethod
    def fix_ratio(img: Image.Image, target_ratio=1.6, fill=(0,0,0)) -> Image.Image:
        w, h = img.size
        current_ratio = h / w
        if current_ratio > target_ratio:
            new_w = int(h / target_ratio)
            new_img = Image.new("RGB", (new_w, h), fill)
            new_img.paste(img, ((new_w - w) // 2, 0))
        else:
            new_h = int(w * target_ratio)
            new_img = Image.new("RGB", (w, new_h), fill)
            new_img.paste(img, (0, (new_h - h) // 2))
        return new_img