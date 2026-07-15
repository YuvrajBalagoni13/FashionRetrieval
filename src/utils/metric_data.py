import base64
import requests
import random
import json
import time
from pathlib import Path
from io import BytesIO
from PIL import Image
from tqdm import tqdm
from typing import Dict

class APIVLMCaptioner:
    def __init__(self, endpoint: str = "https://api.groq.com/openai/v1/chat/completions", model_name: str = "llama-3.2-11b-vision-preview", api_key: str = ""):
        self.api_key = api_key
        self.endpoint = endpoint
        self.model_name = model_name
        
        self.system_prompt = (
            "You are a image interpreter which gives a good description of a fashion image keeping these things in mind:\n"
            "1. Attribute Specific: [EXAMPLE] A person in a bright yellow raincoat.\n"
            "2. Contextual/Place: [EXAMPLE] Professional business attire inside a modern office.\n"
            "3. Complex Semantic: [EXAMPLE] Someone wearing a blue shirt sitting on a park bench.\n"
            "4. Style Inference: [EXAMPLE] Casual weekend outfit for a city walk.\n"
            "5. Compositional: [EXAMPLE] A red tie and a white shirt in a formal setting.\n"
            "So for the given image give each of the above description type with fashion included in each of them.\n"
            "description should sound in general & not specific to an image like avoid this person, the man, etc refering to an image and it should refer to fashion. Also don't keep the description too long."
        )

    def _encode_image(self, image: Image.Image) -> str:
        """Converts the PIL Image to a base64 string for the API payload."""
        buffered = BytesIO()
        image.convert('RGB').save(buffered, format="JPEG", quality=85)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    def generate_key_terms(self, image: Image.Image) -> Dict[str, str]:
        base64_image = self._encode_image(image)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model_name, 
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.system_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                        }
                    ]
                }
            ],
            "temperature" : 0.1
        }
        
        response = requests.post(self.endpoint, headers=headers, json=payload)
        
        if response.status_code != 200:
            raise ValueError(f"Groq API Error {response.status_code}: {response.text}")
            
        raw_text = response.json()["choices"][0]["message"]["content"]
        
        return self._parse_vlm_output(raw_text)

    def _parse_vlm_output(self, raw_text: str) -> Dict[str, str]:
        """Safely parses the string format into a structured dictionary."""
        metadata = {
            "Attribute": "",
            "Contextual": "",
            "Semantic": "",
            "Style": "",
            "Compositional": ""
        }
        
        for line in raw_text.split('\n'):
            line = line.strip()
            if line.startswith("**Attribute Specific**:"):
                metadata["Attribute"] = line.replace("**Attribute Specific**:", "").strip().lower()
            elif line.startswith("**Contextual/Place**:"):
                metadata["Contextual"] = line.replace("**Contextual/Place**:", "").strip().lower()
            elif line.startswith("**Complex Semantic**:"):
                metadata["Semantic"] = line.replace("**Complex Semantic**:", "").strip().lower()
            elif line.startswith("**Style Inference**:"):
                metadata["Style"] = line.replace("**Style Inference**:", "").strip().lower()
            elif line.startswith("**Compositional**:"):
                metadata["Compositional"] = line.replace("**Compositional**:", "").strip().lower()
        return metadata
    
if __name__ == "__main__":
    random.seed(42)

    captioner = APIVLMCaptioner(model_name="meta-llama/llama-4-scout-17b-16e-instruct")

    data_path = Path("data/test")
    img_list = list(data_path.rglob("*jpg"))
    metric_imgs = random.sample(img_list, 50)

    final_data = {}
    for i, img in enumerate(tqdm(metric_imgs)):
        img_id = img.stem
        try:
            image = Image.open(img)
            metadata = captioner.generate_key_terms(image)
        except Exception as e:
            print(f"skipping {img_id} due to - {e}")
            continue
        final_data[img_id] = metadata
        time.sleep(2)
        if i % 5 == 0 and i != 0:
            time.sleep(30)

        with open("save_metric_data_01.json", 'w') as f:
            json.dump(final_data, f, indent=4)