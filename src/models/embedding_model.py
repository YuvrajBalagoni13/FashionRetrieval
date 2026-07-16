import torch
import open_clip
from PIL import Image
import numpy as np
from typing import List, Optional
from transformers import AutoModel, AutoProcessor

def get_embedder(embedder_type: str, model_name: str, device: Optional[str] = None):
    if embedder_type == 'open_clip':
        embedder = OpenClipEmbedder(model_name=model_name, device=device)
    else:
        embedder = TransformersEmbedder(model_name=model_name, device=device)
    return embedder    

class OpenClipEmbedder:
    def __init__(self, model_name: str, device: Optional[str] = None) -> None:
        if device:
            self.device = device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.model, _, self.preprocessor = open_clip.create_model_and_transforms(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model.to(self.device)
        self.model.eval()

    def encode_image(self, image: Image.Image) -> np.ndarray:
        processed_image = self.preprocessor(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_embeds = self.model.encode_image(processed_image, normalize=True)
        return image_embeds.cpu().numpy().flatten()
    
    def encode_text(self, text: str) -> np.ndarray:
        text_tokens = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            text_embeds = self.model.encode_text(text_tokens, normalize=True)
        return text_embeds.cpu().numpy().flatten()


class TransformersEmbedder:
    def __init__(self, model_name: str =  "", device: Optional[str] = None) -> None:
        if device:
            self.device = device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        self.model.to(self.device)
        self.model.eval()

    def encode_image(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            image_embeds = outputs / outputs.norm(dim=-1, keepdim=True)
        return image_embeds.cpu().numpy().flatten()
    
    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=text, padding="max_length", return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)
            text_embeds = outputs / outputs.norm(dim=-1, keepdim=True)
        return text_embeds.cpu().numpy().flatten()