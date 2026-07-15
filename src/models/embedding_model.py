import torch
import open_clip
from PIL import Image
from typing import List

class OpenClipEmbedder:
    def __init__(self, model_name: str, device: str = None) -> None:
        if device:
            self.device = device
        else:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.model, _, self.preprocessor = open_clip.create_model_and_transforms(model_name)
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model.to(self.device)
        self.model.eval()

    def encode_image(self, image: Image.Image) -> List[float]:
        processed_image = self.preprocessor(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            image_embeds = self.model.encode_image(processed_image)
            image_embeds /= image_embeds.norm(dim=-1, keepdim=True)
        return image_embeds.cpu().numpy().flatten()
    
    def encode_text(self, text: str) -> List[float]:
        text_tokens = self.tokenizer(text).to(self.device)
        with torch.no_grad():
            text_embeds = self.model.encode_text(text_tokens)
            text_embeds /= text_embeds.norm(dim=-1, keepdim=True)
        return text_embeds.cpu().numpy().flatten()