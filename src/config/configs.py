from dataclasses import dataclass
from pydantic import BaseModel
from typing import Literal, Optional

@dataclass
class Config:
    db_path: str = "data/vector_db"
    data_path: str = "data/test"
    data_size: Optional[int] = None
    global_embedding_model_name: str = "hf-hub:Marqo/marqo-fashionSigLIP"
    global_embedder_type: Literal["open_clip", "transformers"] = 'open_clip'
    attribute_embedding_model_name: str = "hf-hub:Marqo/marqo-fashionSigLIP"
    attribute_embedder_type: Literal["open_clip", "transformers"] = 'open_clip'
    detector_model_name: str = "yolov8n.pt"
    fix_image_ratio: bool = True
    detector_conf_threshold: float = 0.5

    
    retrieval_type: Literal["global", "attribute", "fused"] = "fused"
    ranking_type: Literal["rrf", "fr"] = "rrf"
    global_coeff: float = 0.5
    attribute_coeff: float = 0.5

    @property
    def use_shared_embedder(self) -> bool:
        return (
            self.attribute_embedding_model_name == self.global_embedding_model_name 
            and self.attribute_embedder_type == self.global_embedder_type
        )