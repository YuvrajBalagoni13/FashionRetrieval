from dataclasses import dataclass

@dataclass
class Config:
    db_path: str = "data/vector_db"
    data_path: str = "data/test"
    data_size: int = 1000
    embedding_model_name: str = "hf-hub:Marqo/marqo-fashionSigLIP"
    detector_model_name: str = "yolov8n.pt"
    fix_image_ratio: bool = True
    detector_conf_threshold: float = 0.5
    retrieval_type: str = "fused"
    ranking_type: str = "rrf"
    global_coeff: float = 0.5
    attribute_coeff: float = 0.5