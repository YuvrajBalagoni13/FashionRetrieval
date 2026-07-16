from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse
import yaml
import json

from .models.detector import Detector
from .models.embedding_model import get_embedder
from .vector_db import ChromaDBStore
from .config.configs import Config

class BuildIndex:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.vector_db = ChromaDBStore(db_path=config.db_path)

        print(f"shared embedder - {config.use_shared_embedder}")
        self.globa_embedder = get_embedder(
            embedder_type=config.global_embedder_type, 
            model_name=config.global_embedding_model_name
        )
        self.attribute_embedder = self.globa_embedder if config.use_shared_embedder else get_embedder(
            embedder_type=config.attribute_embedder_type,
            model_name=config.attribute_embedding_model_name
        )

        self.detector = Detector(model_name=config.detector_model_name, confidence_threshold=config.detector_conf_threshold)

    def build(self) -> None:
        img_list = list(Path(self.config.data_path).rglob("*.jpg"))

        limit = config.data_size if config.data_size else len(img_list)
        for img in tqdm(img_list[:limit]):
            img_id = img.stem
            metadata = {
                'img_path' : str(img)
            }

            try:
                image = Image.open(img).convert('RGB')
                cropped_image = self.detector.extract_crops(image, fix_image_ratio=config.fix_image_ratio)

                global_embedding = self.globa_embedder.encode_image(image)
                attribute_embedding = self.attribute_embedder.encode_image(cropped_image)

                self.vector_db.upsert_data(
                    image_id=img_id,
                    metadata=metadata,
                    global_embedding=global_embedding,
                    attribute_embedding=attribute_embedding
                )
            except Exception as e:
                print(f"skipping sample {img_id}, due to - {e}")
                continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the search index")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config YAML file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_yaml = yaml.safe_load(f)

    config = Config(**config_yaml)
    indexer = BuildIndex(config=config)
    indexer.build()