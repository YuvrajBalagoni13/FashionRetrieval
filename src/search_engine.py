from typing import List
import argparse
import yaml

from .models.embedding_model import OpenClipEmbedder
from .models.detector import Detector
from .vector_db import ChromaDBStore
from .config.configs import Config

class SearchEngine:
    def __init__(self, config: Config):
        self.config = config
        self.vector_db = ChromaDBStore(db_path=config.db_path)
        self.embedder = OpenClipEmbedder(model_name=config.embedding_model_name)
        self.detector = Detector(model_name=config.detector_model_name, confidence_threshold=config.detector_conf_threshold)

    def search(self, query: str, top_k: int) -> List[str]:
        query_embedding = self.embedder.encode_text(query)
        results = self.vector_db.retrieve_data(
            query_embedding=query_embedding,
            top_k=top_k,
            retrieval_type=self.config.retrieval_type,
            ranking_type=self.config.ranking_type,
            global_coeff=self.config.global_coeff,
            attribute_coeff=self.config.attribute_coeff
        )
        return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the fashion search engine")
    parser.add_argument("--query", type=str, help="Natural language search query")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to return")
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
    se = SearchEngine(config=config)
    results = se.search(query=args.query, top_k=args.top_k)
    for res in results:
        print(f"{res['id']} - {res['metadata']['img_path']}")