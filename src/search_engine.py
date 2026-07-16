from typing import List
import argparse
import yaml

from .models.embedding_model import get_embedder
from .models.detector import Detector
from .vector_db import ChromaDBStore
from .config.configs import Config

class SearchEngine:
    def __init__(self, config: Config):
        self.config = config
        self.vector_db = ChromaDBStore(db_path=config.db_path)

        print(f"shared embedders - {config.use_shared_embedder}")
        self.global_embedder = get_embedder(
            embedder_type=config.global_embedder_type, 
            model_name=config.global_embedding_model_name
        )
        self.attribute_embedder = self.global_embedder if config.use_shared_embedder else get_embedder(
            embedder_type=config.attribute_embedder_type,
            model_name=config.attribute_embedding_model_name
        )

    def search(self, query: str, top_k: int) -> List[str]:
        global_query_embedding = self.global_embedder.encode_text(query)
        attribute_query_embedding = self.attribute_embedder.encode_text(query)
        results = self.vector_db.retrieve_data(
            global_query_embedding=global_query_embedding,
            attribute_query_embedding=attribute_query_embedding,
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