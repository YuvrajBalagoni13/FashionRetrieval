from pathlib import Path
import chromadb as db
from typing import List, Dict, Any, Optional
import numpy as np

class ChromaDBStore:
    def __init__(self, db_path: str = "") -> None:
        self.client = db.PersistentClient(path=db_path)
        self.global_collection = self.client.get_or_create_collection(
            name = "global_data_embeddings",
            metadata = {"hnsw:space": "cosine"}
        )
        self.attribute_collection = self.client.get_or_create_collection(
            name = "attribute_data_embeddings",
            metadata = {"hnsw:space": "cosine"}
        )
        self.possible_retrieval_types = ['global', 'attribute', 'fused']
        self.possible_ranking_types = ['rrf', 'fr']

    def upsert_data(
            self, 
            image_id: str, 
            metadata: Dict[str, str],
            global_embedding: Optional[np.ndarray] = None, 
            attribute_embedding: Optional[np.ndarray] = None
        ) -> None:
        if global_embedding is not None:
            self.global_collection.upsert(
                ids = [image_id],
                embeddings = [global_embedding],
                metadatas = [metadata]
            )
        
        if attribute_embedding is not None:
            self.attribute_collection.upsert(
                ids = [image_id],
                embeddings = [attribute_embedding],
                metadatas = [metadata]
            )
    
    def retrieve_data(
            self, 
            global_query_embedding: np.ndarray, 
            attribute_query_embedding: np.ndarray,
            top_k: int = 5,
            retrieval_type: str = 'fused',
            ranking_type: Optional[str] = "rrf",
            global_coeff: float = 0.5,
            attribute_coeff: float = 0.5
        ) -> List[Dict[str, Any]]:

        if retrieval_type == 'global':
            raw_global_results = self.global_collection.query(
                query_embeddings=[global_query_embedding],
                n_results=top_k,
                include=['metadatas', 'distances']
            )
            return self.retrieval(
                results = raw_global_results, 
                top_k = top_k
            )
        elif retrieval_type == 'attribute':
            raw_attribute_results = self.attribute_collection.query(
                query_embeddings=[attribute_query_embedding],
                n_results=top_k,
                include=['metadatas', 'distances']
            )
            return self.retrieval(
                results = raw_attribute_results, 
                top_k = top_k
            )
        elif retrieval_type == 'fused':
            raw_global_results = self.global_collection.query(
                query_embeddings=[global_query_embedding],
                n_results=top_k * 10,
                include=['metadatas', 'distances']
            )
            raw_attribute_results = self.attribute_collection.query(
                query_embeddings=[attribute_query_embedding],
                n_results=top_k * 10,
                include=['metadatas', 'distances']
            )
            if ranking_type == 'rrf':
                return self.reciprocal_rank_fusion_retrieval(
                    global_results = raw_global_results,
                    attribute_results = raw_attribute_results,
                    global_coeff = global_coeff,
                    attribute_coeff = attribute_coeff,
                    K = 60,
                    top_k = top_k
                )
            elif ranking_type == 'fr':
                return self.fused_retrieval(
                    global_results = raw_global_results,
                    attribute_results = raw_attribute_results,
                    global_coeff = global_coeff,
                    attribute_coeff = attribute_coeff,
                    top_k = top_k
                )
            else:
                raise ValueError(f"Gave invalid ranking type, possible types - {self.possible_ranking_types}")
        else:
            raise ValueError(f"Gave invalid retrieval type, possible types - {self.possible_retrieval_types}")
        
    def retrieval(
            self,
            results: List[Dict[str, Any]],
            top_k: int = 5
    ) -> List[Dict[str, Any]]:
        parsed_results = []
        if not results['ids'] or not results['ids'][0]:
            return parsed_results
    
        for i in range(min(top_k, len(results['ids'][0]))):
            img_id = results['ids'][0][i]
            metadata = results['metadatas'][0][i]
            distance = results['distances'][0][i]

            parsed_results.append({
                'id': img_id,
                'metadata': metadata,
                'distance': distance
            })
        return parsed_results
    
    def reciprocal_rank_fusion_retrieval(
            self,
            global_results: List[Dict[str, Any]],
            attribute_results: List[Dict[str, Any]],
            global_coeff: float = 0.5,
            attribute_coeff: float = 0.5,
            K: int = 60,
            top_k: int = 5
    ) -> List[dict[str, Any]]:
        rrf_scores = {}
        for i in range(len(global_results['ids'][0])):
            img_id = global_results['ids'][0][i]

            if img_id not in rrf_scores:
                rrf_scores[img_id] = {
                    "metadata" : global_results['metadatas'][0][i],
                    "global_distance": None,
                    "attribute_distance": None,
                    "rrf_score": 0.0
                }
            rrf_scores[img_id]['rrf_score'] += global_coeff / (i + 1 + K)
            rrf_scores[img_id]['global_distance'] = global_results['distances'][0][i]

        for i in range(len(attribute_results['ids'][0])):
            img_id = attribute_results['ids'][0][i]

            if img_id not in rrf_scores:
                rrf_scores[img_id] = {
                    "metadata" : global_results['metadatas'][0][i],
                    "global_distance": None,
                    "attribute_distance": None,
                    "rrf_score": 0.0
                }
            rrf_scores[img_id]['rrf_score'] += attribute_coeff / (i + 1 + K)
            rrf_scores[img_id]['attribute_distance'] = attribute_results['distances'][0][i]

        sorted_items = sorted(rrf_scores.items(), key=lambda item: item[1]['rrf_score'], reverse=True)

        parsed_results = []
        for img_id, res in sorted_items[:top_k]:
            parsed_results.append({
                'id': img_id,
                'metadata': res['metadata'],
                'global_distance': res['global_distance'],
                'attribute_distance': res['attribute_distance'],
                'rrf_score': res['rrf_score']
            })
        return parsed_results
    
    def fused_retrieval(
            self, 
            global_results: List[Dict[str, Any]],
            attribute_results: List[Dict[str, Any]],
            global_coeff: float = 0.5,
            attribute_coeff: float = 0.5,
            top_k: int = 5
    ) -> List[Dict[str, Any]]:
        combined_scores = {}
        
        for i in range(len(global_results['ids'][0])):
            img_id = global_results['ids'][0][i]

            if img_id not in combined_scores:
                combined_scores[img_id] = {
                    "metadata" : global_results['metadatas'][0][i],
                    "global_distance": None,
                    "attribute_distance": None
                }
            combined_scores[img_id]['global_distance'] = global_results['distances'][0][i]

        for i in range(len(attribute_results['ids'][0])):
            img_id = attribute_results['ids'][0][i]

            if img_id not in combined_scores:
                combined_scores[img_id] = {
                    'metadata': attribute_results['metadatas'][0][i],
                    'global_distance': None, 
                    'attribute_distance': None
                }
            combined_scores[img_id]['attribute_distance'] = attribute_results['distances'][0][i]

        for img_id, data in combined_scores.items():
            global_distance = 1 - data['global_distance'] if data['global_distance'] is not None else 0.0
            attribute_distance = 1 - data['attribute_distance'] if data['attribute_distance'] is not None else 0.0
            data['final_score'] = (global_coeff * global_distance) + (attribute_coeff * attribute_distance)

        sorted_items = sorted(combined_scores.items(), key=lambda item: item[1]['final_score'], reverse=True)

        parsed_results = []
        for img_id, data in sorted_items[:top_k]:
            parsed_results.append({
                'id': img_id,
                'metadata': data['metadata'],
                'global_distance': data['global_distance'],
                'attribute_distance': data['attribute_distance'],
                'final_score': data['final_score']
            })
        return parsed_results