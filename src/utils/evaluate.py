from collections import defaultdict
from tqdm import tqdm
import json
import yaml
import argparse

from ..search_engine import SearchEngine
from ..config.configs import Config

def evaluate(config, eval_data, k_values=(1, 5, 10)):
    results = defaultdict(lambda: defaultdict(list))  
    mrr_scores = defaultdict(list)
    search_engine = SearchEngine(config)

    for img_id, captions in tqdm(eval_data.items()):
        for style, query_text in captions.items():
            ranked_results = search_engine.search(query_text, top_k=max(k_values))
            ranked_ids = [r["id"] for r in ranked_results]

            if img_id in ranked_ids:
                rank = ranked_ids.index(img_id) + 1
                mrr_scores[style].append(1.0 / rank)
            else:
                mrr_scores[style].append(0.0)

            for k in k_values:
                hit = img_id in ranked_ids[:k]
                results[style][k].append(hit)

    summary = {}
    for style in results:
        summary[style] = {
            f"hit@{k}": sum(results[style][k]) / len(results[style][k])
            for k in k_values
        }
        summary[style]["mrr"] = sum(mrr_scores[style]) / len(mrr_scores[style])

    overall = {
        f"hit@{k}": sum(s[f"hit@{k}"] for s in summary.values()) / len(summary)
        for k in k_values
    }
    overall["mrr"] = sum(s["mrr"] for s in summary.values()) / len(summary)
    summary["overall"] = overall
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full evaluation across all retrieval/ranking methods")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--eval_data",
        type=str,
        default="json/save_metric_data_01.json",
        help="Path to eval captions JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="json/final_report_10.json",
        help="Path to write the final report JSON",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_yaml = yaml.safe_load(f)
    with open(args.eval_data, "r") as f:
        eval_data = json.load(f)

    config = Config(**config_yaml)

    possible_retrieval_methods = ['global', 'attribute', 'fused']
    possible_ranking_methods = ['rrf', 'fr']

    results = {}
    for retrieval_methods in possible_retrieval_methods:
        config.retrieval_type = retrieval_methods
        if retrieval_methods == 'fused':
            for ranking_methods in possible_ranking_methods:
                config.ranking_type = ranking_methods
                print(f"{retrieval_methods}-{ranking_methods}")
                summary = evaluate(config, eval_data)
                results[f"{retrieval_methods}-{ranking_methods}"] = summary
        else:
            print(retrieval_methods)
            summary = evaluate(config, eval_data)
            results[retrieval_methods] = summary

    results['metadata'] = config_yaml
    with open(args.output, "w") as f:
        json.dump(results, f, indent=4)