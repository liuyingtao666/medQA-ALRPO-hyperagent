import argparse
import json
import os
import random
import time
from datetime import datetime
from string import punctuation

from api_utils import api_handler
from data_utils import MyDataset
from score import acc_compute
from utils import load_few_shot_examples
from alrpo import alrpo_decode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_attempt_vote", type=int, default=3)
    parser.add_argument("--model_name", default="llama-70b")
    parser.add_argument("--dataset_name", default="MedQA")
    parser.add_argument("--dataset_dir", default="./datasets/MedQA/")
    parser.add_argument("--start_pos", type=int, default=0)
    parser.add_argument("--end_pos", type=int, default=-1)
    parser.add_argument("--sample_count", type=int, default=300)
    parser.add_argument("--random_seed", type=int, default=40)
    parser.add_argument("--output_files_folder", default="./outputs/ALRPO")
    parser.add_argument("--confidence_threshold", type=float, default=0.85)
    parser.add_argument("--mdt_team_count", type=int, default=4)
    parser.add_argument("--mdt_experts_per_team", type=int, default=3)
    args = parser.parse_args()
    args.method = "alrpo"

    handler = api_handler(args.model_name)
    dataobj = MyDataset("test", args, traindata_obj=None)
    end = len(dataobj) if args.end_pos == -1 else min(args.end_pos, len(dataobj))
    population = list(range(args.start_pos, end))
    random.seed(args.random_seed)
    indices = random.sample(population, min(args.sample_count, len(population)))
    few_shot_path = os.path.join(args.dataset_dir, "few_shot.jsonl")
    few_shot_examples = load_few_shot_examples(few_shot_path, 3)

    stamp = datetime.now().strftime("%m%d_%H%M%S")
    output_base = os.path.join(args.output_files_folder, f"{args.model_name}-alrpo-{stamp}")
    os.makedirs(args.output_files_folder, exist_ok=True)
    failures = {"fail_clean": [], "fail_try": []}
    started = time.time()

    with open(output_base + ".jsonl", "w", encoding="utf-8") as output:
        for idx in indices:
            sample = dataobj.get_by_idx(idx)
            question = sample["question"]
            if question and question[-1] not in punctuation:
                question += "?"
            options = sample["options"]
            gold = sample["answer_idx"]
            result, fail_clean, fail_try = alrpo_decode(
                idx, idx, question, options, gold, handler, args,
                dataobj, few_shot_examples,
            )
            if fail_clean:
                failures["fail_clean"].append(idx)
            if fail_try:
                failures["fail_try"].append(idx)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")

    elapsed = time.time() - started
    metrics = acc_compute(output_base + ".jsonl")
    with open(output_base + ".log", "w", encoding="utf-8") as log:
        log.write(json.dumps({
            "args": vars(args), "indices": indices,
            "elapsed_seconds": elapsed,
            "failures": failures, "metrics": metrics,
        }, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()