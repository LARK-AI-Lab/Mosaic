import json
import logging
import os
from collections import Counter
from pathlib import Path

from examples.search_agent_compact_rl.eval.postprocess import collapse_trajectory_records as collapse_compact
from examples.search_agent_compact_rl.eval.utils import build_compact_eval_record
from examples.search_agent_subagent_rl.eval.postprocess import collapse_trajectory_records as collapse_subagent

logger = logging.getLogger(__name__)


def trajectory_results(samples, mode: str) -> list[dict]:
    records = [build_compact_eval_record(sample) for sample in samples]
    session_counts = Counter(record["rollout_id"] for record in records)
    collapse = collapse_subagent if mode == "subagent" else collapse_compact
    results = []
    for record in collapse(records):
        metadata = record["metadata"]
        query_id = metadata["query_id"]
        num_sessions = metadata["num_sessions"]
        if num_sessions != session_counts[record["rollout_id"]]:
            raise ValueError(f"Inconsistent session count for query {query_id}")

        judge = metadata["judge_metrics"]
        no_answer = bool(judge.get("skipped_no_answer"))
        score = metadata["trajectory_raw_reward"]
        valid = (no_answer and score == 0) or (judge.get("success") == 1 and score in (0, 1))
        failed = not valid or bool(judge.get("fallback") or judge.get("judge_failed"))
        results.append(
            {
                "index": record["index"],
                "query_id": query_id,
                "extracted_answer": "" if no_answer else record["extracted_answer"],
                "reward": None if failed else int(score),
                "num_sessions": num_sessions,
                "no_answer": no_answer,
                "judge_metrics": judge,
            }
        )
    return sorted(results, key=lambda row: row["index"])


def summarize(results: list[dict], expected: int) -> dict:
    n = len(results)
    if n != expected or [row["index"] for row in results] != list(range(expected)):
        raise ValueError(f"Expected one trajectory for each of {expected} questions, got {n}")
    if len({row["query_id"] for row in results}) != n:
        raise ValueError("Duplicate BrowseComp query IDs")

    failures = sum(row["reward"] is None for row in results)
    correct = sum(row["reward"] == 1 for row in results)
    return {
        "num_questions": n,
        "num_correct": correct,
        "accuracy": correct / n if failures == 0 else None,
        "avg_num_sessions": sum(row["num_sessions"] for row in results) / n,
        "no_answer_rate": sum(row["no_answer"] for row in results) / n,
        "judge_fallback_count": sum(bool(row["judge_metrics"].get("fallback")) for row in results),
        "judge_failure_count": failures,
    }


def log_search_agent_eval_rollout_data(rollout_id, args, data, extra_metrics=None) -> bool:
    from slime.utils import logging_utils
    from slime.utils.metric_utils import compute_rollout_step

    mode = os.environ["SA_EVAL_MODE"]
    output_dir = Path(os.environ["SA_EVAL_OUTPUT_DIR"])
    results = trajectory_results(data["browsecomp"]["samples"], mode)
    metrics = summarize(results, int(os.environ["SA_EVAL_NUM_EXAMPLES"]))
    report = {
        "checkpoint": args.hf_checkpoint,
        "mode": mode,
        "judge": os.environ["JUDGE_MODEL"],
        **metrics,
    }

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
        for row in results:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    log_dict = dict(extra_metrics or {})
    log_dict.update({f"eval/browsecomp/{key}": value for key, value in metrics.items() if value is not None})
    log_dict["eval/step"] = compute_rollout_step(args, rollout_id)
    logger.info("BrowseComp results in %s: %s", output_dir, metrics)
    logging_utils.log(args, log_dict, step_key="eval/step")
    if metrics["judge_failure_count"]:
        raise RuntimeError(f"BrowseComp judging incomplete. See {output_dir / 'report.json'}")
    return True
