from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_rows(predictions_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with predictions_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {predictions_path}: {exc}"
                ) from exc
    return rows


def _all_support_docs_present(
    observed_doc_ids: list[str] | tuple[str, ...],
    supporting_doc_ids: list[str] | tuple[str, ...],
) -> float:
    support = set(supporting_doc_ids)
    if not support:
        return 0.0
    return float(support.issubset(set(observed_doc_ids)))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def calculate_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    retrieval_values: list[float] = []
    rerank_values: list[float] = []
    runtime_errors = 0

    for row in rows:
        if row.get("error"):
            runtime_errors += 1

        supporting_doc_ids = row.get("supporting_doc_ids")
        retrieved_doc_ids = row.get("retrieved_doc_ids")
        reranked_doc_ids = row.get("reranked_doc_ids")

        if not isinstance(supporting_doc_ids, list):
            raise ValueError("Each row must contain a list field 'supporting_doc_ids'.")
        if not isinstance(retrieved_doc_ids, list):
            raise ValueError("Each row must contain a list field 'retrieved_doc_ids'.")
        if not isinstance(reranked_doc_ids, list):
            raise ValueError("Each row must contain a list field 'reranked_doc_ids'.")

        retrieval_values.append(
            _all_support_docs_present(retrieved_doc_ids, supporting_doc_ids)
        )
        rerank_values.append(
            _all_support_docs_present(reranked_doc_ids, supporting_doc_ids)
        )

    return {
        "questions_loaded": len(rows),
        "runtime_errors": runtime_errors,
        "metrics": {
            "all_support_docs_retrieved": _mean(retrieval_values),
            "all_support_docs_after_rerank": _mean(rerank_values),
        },
        "counts": {
            "all_support_docs_retrieved": int(sum(retrieval_values)),
            "all_support_docs_after_rerank": int(sum(rerank_values)),
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate strict MuSiQue support-document coverage metrics from an existing predictions.jsonl file."
        )
    )
    parser.add_argument(
        "predictions_path",
        type=Path,
        help="Path to a MuSiQue predictions.jsonl file produced in retrieval mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    rows = _load_rows(args.predictions_path)
    summary = calculate_metrics(rows)
    summary["predictions_path"] = str(args.predictions_path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())