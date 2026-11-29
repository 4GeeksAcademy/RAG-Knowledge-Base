"""Recall@3 for retrieve(). Run from the repo root: uv run python -m data.eval.recall

A question is a hit when one of its top-3 retrieved chunks has the expected
source_document AND section. min_score=0 so the threshold doesn't hide what
the search itself finds; the threshold is checked separately below.
"""

import json
from pathlib import Path

from data.pipelines.rag import MIN_SCORE, _search, embed

QUERIES_FILE = Path(__file__).parent / "test-queries.json"
K = 3
TARGET = 0.80  # BRIEFING: at least 80% of questions must have the right chunk in the top 3


def main() -> None:
    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    hits = 0
    lowest_hit_score = 1.0

    for i, q in enumerate(queries, start=1):
        # Same search as retrieve(q, k=3, min_score=0), but keeping the scores to report them.
        points = _search(embed(q["question"]), K)
        expected = (q["expected_source_document"], q["expected_section"])

        rank = next(
            (r for r, p in enumerate(points, start=1)
             if (p.payload["source_document"], p.payload["section"]) == expected),
            None,
        )

        if rank:
            hits += 1
            score = points[rank - 1].score
            lowest_hit_score = min(lowest_hit_score, score)
            status = f"HIT  rank {rank}  score {score:.3f}"
        else:
            top = points[0].payload if points else {}
            status = f"MISS top was: {top.get('source_document')} / {top.get('section')}"

        print(f"{i:2}. {status:42} {q['question']}")

    recall = hits / len(queries)
    print(f"\nRecall@{K}: {hits}/{len(queries)} = {recall:.0%}  (target {TARGET:.0%}) "
          f"-> {'PASS' if recall >= TARGET else 'FAIL'}")
    print(f"Lowest score of a correct chunk: {lowest_hit_score:.3f}  (MIN_SCORE = {MIN_SCORE})")
    if lowest_hit_score < MIN_SCORE:
        print("WARNING: some correct chunks score below MIN_SCORE and would be dropped by retrieve().")


if __name__ == "__main__":
    main()
