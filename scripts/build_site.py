"""Export recorded evaluation output for the demo page in docs/.

python scripts/build_site.py --results results/hf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_conflict_bench import build

SIDES = {"unchecked": "contradictory/dense_only", "checked": "nli_tau_c_0.4"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/hf"))
    parser.add_argument("--out", type=Path, default=Path("docs/data.json"))
    args = parser.parse_args()

    summary = json.loads((args.results / "summary.json").read_text("utf-8"))
    questions = {q.qid: q for q in build().questions}
    recorded: dict[str, dict[str, Any]] = {}
    for line in (args.results / "log.jsonl").read_text("utf-8").splitlines():
        row = json.loads(line)
        for side, condition in SIDES.items():
            if row["condition"] == condition:
                entry = recorded.setdefault(
                    row["qid"],
                    {
                        "question": row["question"],
                        "kind": row["kind"],
                        "gold": questions[row["qid"]].gold,
                    },
                )
                entry[side] = {
                    key: row[key] for key in ("answer", "verdict", "outcome", "claims", "warnings")
                }
    data = {"summary": summary, "questions": list(recorded.values())}
    args.out.write_text(
        json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{len(recorded)} questions -> {args.out}")


if __name__ == "__main__":
    main()
