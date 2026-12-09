"""CLI for training, testing and building the evaluation dashboard."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .analysis import build_analysis, to_html, to_markdown
from .dashboard import build_html
from .evaluate import CostModel
from .models import MODEL_SPECS
from .modelcard import build_model_card
from .report import evaluate_all
from .training import train_and_score


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/creditcard.csv"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--review-cost", type=float, default=CostModel.review_cost)
    ap.add_argument("--friction-cost", type=float, default=CostModel.friction_cost)
    ap.add_argument("--recall-target", type=float, default=0.8)
    ap.add_argument("--skip-training", action="store_true")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_training:
        if not args.data.exists():
            raise SystemExit(f"{args.data} not found. Run: python scripts/download_data.py")
        train_and_score(args.data, args.out, args.models, args.seed)

    costs = CostModel(args.review_cost, args.friction_cost)
    ev = evaluate_all(args.out, args.models, costs, args.recall_target, args.n_boot, args.seed)
    blocks = build_analysis(ev)
    (args.out / "dashboard.html").write_text(build_html(ev.payload, to_html(blocks)))
    (args.out / "MODEL_CARD.md").write_text(build_model_card(ev, blocks))
    (args.out / "ANALYSIS.md").write_text("# Analysis\n\n" + to_markdown(blocks))
    metrics = {"recommended": ev.recommended, "costs": asdict(costs),
               "models": {k: ev.results[k]["summary"] for k in ev.keys}, "paired": ev.paired,
               "dataset": ev.payload["dataset"]}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        from .preview import save_preview
        save_preview(ev, args.out / "dashboard_preview.png")
    except ImportError:
        print("matplotlib not installed: skipping dashboard_preview.png")
    print(f"Recommended model: {MODEL_SPECS[ev.recommended].name}")
    print(f"Wrote {args.out / 'dashboard.html'} (open in any browser), MODEL_CARD.md, ANALYSIS.md, metrics.json")


if __name__ == "__main__":
    main()
