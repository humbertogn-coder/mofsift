"""``campaign report``: what each round chose, what came back, and what it cost.

Failed calculations count: an excluded record is part of every number of its round. The report
compares models only on labels that neither was trained with, and refuses a statistic on fewer
rows than :data:`mofsift.predict.metrics.MIN_ROWS`. It does not say that a rule did better than
random selection: the outcomes of the records that were not chosen are not known.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from mofsift.campaign.core import ACCEPTED, EXCLUDED, Campaign
from mofsift.campaign.models import INFO, pool, predictions, seen

NOTE = (
    "The batches were chosen, not sampled: hit rates and errors describe the chosen records and are not "
    "estimates for the pool. No comparison with random selection is made, because the outcomes of the "
    "records that were not chosen are unknown."
)
COMPARISON_NOTE = (
    "A label chosen because one of the two models predicted a low value carries that model's low-side error: "
    "the comparison is biased against the model that chose. To compare models, choose part of each batch at "
    "random."
)


def _outcomes(campaign: Campaign, labels: pd.DataFrame, batch: list[str]) -> dict[str, Any]:
    known = labels[labels.index.isin(batch)]
    failed = known[known["outcome"] == EXCLUDED]
    cost = known["cost"].dropna()
    categories = failed["category"].fillna("(no category)").value_counts()
    return {
        "chosen": len(batch),
        "accepted": int((known["outcome"] == ACCEPTED).sum()),
        "excluded": len(failed),
        "excluded_by_category": {str(k): int(n) for k, n in sorted(categories.items())},
        "open": len(batch) - len(known),
        "hits": campaign.hits(known),
        "cost_known": float(cost.sum()) if len(cost) else None,
        "cost_of_excluded": float(failed["cost"].sum()) if failed["cost"].notna().any() else None,
        "records_with_unknown_cost": len(known) - len(cost),
    }


def _models(campaign: Campaign, labels: pd.DataFrame) -> dict[str, Any] | None:
    folders = [
        campaign.folder / "models" / f"{e['details']['model']:03d}"
        for e in campaign.journal()
        if e["step"] == "update"
    ]
    if len(folders) < 2:
        return None
    from mofsift.predict.metrics import compare_models

    values = labels.loc[labels["outcome"] == ACCEPTED, "value"]
    infos = [json.loads((f / INFO).read_text(encoding="utf-8")) for f in folders]
    candidates = pool(campaign).loc[values.index]
    made = [predictions(f, candidates, i) for f, i in zip(folders, infos, strict=True)]
    known = [seen(f, candidates, i) for f, i in zip(folders, infos, strict=True)]
    out = {}
    for i in range(1, len(folders)):
        rows = [record for record in values.index if record not in known[0] | known[i]]
        pair = {"retrained": made[i].loc[rows], "frozen": made[0].loc[rows]}
        out[folders[i].name] = {
            **compare_models(
                {name: p.to_numpy(dtype=float, na_value=float("nan")) for name, p in pair.items()},
                values.loc[rows].to_numpy(dtype=float),
                main="retrained",
            ),
            "labels_unseen": len(rows),
            "labels_without_a_prediction": int((pair["retrained"].isna() | pair["frozen"].isna()).sum()),
        }
    compared_on = "accepted labels whose structure neither model was trained or calibrated with"
    return {"frozen": folders[0].name, "compared_on": compared_on, "models": out, "note": COMPARISON_NOTE}


def build_report(campaign: Campaign) -> dict[str, Any]:
    labels = campaign.labels()
    rounds = [
        {
            "round": r.number,
            "strategy": r.snapshot["strategy"],
            "models": r.snapshot["models"],
            "stop_ignored": r.snapshot["stop_ignored"],
            **_outcomes(campaign, labels, r.batch),
        }
        for r in campaign.rounds()
    ]
    state = campaign.state
    return {
        "campaign": state["name"],
        "target": state["target"],
        "cost_unit": state["cost_unit"],
        "hit": state["hit"],
        "rounds": rounds,
        "total": _outcomes(campaign, labels, list(campaign.chosen())),
        "stopping_rules": state["stop"],
        "stopping_rules_reached": campaign.reached(),
        "model_comparison": _models(campaign, labels),
        "note": NOTE,
    }


def report_text(report: dict[str, Any]) -> str:
    unit = report["cost_unit"]

    def line(name: str, row: dict[str, Any]) -> str:
        cost = "cost unknown" if row["cost_known"] is None else f"{row['cost_known']:g} {unit}"
        if row["cost_known"] is not None and row["records_with_unknown_cost"]:
            cost += f" (without {row['records_with_unknown_cost']} record(s) of unknown cost)"
        hits = "" if row["hits"] is None else f", {row['hits']} hit(s)"
        return (
            f"  {name}: {row['chosen']} chosen, {row['accepted']} accepted{hits}, "
            f"{row['excluded']} excluded, {row['open']} open; {cost}"
        )

    lines = [f"campaign {report['campaign']}: {report['target']['name']} in {report['target']['unit']}"]
    lines += [line(f"round {r['round']}", r) for r in report["rounds"]] + [line("total", report["total"])]
    if report["hit"]:
        lines.append(f"  a hit is: {report['hit']}")
    lines += [f"  stopping rule holds: {text}" for text in report["stopping_rules_reached"]]
    compared = report["model_comparison"]
    if compared:
        for name, found in compared["models"].items():
            d = found["absolute_error_difference"]["retrained_minus_frozen"]
            text = (
                f"not computed ({d['refused']})"
                if "refused" in d
                else f"{d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] "
                f"{report['target']['unit']}, n = {d['n']}"
            )
            lines.append(f"  absolute error, model {name} minus frozen {compared['frozen']}: {text}")
            if found["labels_without_a_prediction"]:
                n = found["labels_without_a_prediction"]
                lines.append(f"    {n} of {found['labels_unseen']} unseen label(s) have no prediction")
        lines.append(f"  {COMPARISON_NOTE}")
    return "\n".join([*lines, f"  {report['note']}"])
