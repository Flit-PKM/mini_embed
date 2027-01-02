"""Retrieval ranking metrics shared by eval reports and scripts."""

from __future__ import annotations

from typing import Any


def cross_topic(scifact_ndcg: float, nfcorpus_ndcg: float) -> float:
    return (scifact_ndcg + nfcorpus_ndcg) / 2


def composite_accuracy(
    title_recall: float,
    rare_recall: float,
    scifact_ndcg: float,
    nfcorpus_ndcg: float,
) -> float:
    """BEIR-weighted accuracy (see PHASES.md)."""
    return (2 * scifact_ndcg + 2 * nfcorpus_ndcg + title_recall + rare_recall) / 6


def metrics_from_eval_report(report: dict[str, Any]) -> dict[str, float | None]:
    wiki = report["wikipedia"]
    beir = report["beir"]
    t = float(wiki["title"]["recall@10"])
    r = float(wiki["rare"]["recall@10"])
    sci = float(beir["scifact"]["ndcg@10"])
    nfc = float(beir["nfcorpus"]["ndcg@10"])
    lat = report.get("latency") or {}
    mb = report.get("model_bytes") or {}
    return {
        "title": t,
        "rare": r,
        "sci": sci,
        "nfc": nfc,
        "cross_topic": cross_topic(sci, nfc),
        "accuracy": composite_accuracy(t, r, sci, nfc),
        "encode_p50_ms": lat.get("p50_ms"),
        "ship_bytes": mb.get("ship_bytes"),
    }


def harness_key(report: dict[str, Any]) -> str:
    h = report.get("harness")
    if not h:
        return "unknown"
    return "|".join(
        [
            str(h.get("data_dir", "?")),
            f"len{h.get('max_len', '?')}",
            str(h.get("chunk_policy", "?")),
            str(h.get("beir_index", "?")),
            (h.get("test_chunks_sha256") or "")[:12],
        ]
    )