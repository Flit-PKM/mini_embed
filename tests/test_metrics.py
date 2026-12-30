from mini_embed.metrics import composite_accuracy, cross_topic, metrics_from_eval_report


def test_composite_accuracy():
    acc = composite_accuracy(0.9, 0.7, 0.3, 0.15)
    assert abs(acc - (0.6 + 0.3 + 0.9 + 0.7) / 6) < 1e-9
    assert abs(cross_topic(0.3, 0.15) - 0.225) < 1e-9


def test_metrics_from_eval_report():
    report = {
        "wikipedia": {"title": {"recall@10": 1.0}, "rare": {"recall@10": 0.5}},
        "beir": {"scifact": {"ndcg@10": 0.2}, "nfcorpus": {"ndcg@10": 0.1}},
        "latency": {"p50_ms": 1.5},
        "model_bytes": {"ship_bytes": 1_000_000},
    }
    m = metrics_from_eval_report(report)
    assert m["accuracy"] == composite_accuracy(1.0, 0.5, 0.2, 0.1)
    assert m["ship_bytes"] == 1_000_000