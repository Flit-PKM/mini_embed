from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from mini_embed.chunking import (
    aggregate_pool_score,
    chunk_settings,
    chunks_for_document,
    configure_chunking,
)
from mini_embed.data import BEIR_DATASETS, TOKEN_RE, file_sha256, read_jsonl
from mini_embed.infer import Embedder, Index, prefix_normalize
from mini_embed.log import ensure_logging, get_logger, log_progress
from mini_embed.train import save_untrained

log = get_logger("eval")


def _recall_mrr(ranks: list[int | None], k: int = 10) -> dict[str, float]:
    rec = 0
    mrr = 0.0
    for rank in ranks:
        if rank is not None and rank <= k:
            rec += 1
            mrr += 1.0 / rank
    n = max(len(ranks), 1)
    return {f"recall@{k}": rec / n, f"mrr@{k}": mrr / n, "n": len(ranks)}


def default_eval_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _texts_sha256(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_or_tokenize(
    embedder: Embedder,
    texts: list[str],
    cache_path: Path,
    source_sha256: str,
) -> list[list[int]]:
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        ids = payload.get("ids")
        if (
            payload.get("source_sha256") == source_sha256
            and isinstance(ids, list)
            and len(ids) == len(texts)
        ):
            log.info("token cache hit path=%s n=%s", cache_path, len(texts))
            return ids
        log.info("token cache stale path=%s", cache_path)
    log.info("tokenizing n=%s cache=%s", len(texts), cache_path)
    ids = []
    for i, text in enumerate(texts, start=1):
        ids.append(embedder.tokenizer.encode(text, max_len=embedder.max_len))
        log_progress(log, i, len(texts), 5000, "tokenizing")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"source_sha256": source_sha256, "ids": ids}),
        encoding="utf-8",
    )
    log.info("wrote token cache path=%s n=%s", cache_path, len(ids))
    return ids


def _token_cache_dir(data_dir: Path, embedder: Embedder) -> Path:
    return data_dir / "eval_tokens" / embedder.tokenizer.fingerprint()


def _index_dir(out_path: Path | None, name: str | None = None) -> Path | None:
    if out_path is None:
        return None
    stem = out_path.with_suffix("")
    if name:
        return Path(f"{stem}.{name}.index")
    return Path(f"{stem}.index")


def _rank_of(hits: list[dict], relevant: set[str]) -> int | None:
    for hit_rank, hit in enumerate(hits, start=1):
        if hit["id"] in relevant:
            return hit_rank
    return None


def _first_chunk_id(row: dict) -> str:
    article = row.get("article")
    if article:
        return f"{article}:0"
    relevant = row.get("relevant_ids") or []
    return str(relevant[0]) if relevant else ""


def _word_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def truncate_text(tokenizer, text: str, max_len: int) -> str:
    return tokenizer.decode(tokenizer.encode(text, max_len=max_len))


def load_or_bm25(data_dir: Path, chunks: list[dict], queries: list[dict], k: int = 10) -> dict:
    cache_path = data_dir / "bm25_wiki.json"
    key = {
        "chunks": file_sha256(data_dir / "test_chunks.jsonl"),
        "queries": file_sha256(data_dir / "wiki_eval.jsonl"),
        "k": k,
    }
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("key") == key and isinstance(payload.get("bm25"), dict):
            log.info("bm25 cache hit path=%s", cache_path)
            return payload["bm25"]
    log.info("bm25 scoring chunks=%s queries=%s", len(chunks), len(queries))
    result = bm25_wikipedia(chunks, queries, k=k)
    cache_path.write_text(json.dumps({"key": key, "bm25": result}), encoding="utf-8")
    log.info("wrote bm25 cache path=%s", cache_path)
    return result


def _bm25_index(docs: list[list[str]]) -> dict:
    log.info("bm25 index build docs=%s", len(docs))
    n_docs = max(len(docs), 1)
    avgdl = sum(len(doc) for doc in docs) / n_docs
    df: dict[str, int] = {}
    for doc in docs:
        for tok in set(doc):
            df[tok] = df.get(tok, 0) + 1
    inverted: dict[str, list[tuple[int, int]]] = {}
    for i, doc in enumerate(docs, start=1):
        tf: dict[str, int] = {}
        for tok in doc:
            tf[tok] = tf.get(tok, 0) + 1
        for tok, freq in tf.items():
            inverted.setdefault(tok, []).append((i - 1, freq))
        log_progress(log, i, len(docs), 10000, "bm25 index docs")
    log.info("bm25 index ready docs=%s terms=%s", len(docs), len(inverted))
    return {"docs": docs, "n_docs": n_docs, "avgdl": avgdl, "df": df, "inverted": inverted}


def _bm25_scores(index: dict, query: str) -> np.ndarray:
    docs = index["docs"]
    scores = np.zeros(len(docs), dtype=np.float32)
    k1 = 1.2
    b = 0.75
    for tok in _word_tokens(query):
        postings = index["inverted"].get(tok)
        if not postings:
            continue
        idf = _bm25_idf(index["n_docs"], index["df"].get(tok, 0))
        for idx, freq in postings:
            denom = freq + k1 * (1.0 - b + b * (len(docs[idx]) / max(index["avgdl"], 1e-6)))
            scores[idx] += idf * (freq * (k1 + 1.0) / denom)
    return scores


def _bm25_rank(index: dict, query: str, doc_ids: list[str], k: int) -> list[str]:
    scores = _bm25_scores(index, query)
    topk = min(k, len(doc_ids))
    if not topk:
        return []
    idx = np.argpartition(-scores, kth=topk - 1)[:topk]
    idx = idx[np.argsort(-scores[idx])]
    return [doc_ids[int(i)] for i in idx]


def _bm25_rank_documents(
    chunks: list[dict], scores: np.ndarray, k: int, pool_score: str | None = None
) -> list[str]:
    """Pool chunk BM25 scores per parent document id (max, or top-2 mean)."""
    grouped: dict[str, list[float]] = {}
    for i, chunk in enumerate(chunks):
        doc_id = str(chunk.get("article") or chunk["id"])
        grouped.setdefault(doc_id, []).append(float(scores[i]))
    pooled = {
        doc_id: aggregate_pool_score(doc_scores, pool_score)
        for doc_id, doc_scores in grouped.items()
    }
    return sorted(pooled, key=lambda doc_id: pooled[doc_id], reverse=True)[:k]


def beir_corpus_chunks(
    docs: list[dict],
    tokenizer,
    max_len: int,
    overlap: int | None = None,
) -> list[dict]:
    chunks: list[dict] = []
    for doc in docs:
        title = (doc.get("title") or "").strip()
        body = (doc.get("text") or "").strip()
        chunks.extend(
            chunks_for_document(
                str(doc["id"]),
                title,
                body,
                tokenizer,
                max_len=max_len,
                overlap=overlap,
            )
        )
    return chunks


def _hit_doc_ids(hits: list[dict]) -> list[str]:
    return [str(h.get("article") or h["id"]) for h in hits]


def bm25_wikipedia(chunks: list[dict], queries: list[dict], k: int = 10) -> dict:
    docs = [_word_tokens(chunk["text"]) for chunk in chunks]
    index = _bm25_index(docs)
    log.info("bm25 wiki score queries=%s", len(queries))
    any_ranks: dict[str, list[int | None]] = {"title": [], "lead": [], "rare": []}
    first_ranks: dict[str, list[int | None]] = {"title": [], "lead": [], "rare": []}
    chunk_ids = [chunk["id"] for chunk in chunks]
    for n, row in enumerate(queries, start=1):
        ranked = _bm25_rank(index, row["query"], chunk_ids, k)
        kind = row.get("kind") or "title"
        relevant = set(row["relevant_ids"])
        any_ranks.setdefault(kind, []).append(
            next((i for i, doc_id in enumerate(ranked, start=1) if doc_id in relevant), None)
        )
        first_id = _first_chunk_id(row)
        first_ranks.setdefault(kind, []).append(
            next((i for i, doc_id in enumerate(ranked, start=1) if doc_id == first_id), None)
        )
        log_progress(log, n, len(queries), 500, "bm25 wiki queries")
    return {
        "any_chunk": {
            kind: _recall_mrr(kind_ranks, k) for kind, kind_ranks in any_ranks.items() if kind_ranks
        },
        "first_chunk": {
            kind: _recall_mrr(kind_ranks, k)
            for kind, kind_ranks in first_ranks.items()
            if kind_ranks
        },
    }


def bm25_beir(
    docs: list[dict],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    tokenizer,
    max_len: int,
    k: int = 10,
    overlap: int | None = None,
    pool_score: str | None = None,
) -> dict:
    chunks = beir_corpus_chunks(docs, tokenizer, max_len=max_len, overlap=overlap)
    truncated_queries = [
        truncate_text(tokenizer, (row.get("text") or row.get("title") or "").strip(), max_len)
        for row in queries
    ]
    index = _bm25_index([_word_tokens(c["text"]) for c in chunks])
    recalls = []
    mrrs = []
    ndcgs = []
    for n, (row, query) in enumerate(zip(queries, truncated_queries, strict=True), start=1):
        qid = str(row["_id"])
        scores = _bm25_scores(index, query)
        ranked = _bm25_rank_documents(chunks, scores, k, pool_score=pool_score)
        relevant = {cid for cid, score in qrels[qid].items() if score > 0}
        hit_set = set(ranked) & relevant
        recalls.append(len(hit_set) / max(len(relevant), 1))
        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        ndcgs.append(_ndcg(ranked, qrels[qid], k))
        log_progress(log, n, len(queries), 50, "bm25 beir queries")
    n = max(len(queries), 1)
    return {
        f"recall@{k}": float(np.mean(recalls) if recalls else 0.0),
        f"mrr@{k}": float(np.mean(mrrs) if mrrs else 0.0),
        f"ndcg@{k}": float(np.mean(ndcgs) if ndcgs else 0.0),
        "n": n,
        "max_len": max_len,
        **chunk_settings(),
        "tokenizer": tokenizer.fingerprint(),
        "pool_score": pool_score or chunk_settings()["pool_score"],
    }


def load_or_bm25_beir(
    data_dir: Path | None,
    name: str,
    docs: list[dict],
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    tokenizer,
    max_len: int,
    k: int = 10,
    revision: str | None = None,
    qrels_revision: str | None = None,
) -> dict:
    chunks = beir_corpus_chunks(docs, tokenizer, max_len=max_len)
    truncated_queries = [
        truncate_text(tokenizer, (row.get("text") or row.get("title") or "").strip(), max_len)
        for row in queries
    ]
    key = {
        "dataset": name,
        "revision": revision,
        "qrels_revision": qrels_revision,
        "tokenizer": tokenizer.fingerprint(),
        "max_len": max_len,
        **chunk_settings(),
        "chunks": _texts_sha256([c["text"] for c in chunks]),
        "queries": _texts_sha256(truncated_queries),
        "k": k,
    }
    cache_path = None if data_dir is None else data_dir / f"bm25_beir_{name}.json"
    if cache_path is not None and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("key") == key and isinstance(payload.get("bm25"), dict):
            log.info("bm25 beir cache hit path=%s", cache_path)
            return payload["bm25"]
    log.info("bm25 beir scoring dataset=%s docs=%s queries=%s", name, len(docs), len(queries))
    result = bm25_beir(docs, queries, qrels, tokenizer, max_len, k=k)
    if cache_path is not None:
        cache_path.write_text(json.dumps({"key": key, "bm25": result}), encoding="utf-8")
        log.info("wrote bm25 beir cache path=%s", cache_path)
    return result


def _bm25_idf(n_docs: int, df: int) -> float:
    return float(np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))


def eval_wikipedia(
    embedder: Embedder,
    data_dir: Path,
    k: int = 10,
    index_dtype: str = "float32",
    article_pool: bool = False,
    pool_score: str | None = None,
    sparse_weight: float = 0.0,
    binary_rescore: bool = False,
    dim: int | None = None,
) -> tuple[dict, Index]:
    chunks_path = data_dir / "test_chunks.jsonl"
    queries_path = data_dir / "wiki_eval.jsonl"
    chunks = read_jsonl(chunks_path)
    queries = read_jsonl(queries_path)
    if not chunks or not queries:
        log.warning("empty wikipedia eval files in %s", data_dir)
        return {"error": "empty wikipedia eval files"}, Index(
            np.zeros((0, embedder.dim), dtype=np.float32), [], {}
        )
    log.info("wikipedia eval chunks=%s queries=%s", len(chunks), len(queries))
    cache_dir = _token_cache_dir(data_dir, embedder)
    chunk_ids = load_or_tokenize(
        embedder,
        [c["text"] for c in chunks],
        cache_dir / "wiki_chunks.json",
        file_sha256(chunks_path),
    )
    query_ids = load_or_tokenize(
        embedder,
        [row["query"] for row in queries],
        cache_dir / "wiki_queries.json",
        file_sha256(queries_path),
    )
    index = Index.build(
        embedder,
        chunks,
        ids=chunk_ids,
        index_dtype=index_dtype,
        article_pool=article_pool,
        pool_score=pool_score or chunk_settings()["pool_score"],
        sparse_weight=sparse_weight,
        binary_rescore=binary_rescore,
        dim=dim,
    )
    ranks: dict[str, list[int | None]] = {"title": [], "lead": [], "rare": []}
    pool_ranks: dict[str, list[int | None]] = {"title": [], "lead": [], "rare": []}
    first_ranks: dict[str, list[int | None]] = {"title": [], "lead": [], "rare": []}
    rare_slices: dict[str, list[int | None]] = {"chunk0": [], "later": [], "absent": []}
    chunks_by_article: dict[str, list[dict]] = {}
    for chunk in chunks:
        chunks_by_article.setdefault(str(chunk.get("article") or chunk["id"]), []).append(chunk)
    log.info("wikipedia encode queries n=%s", len(query_ids))
    qvecs, qspars = embedder.encode_ids_sparse(query_ids, batch_size=128, role="query")
    qvecs = prefix_normalize(qvecs, index.dim)
    log.info("wikipedia search queries n=%s", len(queries))
    for n, row in enumerate(queries, start=1):
        sparse = qspars[n - 1] if sparse_weight else None
        hits = index.search(qvecs[n - 1], k=k, query_sparse=sparse, article_pool=False)
        pool_hits = index.search(qvecs[n - 1], k=k, query_sparse=sparse, article_pool=True)
        relevant = set(row["relevant_ids"])
        kind = row.get("kind") or "title"
        ranks.setdefault(kind, []).append(_rank_of(hits, relevant))
        pool_ranks.setdefault(kind, []).append(_rank_of(pool_hits, relevant))
        first_ranks.setdefault(kind, []).append(_rank_of(hits, {_first_chunk_id(row)}))
        if kind == "rare":
            article_chunks = chunks_by_article.get(str(row.get("article") or ""), [])
            token = row["query"].lower()
            if article_chunks and token in article_chunks[0]["text"].lower():
                rare_slices["chunk0"].append(_rank_of(hits, relevant))
            elif any(token in chunk["text"].lower() for chunk in article_chunks[1:]):
                rare_slices["later"].append(_rank_of(hits, relevant))
            else:
                rare_slices["absent"].append(_rank_of(hits, relevant))
        log_progress(log, n, len(queries), 100, "wikipedia queries")
    out = {kind: _recall_mrr(kind_ranks, k) for kind, kind_ranks in ranks.items() if kind_ranks}
    out["article_pool"] = {
        kind: _recall_mrr(kind_ranks, k) for kind, kind_ranks in pool_ranks.items() if kind_ranks
    }
    out["first_chunk"] = {
        kind: _recall_mrr(kind_ranks, k) for kind, kind_ranks in first_ranks.items() if kind_ranks
    }
    out["rare_slices"] = {
        name: _recall_mrr(kind_ranks, k) for name, kind_ranks in rare_slices.items() if kind_ranks
    }
    if dim is None:
        out["bm25"] = load_or_bm25(data_dir, chunks, queries, k=k)
    out["index_bytes"] = int(index.nbytes)
    log.info("wikipedia eval %s", out)
    return out, index


def eval_beir(
    embedder: Embedder,
    name: str,
    k: int = 10,
    data_dir: Path | None = None,
    index_dtype: str = "float32",
    article_pool: bool = False,
    pool_score: str | None = None,
    sparse_weight: float = 0.0,
    binary_rescore: bool = False,
    dim: int | None = None,
    max_queries: int | None = None,
    max_queries_seed: int = 42,
) -> tuple[dict, Index]:
    spec = BEIR_DATASETS.get(name)
    corpus_id = spec["corpus"] if spec else f"BeIR/{name}"
    revision = spec["revision"] if spec else None
    qrels_id = spec["qrels"] if spec else f"BeIR/{name}-qrels"
    qrels_revision = spec["qrels_revision"] if spec else None
    log.info("loading BEIR dataset %s revision=%s", name, revision)
    corpus_kwargs = {"path": corpus_id, "name": "corpus"}
    query_kwargs = {"path": corpus_id, "name": "queries"}
    qrels_kwargs = {"path": qrels_id, "split": "test"}
    if revision:
        corpus_kwargs["revision"] = revision
        query_kwargs["revision"] = revision
    if qrels_revision:
        qrels_kwargs["revision"] = qrels_revision
    corpus = load_dataset(**corpus_kwargs)
    if "corpus" in corpus:
        corpus = corpus["corpus"]
    else:
        corpus = corpus[list(corpus.keys())[0]]
    queries = load_dataset(**query_kwargs)
    if "queries" in queries:
        queries = queries["queries"]
    else:
        queries = queries[list(queries.keys())[0]]
    qrels_ds = load_dataset(**qrels_kwargs)
    docs = []
    for row in corpus:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        docs.append({"id": str(row["_id"]), "title": title, "text": text})
    qrels: dict[str, dict[str, int]] = {}
    for row in qrels_ds:
        qid = str(row["query-id"] if "query-id" in row else row.get("query_id"))
        cid = str(row["corpus-id"] if "corpus-id" in row else row.get("corpus_id"))
        qrels.setdefault(qid, {})[cid] = int(row["score"])
    query_rows = [q for q in queries if str(q["_id"]) in qrels]
    if max_queries is not None and len(query_rows) > max_queries:
        rng = random.Random(max_queries_seed + hash(name) % 10000)
        query_rows = list(query_rows)
        rng.shuffle(query_rows)
        query_rows = query_rows[:max_queries]
    chunks = beir_corpus_chunks(
        docs,
        embedder.tokenizer,
        max_len=embedder.max_len,
    )
    log.info(
        "BEIR %s docs=%s chunks=%s queries=%s",
        name,
        len(docs),
        len(chunks),
        len(query_rows),
    )
    chunk_texts = [c["text"] for c in chunks]
    qtexts = [(q.get("text") or q.get("title") or "").strip() for q in query_rows]
    chunks_key = json.dumps(
        [{"id": c["id"], "article": c.get("article"), "text": c["text"]} for c in chunks],
        ensure_ascii=False,
        sort_keys=True,
    )
    chunks_sha = hashlib.sha256(chunks_key.encode("utf-8")).hexdigest()
    if data_dir is not None:
        cache_dir = _token_cache_dir(data_dir, embedder)
        chunk_ids = load_or_tokenize(
            embedder,
            chunk_texts,
            cache_dir / f"beir_{name}_chunks.json",
            chunks_sha,
        )
        query_ids = load_or_tokenize(
            embedder,
            qtexts,
            cache_dir / f"beir_{name}_queries.json",
            _texts_sha256(qtexts),
        )
        index = Index.build(
            embedder,
            chunks,
            ids=chunk_ids,
            index_dtype=index_dtype,
            article_pool=True,
            pool_score=pool_score or chunk_settings()["pool_score"],
            sparse_weight=sparse_weight,
            binary_rescore=binary_rescore,
            dim=dim,
        )
        log.info("BEIR %s encode queries n=%s", name, len(query_ids))
        qvecs, qspars = embedder.encode_ids_sparse(query_ids, batch_size=128, role="query")
    else:
        index = Index.build(
            embedder,
            chunks,
            index_dtype=index_dtype,
            article_pool=True,
            pool_score=pool_score or chunk_settings()["pool_score"],
            sparse_weight=sparse_weight,
            binary_rescore=binary_rescore,
            dim=dim,
        )
        qids = [embedder.tokenizer.encode(t, max_len=embedder.max_len) for t in qtexts]
        log.info("BEIR %s encode queries n=%s", name, len(qids))
        qvecs, qspars = embedder.encode_ids_sparse(qids, batch_size=128, role="query")
    qvecs = prefix_normalize(qvecs, index.dim)
    log.info("BEIR %s search queries n=%s", name, len(query_rows))
    ndcgs = []
    recalls = []
    mrrs = []
    for i, q in enumerate(query_rows, start=1):
        qid = str(q["_id"])
        sparse = qspars[i - 1] if sparse_weight else None
        hits = index.search(qvecs[i - 1], k=k, query_sparse=sparse, article_pool=True)
        relevant = {cid for cid, score in qrels[qid].items() if score > 0}
        ranked = _hit_doc_ids(hits)
        hit_set = set(ranked) & relevant
        recalls.append(len(hit_set) / max(len(relevant), 1))
        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        ndcgs.append(_ndcg(ranked, qrels[qid], k))
        log_progress(log, i, len(query_rows), 50, f"BEIR {name} queries")
    n = max(len(query_rows), 1)
    result = {
        "dataset": name,
        "n_queries": len(query_rows),
        f"recall@{k}": float(np.mean(recalls) if recalls else 0.0),
        f"mrr@{k}": float(np.mean(mrrs) if mrrs else 0.0),
        f"ndcg@{k}": float(np.mean(ndcgs) if ndcgs else 0.0),
        "n": n,
        "index_bytes": int(index.nbytes),
    }
    if dim is None:
        result["bm25"] = load_or_bm25_beir(
            data_dir,
            name,
            docs,
            query_rows,
            qrels,
            embedder.tokenizer,
            embedder.max_len,
            k=k,
            revision=revision,
            qrels_revision=qrels_revision,
        )
    log.info("BEIR %s %s", name, result)
    return result, index


def _ndcg(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(ranked[:k], start=1):
        gain = rel.get(doc_id, 0)
        dcg += (2**gain - 1) / np.log2(i + 1)
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = 0.0
    for i, gain in enumerate(ideal, start=1):
        idcg += (2**gain - 1) / np.log2(i + 1)
    return float(dcg / idcg) if idcg > 0 else 0.0


def eval_latency(embedder: Embedder, texts: list[str], warmup: int = 3) -> dict:
    if embedder.device != "cpu":
        raise ValueError("latency eval must run on CPU")
    for text in texts[:warmup]:
        embedder.encode([text])
    times = []
    for text in texts:
        t0 = time.perf_counter()
        embedder.encode([text])
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return {
        "n": len(times),
        "p50_ms": float(np.percentile(arr, 50)) if len(arr) else 0.0,
        "p95_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
    }


def eval_search_latency(
    embedder: Embedder, index: Index, texts: list[str], k: int = 10, warmup: int = 3
) -> dict:
    if embedder.device != "cpu":
        raise ValueError("latency eval must run on CPU")
    for text in texts[:warmup]:
        index.search_text(embedder, text, k=k)
    times = []
    for text in texts:
        t0 = time.perf_counter()
        index.search_text(embedder, text, k=k)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return {
        "n": len(times),
        "search_p50_ms": float(np.percentile(arr, 50)) if len(arr) else 0.0,
        "search_p95_ms": float(np.percentile(arr, 95)) if len(arr) else 0.0,
    }


def artifact_bytes(ckpt: Path) -> dict[str, int]:
    names = ("weights.pt", "ternary.pt", "embeddings_int8.pt", "tokenizer.json", "config.json")
    out = {}
    for name in names:
        path = Path(ckpt) / name
        out[name] = path.stat().st_size if path.exists() else 0
    out["total"] = sum(v for k, v in out.items() if k != "total")
    packed = out["ternary.pt"] + out["embeddings_int8.pt"]
    weights = packed if packed else out["weights.pt"]
    out["ship_bytes"] = weights + out["tokenizer.json"] + out["config.json"]
    return out


def apply_manifest_chunking(data_dir: Path) -> None:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configure_chunking(
        policy=manifest.get("chunk_policy"),
        window_radius=manifest.get("window_radius"),
        overlap=manifest.get("chunk_overlap"),
    )


def eval_harness_metadata(data_dir: Path, max_len: int) -> dict:
    """Snapshot identity for cross-run comparability (see PHASES.md)."""
    manifest_path = data_dir / "manifest.json"
    harness: dict = {
        "data_dir": str(data_dir),
        "max_len": max_len,
        **chunk_settings(),
        "beir_index": f"{chunk_settings()['chunk_policy']}_chunks",
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        harness["max_articles"] = manifest.get("max_articles")
        harness["chunk_policy"] = manifest.get("chunk_policy") or harness["chunk_policy"]
        harness["chunk_overlap"] = manifest.get("chunk_overlap") or harness["chunk_overlap"]
        if manifest.get("window_radius") is not None:
            harness["window_radius"] = manifest.get("window_radius")
        harness["beir_index"] = f"{harness['chunk_policy']}_chunks"
        counts = manifest.get("counts") or {}
        harness["train_pairs"] = counts.get("train_pairs")
        files = manifest.get("files") or {}
        for key in ("test_chunks", "wiki_eval", "tokenizer"):
            if key in files:
                harness[f"{key}_sha256"] = files[key].get("sha256")
    return harness


def run_eval(
    ckpt: Path,
    data_dir: Path,
    beir: list[str] | None = None,
    out_path: Path | None = None,
    device: str | None = None,
    index_dtype: str = "float32",
    article_pool: bool = False,
    pool_score: str | None = None,
    sparse_weight: float = 0.0,
    binary_rescore: bool = False,
    dims: list[int] | None = None,
    chunk_policy: str | None = None,
    window_radius: int | None = None,
) -> dict:
    ensure_logging()
    if chunk_policy is None and window_radius is None:
        apply_manifest_chunking(data_dir)
    else:
        configure_chunking(policy=chunk_policy, window_radius=window_radius)
    if device is None:
        meta_path = Path(ckpt) / "config.json"
        ternary = False
        if meta_path.exists():
            ternary = bool(
                json.loads(meta_path.read_text(encoding="utf-8")).get("config", {}).get("ternary")
            )
        encode_device = "cpu" if ternary else default_eval_device()
    else:
        encode_device = device
    log.info(
        "eval start ckpt=%s data=%s beir=%s device=%s index_dtype=%s "
        "article_pool=%s sparse_weight=%s binary_rescore=%s dims=%s out=%s",
        ckpt,
        data_dir,
        beir,
        encode_device,
        index_dtype,
        article_pool,
        sparse_weight,
        binary_rescore,
        dims,
        out_path,
    )
    embedder = Embedder.load(ckpt, device=encode_device)
    report: dict = {
        "model_id": embedder.model_id,
        "ckpt": str(ckpt),
        "encode_device": encode_device,
        "harness": eval_harness_metadata(data_dir, embedder.max_len),
    }
    index_kwargs = {
        "index_dtype": index_dtype,
        "article_pool": article_pool,
        "pool_score": pool_score,
        "sparse_weight": sparse_weight,
        "binary_rescore": binary_rescore,
    }
    if (data_dir / "wiki_eval.jsonl").exists():
        wiki, index = eval_wikipedia(embedder, data_dir, **index_kwargs)
        report["wikipedia"] = wiki
        index_path = _index_dir(out_path)
        if index_path is not None and "error" not in wiki:
            index.save(index_path)
            report["wikipedia"]["index_path"] = str(index_path)
        if dims:
            report["wikipedia_dims"] = {}
            for dim in dims:
                dim_wiki, _ = eval_wikipedia(embedder, data_dir, dim=dim, **index_kwargs)
                report["wikipedia_dims"][str(dim)] = dim_wiki
    sample = []
    if (data_dir / "pairs_val.jsonl").exists():
        sample = [r["query"] for r in read_jsonl(data_dir / "pairs_val.jsonl")[:64]]
    if sample:
        log.info("latency eval n=%s", len(sample))
        cpu_embedder = (
            embedder if encode_device == "cpu" else Embedder.load(ckpt, device="cpu")
        )
        report["latency"] = eval_latency(cpu_embedder, sample)
        wiki_index = report.get("wikipedia", {}).get("index_path")
        if wiki_index:
            cpu_index = Index.load(wiki_index)
            report["latency"].update(eval_search_latency(cpu_embedder, cpu_index, sample))
        elif "wikipedia" in report and "error" not in report["wikipedia"]:
            cpu_index = Index.build(cpu_embedder, read_jsonl(data_dir / "test_chunks.jsonl"))
            report["latency"].update(eval_search_latency(cpu_embedder, cpu_index, sample))
        log.info("latency %s", report["latency"])
    report["model_bytes"] = artifact_bytes(ckpt)
    if beir:
        report["beir"] = {}
        for name in beir:
            result, index = eval_beir(embedder, name, data_dir=data_dir, **index_kwargs)
            index_path = _index_dir(out_path, name)
            if index_path is not None:
                index.save(index_path)
                result["index_path"] = str(index_path)
            report["beir"][name] = result
            if dims:
                report.setdefault("beir_dims", {}).setdefault(name, {})
                for dim in dims:
                    dim_result, _ = eval_beir(
                        embedder, name, data_dir=data_dir, dim=dim, **index_kwargs
                    )
                    report["beir_dims"][name][str(dim)] = dim_result
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("wrote eval report %s", out_path)
    log.info("eval done model_id=%s", embedder.model_id)
    return report


def run_untrained_eval(
    data_dir: Path,
    out_dir: Path,
    beir: list[str] | None = None,
    out_path: Path | None = None,
    sphere: bool = True,
    seed: int = 42,
    device: str | None = None,
    index_dtype: str = "float32",
    article_pool: bool = False,
    pool_score: str | None = None,
    sparse_weight: float = 0.0,
    binary_rescore: bool = False,
    dims: list[int] | None = None,
    chunk_policy: str | None = None,
    window_radius: int | None = None,
) -> dict:
    ckpt = save_untrained(data_dir, out_dir, sphere=sphere, seed=seed)
    return run_eval(
        ckpt,
        data_dir,
        beir=beir,
        out_path=out_path,
        device=device,
        index_dtype=index_dtype,
        article_pool=article_pool,
        pool_score=pool_score,
        sparse_weight=sparse_weight,
        binary_rescore=binary_rescore,
        dims=dims,
        chunk_policy=chunk_policy,
        window_radius=window_radius,
    )
