from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset

from mini_embed.chunking import (
    chunk_note_texts,
    chunk_passage_texts,
    chunk_settings,
    compose_note_text,
    first_sentence,
)
from mini_embed.config import MAX_LEN, VOCAB_SIZE
from mini_embed.log import ensure_logging, get_logger, log_progress
from mini_embed.tokenizer import ByteBPE, train_bpe

log = get_logger("data")

DATA_DIR = Path("data")

# First-run caps. Wikipedia train pairs are capped after the article split.
PAIR_CAPS = {
    "wikipedia": 200_000,
    "msmarco": 200_000,
    "nq": 100_000,
    "gooaq": 200_000,
    "nli": 150_000,
    "stackexchange": 100_000,
    "quora": 100_000,
}

# ROADMAP §Scale — ~4M pairs, 256-token chunks (prod retrain after lock).
SCALE_PAIR_CAPS = {
    "wikipedia": 1_000_000,
    "msmarco": 500_000,
    "nq": 100_000,
    "gooaq": 2_000_000,
    "nli": 500_000,
    "stackexchange": 500_000,
    "quora": 200_000,
}

DATASETS = {
    "wikipedia": {
        "id": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    },
    "msmarco": {
        "id": "microsoft/ms_marco",
        "config": "v1.1",
        "split": "train",
        "revision": "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a",
    },
    "nq": {
        "id": "sentence-transformers/natural-questions",
        "config": None,
        "split": "train",
        "revision": "f9e894e1081e206e577b4eaa9ee6de2b06ae6f17",
    },
    "gooaq": {
        "id": "sentence-transformers/gooaq",
        "config": None,
        "split": "train",
        "revision": "b089f728748a068b7bc5234e5bcf5b25e3c8279c",
    },
    "nli": {
        "id": "sentence-transformers/all-nli",
        "config": "pair",
        "split": "train",
        "revision": "d482672c8e74ce18da116f430137434ba2e52fab",
    },
    "stackexchange": {
        "id": "sentence-transformers/stackexchange-duplicates",
        "config": None,
        "split": "train",
        "revision": "1c9657aec12d9e101667bb9593efcc623c4a68ff",
    },
    "quora": {
        "id": "sentence-transformers/quora-duplicates",
        "config": "pair",
        "split": "train",
        "revision": "41f699770310302022a4dd75d4cf903bfef9ea46",
    },
}

BEIR_DATASETS = {
    "scifact": {
        "corpus": "BeIR/scifact",
        "revision": "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "qrels": "BeIR/scifact-qrels",
        "qrels_revision": "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    },
    "nfcorpus": {
        "corpus": "BeIR/nfcorpus",
        "revision": "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "qrels": "BeIR/nfcorpus-qrels",
        "qrels_revision": "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
    },
    "fiqa": {
        "corpus": "BeIR/fiqa",
        "revision": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
        "qrels": "BeIR/fiqa-qrels",
        "qrels_revision": "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
    },
}

WIKI_SAMPLE_RULE = "first N non-stub articles in streaming order of the pinned Wikipedia split"
STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "in",
    "on",
    "to",
    "for",
    "by",
    "with",
    "from",
    "at",
    "as",
}
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def article_split(article_id: str) -> str:
    digest = hashlib.sha1(article_id.encode()).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "val"
    return "test"


def chunks_by_article(chunks: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for chunk in chunks:
        out.setdefault(str(chunk.get("article") or chunk["id"]), []).append(chunk)
    return out


def expand_chunked_positives(
    rows: list[dict], tokenizer: ByteBPE, max_len: int
) -> list[dict]:
    """One pair per passage chunk from the shared chunker (same rules as serving)."""
    expanded: list[dict] = []
    for row in rows:
        positive = (row.get("positive") or "").strip()
        if not positive:
            expanded.append(row)
            continue
        pieces = chunk_passage_texts(positive, tokenizer, max_len=max_len)
        if not pieces:
            expanded.append(row)
            continue
        if len(pieces) == 1:
            expanded.append({**row, "positive": pieces[0]})
            continue
        for piece in pieces:
            expanded.append({**row, "positive": piece})
    return expanded


def title_tokens(title: str) -> list[str]:
    return [
        tok for tok in TOKEN_RE.findall(title) if len(tok) >= 4 and tok.lower() not in STOPWORDS
    ]


def _load(name: str, config: str | None = None, split: str | None = None):
    spec = DATASETS[name]
    kwargs = {
        "path": spec["id"],
        "split": split or spec["split"],
        "streaming": True,
        "revision": spec["revision"],
    }
    cfg = spec["config"] if config is None else config
    if cfg:
        kwargs["name"] = cfg
    return load_dataset(**kwargs)


_WIKI_TOKENIZER: ByteBPE | None = None
_WIKI_MAX_LEN = MAX_LEN
_WIKI_CHUNK_POLICY: str | None = None
_WIKI_WINDOW_RADIUS: int | None = None
_WIKI_OVERLAP: int | None = None


def _init_wiki_worker(
    merges: list[tuple[int, int]],
    vocab_size: int,
    max_len: int = MAX_LEN,
    policy: str | None = None,
    window_radius: int | None = None,
    overlap: int | None = None,
) -> None:
    global _WIKI_TOKENIZER, _WIKI_MAX_LEN, _WIKI_CHUNK_POLICY, _WIKI_WINDOW_RADIUS, _WIKI_OVERLAP
    _WIKI_TOKENIZER = ByteBPE(merges, vocab_size=vocab_size)
    _WIKI_MAX_LEN = max_len
    _WIKI_CHUNK_POLICY = policy
    _WIKI_WINDOW_RADIUS = window_radius
    _WIKI_OVERLAP = overlap


def _article_pairs_and_chunks(
    tokenizer: ByteBPE, row: dict, max_len: int = MAX_LEN
) -> tuple[str, list[dict], list[dict]] | None:
    title = (row.get("title") or "").strip()
    text = (row.get("text") or "").strip()
    if len(text) < 200 or not title:
        return None
    article_id = str(row.get("id") or title)
    split = article_split(article_id)
    chunk_texts = chunk_note_texts(title, text, tokenizer, max_len=max_len)
    if not chunk_texts:
        return None
    lead = chunk_texts[0]
    pairs = [
        {
            "query": title,
            "positive": lead,
            "source": "wikipedia-title",
            "article": article_id,
        }
    ]
    lead_query = first_sentence(text)
    if lead_query:
        pairs.append(
            {
                "query": lead_query,
                "positive": lead,
                "source": "wikipedia-lead",
                "article": article_id,
            }
        )
    chunks: list[dict] = []
    for i, chunk_text in enumerate(chunk_texts):
        chunks.append(
            {
                "id": f"{article_id}:{i}",
                "article": article_id,
                "title": title,
                "text": chunk_text,
            }
        )
    for i in range(1, len(chunk_texts)):
        tail = chunk_texts[i]
        pairs.append(
            {
                "query": title,
                "positive": tail,
                "source": "wikipedia-tail",
                "article": article_id,
            }
        )
        snippet = first_sentence(tail)
        if snippet and snippet.lower() != title.lower():
            pairs.append(
                {
                    "query": snippet,
                    "positive": tail,
                    "source": "wikipedia-tail",
                    "article": article_id,
                }
            )
    return split, pairs, chunks


def _wiki_worker_article(row: dict) -> tuple[str, list[dict], list[dict]] | None:
    if _WIKI_TOKENIZER is None:
        raise RuntimeError("wikipedia worker tokenizer is not initialized")
    from mini_embed.chunking import configure_chunking

    configure_chunking(
        policy=_WIKI_CHUNK_POLICY, window_radius=_WIKI_WINDOW_RADIUS, overlap=_WIKI_OVERLAP
    )
    return _article_pairs_and_chunks(_WIKI_TOKENIZER, row, max_len=_WIKI_MAX_LEN)


def wikipedia_pairs_and_chunks(
    tokenizer: ByteBPE,
    max_articles: int,
    max_len: int = MAX_LEN,
    articles: Iterable[dict] | None = None,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    log.info("wikipedia chunks max_articles=%s cached=%s", max_articles, articles is not None)
    row_iter: Iterable[dict] = articles if articles is not None else _load("wikipedia")
    rows: list[dict] = []
    for row in row_iter:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 200 or not title:
            continue
        rows.append({"title": title, "text": text, "id": str(row.get("id") or title)})
        if len(rows) >= max_articles:
            break

    pairs: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    chunks: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    workers = min(os.cpu_count() or 1, 16)
    use_pool = workers > 1 and len(rows) >= 64
    if use_pool:
        log.info("wikipedia encode workers=%s articles=%s", workers, len(rows))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_wiki_worker,
            initargs=(
                tokenizer.merges,
                tokenizer.vocab_size,
                max_len,
                chunk_settings()["chunk_policy"],
                chunk_settings()["window_radius"],
                chunk_settings()["chunk_overlap"],
            ),
        ) as pool:
            records = pool.map(_wiki_worker_article, rows, chunksize=32)
            done = 0
            for record in records:
                done += 1
                log_progress(log, done, len(rows), 1000, "wikipedia articles")
                if record is None:
                    continue
                split, article_pairs, article_chunks = record
                pairs[split].extend(article_pairs)
                chunks[split].extend(article_chunks)
    else:
        for n, row in enumerate(rows, start=1):
            record = _article_pairs_and_chunks(tokenizer, row, max_len=max_len)
            log_progress(log, n, max_articles, 1000, "wikipedia articles")
            if record is None:
                continue
            split, article_pairs, article_chunks = record
            pairs[split].extend(article_pairs)
            chunks[split].extend(article_chunks)
    n = len(rows)
    log.info(
        "wikipedia done articles=%s pairs=%s/%s/%s chunks=%s/%s/%s",
        n,
        len(pairs["train"]),
        len(pairs["val"]),
        len(pairs["test"]),
        len(chunks["train"]),
        len(chunks["val"]),
        len(chunks["test"]),
    )
    return pairs, chunks


def _take_pairs(rows: Iterator[dict], cap: int, source: str) -> list[dict]:
    out = []
    for row in rows:
        query = (row.get("query") or "").strip()
        positive = (row.get("positive") or "").strip()
        if query and positive:
            out.append({"query": query, "positive": positive, "source": source})
        if len(out) >= cap:
            break
    return out


def load_supervised_pairs(caps: dict[str, int] | None = None) -> list[dict]:
    caps = caps or PAIR_CAPS
    pairs: list[dict] = []
    sources = (
        ("msmarco", _msmarco_pairs, caps["msmarco"]),
        ("nq", _nq_pairs, caps["nq"]),
        ("gooaq", _gooaq_pairs, caps["gooaq"]),
        ("nli", _nli_pairs, caps["nli"]),
        ("stackexchange", _stackexchange_pairs, caps["stackexchange"]),
        ("quora", _quora_pairs, caps["quora"]),
    )
    for name, loader, cap in sources:
        log.info("loading supervised source=%s cap=%s", name, cap)
        taken = _take_pairs(loader(), cap, name)
        log.info("loaded supervised source=%s pairs=%s", name, len(taken))
        pairs.extend(taken)
    log.info("supervised pairs total=%s", len(pairs))
    return pairs


def _msmarco_pairs() -> Iterator[dict]:
    # Human-labeled MS MARCO selected passages, not teacher-mined triplets.
    ds = _load("msmarco")
    for row in ds:
        query = (row.get("query") or "").strip()
        passages = row.get("passages") or {}
        texts = passages.get("passage_text") or []
        selected = passages.get("is_selected") or []
        positives = [t for t, flag in zip(texts, selected, strict=True) if flag and t]
        if query and positives:
            yield {"query": query, "positive": positives[0]}


def _nq_pairs() -> Iterator[dict]:
    ds = _load("nq")
    for row in ds:
        yield {"query": row.get("query") or "", "positive": row.get("answer") or ""}


def _gooaq_pairs() -> Iterator[dict]:
    ds = _load("gooaq")
    for row in ds:
        answer = row.get("answer") or ""
        if isinstance(answer, list):
            answer = " ".join(str(x) for x in answer)
        yield {"query": row.get("question") or "", "positive": str(answer)}


def _nli_pairs() -> Iterator[dict]:
    ds = _load("nli")
    for row in ds:
        yield {"query": row.get("anchor") or "", "positive": row.get("positive") or ""}


def _stackexchange_pairs() -> Iterator[dict]:
    for subset, left, right in (
        ("title-title-pair", "title1", "title2"),
        ("post-post-pair", "post1", "post2"),
    ):
        ds = _load("stackexchange", config=subset)
        for row in ds:
            yield {"query": row.get(left) or "", "positive": row.get(right) or ""}


def _quora_pairs() -> Iterator[dict]:
    ds = _load("quora")
    for row in ds:
        yield {"query": row.get("anchor") or "", "positive": row.get("positive") or ""}


def cap_pairs(rows: list[dict], cap: int, rng: random.Random) -> list[dict]:
    if cap <= 0 or len(rows) <= cap:
        return list(rows)
    picked = list(rows)
    rng.shuffle(picked)
    return picked[:cap]


def cap_wiki_articles(rows: list[dict], cap: int, rng: random.Random) -> list[dict]:
    if cap <= 0 or len(rows) <= cap:
        return list(rows)
    by_article: dict[str, list[dict]] = {}
    order: list[str] = []
    for i, row in enumerate(rows):
        article = str(row.get("article") or f"row-{i}")
        if article not in by_article:
            by_article[article] = []
            order.append(article)
        by_article[article].append(row)
    rng.shuffle(order)
    out: list[dict] = []
    for article in order:
        group = by_article[article]
        if out and len(out) + len(group) > cap:
            continue
        out.extend(group)
        if len(out) >= cap:
            break
    return out


def split_supervised(rows: list[dict], rng: random.Random, val_frac: float = 0.05):
    by_source: dict[str, list[dict]] = {}
    for row in rows:
        by_source.setdefault(row.get("source") or "unknown", []).append(row)
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for source in sorted(by_source):
        group = list(by_source[source])
        rng.shuffle(group)
        n_val = max(1, int(len(group) * val_frac)) if group else 0
        n_val = min(n_val, max(len(group) - 1, 0))
        val_rows.extend(group[:n_val])
        train_rows.extend(group[n_val:])
    return train_rows, val_rows


def source_counts(rows: list[dict]) -> dict[str, int]:
    counts: Counter[str] = Counter(row.get("source") or "unknown" for row in rows)
    return dict(sorted(counts.items()))


def title_token_counts(pairs: list[dict]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for pair in pairs:
        if pair.get("source") != "wikipedia-title":
            continue
        for tok in title_tokens(pair["query"]):
            counts[tok.lower()] += 1
    return dict(counts)


def wiki_eval_rows(
    chunks: list[dict],
    pairs: list[dict],
    token_counts: dict[str, int] | None = None,
    rare_max: int = 2,
) -> list[dict]:
    by_article: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_article.setdefault(chunk["article"], []).append(chunk)
    token_counts = token_counts or {}
    rows = []
    title_pairs = [p for p in pairs if p.get("source") == "wikipedia-title"]
    lead_pairs = {
        p.get("article"): p
        for p in pairs
        if p.get("source") == "wikipedia-lead" and p.get("article")
    }
    for pair in title_pairs:
        article = pair.get("article")
        if not article or article not in by_article:
            continue
        relevant = [c["id"] for c in by_article[article]]
        rows.append(
            {
                "query": pair["query"],
                "article": article,
                "relevant_ids": relevant,
                "kind": "title",
            }
        )
        lead = lead_pairs.get(article)
        if lead:
            rows.append(
                {
                    "query": lead["query"],
                    "article": article,
                    "relevant_ids": relevant,
                    "kind": "lead",
                }
            )
        rare = None
        for tok in title_tokens(pair["query"]):
            if token_counts.get(tok.lower(), 0) <= rare_max:
                rare = tok
                break
        if rare:
            rows.append(
                {
                    "query": rare,
                    "article": article,
                    "relevant_ids": relevant,
                    "kind": "rare",
                }
            )
    return rows


def rare_token_for_title(title: str, token_counts: dict[str, int], rare_max: int = 2) -> str | None:
    for tok in title_tokens(title):
        if token_counts.get(tok.lower(), 0) <= rare_max:
            return tok
    return None


def rare_train_pairs(
    pairs: list[dict],
    token_counts: dict[str, int],
    article_chunks: dict[str, list[dict]] | None = None,
    rare_max: int = 2,
) -> list[dict]:
    rows = []
    for pair in pairs:
        if pair.get("source") != "wikipedia-title":
            continue
        article = pair.get("article")
        rare = rare_token_for_title(pair.get("query") or "", token_counts, rare_max=rare_max)
        if not rare or not article:
            continue
        positive = pair.get("positive")
        token = rare.lower()
        if article_chunks:
            for chunk in article_chunks.get(str(article), []):
                if token in chunk["text"].lower():
                    positive = chunk["text"]
                    break
        if not positive:
            continue
        rows.append(
            {
                "query": rare,
                "positive": positive,
                "source": "wikipedia-rare",
                "article": article,
            }
        )
    return rows


def backfill_train_chunks(
    data_dir: Path,
    max_articles: int | None = None,
    max_len: int | None = None,
) -> dict:
    """Write train_chunks.jsonl for an existing data dir (tokenizer + manifest unchanged)."""
    ensure_logging()
    tok_path = data_dir / "tokenizer.json"
    manifest_path = data_dir / "manifest.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing {tok_path}")
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        max_articles = int(max_articles or manifest.get("max_articles") or 100_000)
        max_len = int(max_len or manifest.get("max_len") or MAX_LEN)
    else:
        max_articles = int(max_articles or 100_000)
        max_len = int(max_len or MAX_LEN)
    tokenizer = ByteBPE.load(tok_path)
    wiki = _load("wikipedia")
    cached: list[dict] = []
    for row in wiki:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 200 or not title:
            continue
        cached.append({"title": title, "text": text, "id": str(row.get("id") or title)})
        if len(cached) >= max_articles:
            break
    _pairs, wiki_chunks = wikipedia_pairs_and_chunks(
        tokenizer, max_articles=max_articles, max_len=max_len, articles=cached
    )
    out_path = data_dir / "train_chunks.jsonl"
    n = _write_jsonl(out_path, wiki_chunks["train"])
    stats = {"train_chunks": n, "path": str(out_path.name)}
    log.info("backfill train_chunks done n=%s -> %s", n, out_path)
    return stats


def _passage_chunks_from_text(
    text: str,
    chunk_id: str,
    article_id: str,
    title: str,
    source: str,
    tokenizer: ByteBPE,
    max_len: int,
) -> list[dict]:
    text = (text or "").strip()
    if len(text) < 80:
        return []
    chunk_texts = chunk_passage_texts(text, tokenizer, max_len=max_len)
    out: list[dict] = []
    for i, chunk_text in enumerate(chunk_texts):
        out.append(
            {
                "id": f"{chunk_id}:{i}",
                "article": article_id,
                "title": title,
                "text": chunk_text,
                "source": source,
            }
        )
    return out


def backfill_train_chunks_broad(
    data_dir: Path,
    *,
    sources: str = "wiki,gooaq,msmarco",
    out_name: str = "train_chunks_broad.jsonl",
    max_gooaq: int = 50_000,
    max_msmarco: int = 50_000,
    max_len: int | None = None,
) -> dict:
    """Append passage-level chunks from supervised sources (never SciFact/NFCorpus)."""
    ensure_logging()
    tok_path = data_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"missing {tok_path}")
    manifest_path = data_dir / "manifest.json"
    max_len = int(
        max_len
        or (
            json.loads(manifest_path.read_text(encoding="utf-8")).get("max_len")
            if manifest_path.is_file()
            else MAX_LEN
        )
        or MAX_LEN
    )
    tokenizer = ByteBPE.load(tok_path)
    want = {s.strip() for s in sources.split(",") if s.strip()}
    rows: list[dict] = []
    source_counts: dict[str, int] = {}

    if "wiki" in want:
        wiki_stats = backfill_train_chunks(data_dir, max_len=max_len)
        rows.extend(read_jsonl(data_dir / "train_chunks.jsonl"))
        source_counts["wikipedia"] = wiki_stats["train_chunks"]

    if "gooaq" in want:
        n = 0
        for i, pair in enumerate(_gooaq_pairs()):
            if i >= max_gooaq:
                break
            pos = pair.get("positive") or ""
            rows.extend(
                _passage_chunks_from_text(
                    pos,
                    f"gooaq-{i}",
                    f"gooaq-{i}",
                    "",
                    "gooaq",
                    tokenizer,
                    max_len,
                )
            )
            n += 1
        source_counts["gooaq"] = n

    if "msmarco" in want:
        n = 0
        for i, pair in enumerate(_msmarco_pairs()):
            if i >= max_msmarco:
                break
            pos = pair.get("positive") or ""
            rows.extend(
                _passage_chunks_from_text(
                    pos,
                    f"msmarco-{i}",
                    f"msmarco-{i}",
                    "",
                    "msmarco",
                    tokenizer,
                    max_len,
                )
            )
            n += 1
        source_counts["msmarco"] = n

    out_path = data_dir / out_name
    written = _write_jsonl(out_path, rows)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["train_chunk_sources"] = source_counts
        manifest["train_chunks_broad_sha256"] = file_sha256(out_path)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stats = {
        "train_chunks": written,
        "path": str(out_path.name),
        "source_counts": source_counts,
    }
    log.info("broad train_chunks written n=%s -> %s counts=%s", written, out_path, source_counts)
    return stats


def filter_jsonl_by_source(rows: list[dict], patterns: str | None) -> list[dict]:
    if not patterns or not patterns.strip():
        return rows
    tokens = [p.strip() for p in patterns.split(",") if p.strip()]

    def matches(source: str) -> bool:
        for pat in tokens:
            if pat.endswith("*"):
                if source.startswith(pat[:-1]):
                    return True
            elif source == pat or source.startswith(f"{pat}-"):
                return True
        return False

    return [r for r in rows if matches(str(r.get("source") or ""))]


def prepare_dataset(
    out_dir: Path = DATA_DIR,
    max_articles: int = 100_000,
    tokenizer_samples: int = 20_000,
    seed: int = 42,
    skip_supervised: bool = False,
    rare_pairs: bool = True,
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_LEN,
    pair_caps: dict[str, int] | None = None,
) -> dict:
    ensure_logging()
    caps = pair_caps or PAIR_CAPS
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "prepare start out=%s max_articles=%s tokenizer_samples=%s skip_supervised=%s "
        "seed=%s rare_pairs=%s vocab_size=%s max_len=%s pair_caps=%s",
        out_dir,
        max_articles,
        tokenizer_samples,
        skip_supervised,
        seed,
        rare_pairs,
        vocab_size,
        max_len,
        caps,
    )

    supervised_pool: ThreadPoolExecutor | None = None
    supervised_fut = None
    if not skip_supervised:
        supervised_pool = ThreadPoolExecutor(max_workers=1)
        supervised_fut = supervised_pool.submit(load_supervised_pairs, caps)
        log.info("loading supervised pairs in background")

    wiki = _load("wikipedia")
    sample_texts: list[str] = []
    cached_articles: list[dict] = []
    need_samples = tokenizer_samples
    need_articles = max_articles
    try:
        for row in wiki:
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            if len(text) < 200 or not title:
                continue
            article_id = str(row.get("id") or title)
            if article_split(article_id) == "train" and len(sample_texts) < need_samples:
                sample_texts.append(compose_note_text(title, text[:2000]))
                log_progress(log, len(sample_texts), need_samples, 1000, "tokenizer samples")
            if len(cached_articles) < need_articles:
                cached_articles.append({"title": title, "text": text, "id": article_id})
                log_progress(log, len(cached_articles), need_articles, 1000, "wikipedia articles")
            if len(sample_texts) >= need_samples and len(cached_articles) >= need_articles:
                break

        supervised: list[dict] = []
        if supervised_fut is not None:
            supervised = supervised_fut.result()
            for row in supervised[:5000]:
                sample_texts.append(row["query"])
                sample_texts.append(row["positive"][:1000])
    finally:
        if supervised_pool is not None:
            supervised_pool.shutdown(wait=False, cancel_futures=True)

    log.info("training tokenizer texts=%s", len(sample_texts))
    tokenizer = train_bpe(sample_texts, vocab_size=vocab_size)
    tokenizer.save(out_dir / "tokenizer.json")
    log.info(
        "saved tokenizer %s fingerprint=%s",
        out_dir / "tokenizer.json",
        tokenizer.fingerprint(),
    )

    wiki_pairs, wiki_chunks = wikipedia_pairs_and_chunks(
        tokenizer, max_articles=max_articles, max_len=max_len, articles=cached_articles
    )
    train_pairs = cap_wiki_articles(wiki_pairs["train"], caps["wikipedia"], rng)
    val_pairs = list(wiki_pairs["val"])
    token_counts = title_token_counts(wiki_pairs["train"])
    train_article_chunks = chunks_by_article(wiki_chunks["train"])
    val_article_chunks = chunks_by_article(wiki_chunks["val"])
    if rare_pairs:
        train_pairs.extend(
            rare_train_pairs(
                wiki_pairs["train"], token_counts, article_chunks=train_article_chunks
            )
        )
        val_pairs.extend(
            rare_train_pairs(wiki_pairs["val"], token_counts, article_chunks=val_article_chunks)
        )
        log.info("added rare-token pairs")
    if supervised:
        sup_train, sup_val = split_supervised(supervised, rng)
        train_pairs.extend(sup_train)
        val_pairs.extend(sup_val)
    train_pairs = expand_chunked_positives(train_pairs, tokenizer, max_len)
    val_pairs = expand_chunked_positives(val_pairs, tokenizer, max_len)
    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)
    files = {
        "pairs_train": out_dir / "pairs_train.jsonl",
        "pairs_val": out_dir / "pairs_val.jsonl",
        "train_chunks": out_dir / "train_chunks.jsonl",
        "test_chunks": out_dir / "test_chunks.jsonl",
        "val_chunks": out_dir / "val_chunks.jsonl",
        "wiki_eval": out_dir / "wiki_eval.jsonl",
        "wiki_eval_val": out_dir / "wiki_eval_val.jsonl",
        "tokenizer": out_dir / "tokenizer.json",
    }
    stats = {
        "train_pairs": _write_jsonl(files["pairs_train"], train_pairs),
        "val_pairs": _write_jsonl(files["pairs_val"], val_pairs),
        "train_chunks": _write_jsonl(files["train_chunks"], wiki_chunks["train"]),
        "test_chunks": _write_jsonl(files["test_chunks"], wiki_chunks["test"]),
        "val_chunks": _write_jsonl(files["val_chunks"], wiki_chunks["val"]),
        "wiki_eval": _write_jsonl(
            files["wiki_eval"],
            wiki_eval_rows(wiki_chunks["test"], wiki_pairs["test"], token_counts),
        ),
        "wiki_eval_val": _write_jsonl(
            files["wiki_eval_val"],
            wiki_eval_rows(wiki_chunks["val"], wiki_pairs["val"], token_counts),
        ),
    }
    manifest = {
        "seed": seed,
        "max_articles": max_articles,
        "tokenizer_samples": tokenizer_samples,
        "skip_supervised": skip_supervised,
        "rare_pairs": rare_pairs,
        "vocab_size": vocab_size,
        "max_len": max_len,
        **chunk_settings(),
        "wiki_sample_rule": WIKI_SAMPLE_RULE,
        "pair_caps": caps,
        "datasets": DATASETS,
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "train_source_counts": source_counts(train_pairs),
        "val_source_counts": source_counts(val_pairs),
        "counts": stats,
        "files": {
            name: {"path": path.name, "sha256": file_sha256(path)} for name, path in files.items()
        },
    }
    (out_dir / "prepare_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("prepare done counts=%s train_sources=%s", stats, manifest["train_source_counts"])
    return manifest


def prepare_scale(
    out_dir: Path = Path("data/scale"),
    *,
    max_articles: int = 400_000,
    tokenizer_samples: int = 40_000,
    seed: int = 42,
    rare_pairs: bool = True,
    vocab_size: int = VOCAB_SIZE,
) -> dict:
    """~4M-pair prod corpus per ROADMAP §Scale (256 tokens, raised PAIR_CAPS)."""
    log.info("prepare_scale out=%s max_articles=%s", out_dir, max_articles)
    return prepare_dataset(
        out_dir=out_dir,
        max_articles=max_articles,
        tokenizer_samples=tokenizer_samples,
        seed=seed,
        skip_supervised=False,
        rare_pairs=rare_pairs,
        vocab_size=vocab_size,
        max_len=256,
        pair_caps=SCALE_PAIR_CAPS,
    )
