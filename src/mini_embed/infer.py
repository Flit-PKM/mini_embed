from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from mini_embed.checkpoint import load_model
from mini_embed.chunking import POOL_SCORE, aggregate_pool_score
from mini_embed.log import ensure_logging, get_logger, log_progress
from mini_embed.tokenizer import pad_batch

log = get_logger("infer")


def prefix_normalize(vectors: np.ndarray, dim: int | None = None) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    width = vectors.shape[1] if dim is None else min(dim, vectors.shape[1])
    out = vectors[:, :width].astype(np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True).clip(min=1e-6)
    return out / norms


class Embedder:
    def __init__(self, model, tokenizer, meta: dict, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.meta = meta
        self.device = device
        self.model_id = meta["model_id"]
        self.dim = model.cfg.dim
        self.max_len = model.cfg.max_len
        self.sparse = bool(model.cfg.sparse)
        self.asymmetric = bool(model.cfg.asymmetric)
        self.vocab_size = model.cfg.vocab_size

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> Embedder:
        ensure_logging()
        log.info("loading embedder path=%s device=%s", path, device)
        model, tokenizer, meta = load_model(Path(path), device=device)
        log.info(
            "loaded model_id=%s dim=%s ternary=%s mixer=%s",
            meta.get("model_id"),
            model.cfg.dim,
            model.cfg.ternary,
            model.cfg.mixer,
        )
        return cls(model, tokenizer, meta, device=device)

    @torch.no_grad()
    def encode(
        self, texts: list[str], batch_size: int = 128, role: str = "query"
    ) -> np.ndarray:
        ids = [self.tokenizer.encode(t, max_len=self.max_len) for t in texts]
        return self.encode_ids(ids, batch_size=batch_size, role=role)

    @torch.no_grad()
    def encode_ids(
        self, seqs: list[list[int]], batch_size: int = 128, role: str = "query"
    ) -> np.ndarray:
        dense, _ = self.encode_ids_sparse(seqs, batch_size=batch_size, role=role)
        return dense

    @torch.no_grad()
    def encode_ids_sparse(
        self, seqs: list[list[int]], batch_size: int = 128, role: str = "query"
    ) -> tuple[np.ndarray, np.ndarray]:
        if not seqs:
            empty_sparse = np.zeros((0, self.vocab_size), dtype=np.float32)
            return np.zeros((0, self.dim), dtype=np.float32), empty_sparse
        self.model.eval()
        dense_out = []
        sparse_out = []
        n_batches = (len(seqs) + batch_size - 1) // batch_size
        log.debug(
            "encode n=%s batch_size=%s device=%s role=%s",
            len(seqs),
            batch_size,
            self.device,
            role,
        )
        for batch_i, i in enumerate(range(0, len(seqs), batch_size), start=1):
            ids, mask = pad_batch(seqs[i : i + batch_size], max_len=self.max_len)
            input_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
            pad_mask = torch.tensor(mask, dtype=torch.long, device=self.device)
            if self.sparse:
                dense, sparse = self.model.encode_sparse(input_ids, pad_mask, role=role)
                sparse_out.append(sparse.float().cpu().numpy())
            else:
                dense = self.model(input_ids, pad_mask, role=role)
            dense_out.append(dense.float().cpu().numpy())
            if n_batches > 1:
                log_progress(log, batch_i, n_batches, max(n_batches // 10, 1), "encode batches")
        vectors = prefix_normalize(np.concatenate(dense_out, axis=0))
        if not np.isfinite(vectors).all():
            log.error("encode produced non-finite values n=%s", len(seqs))
            raise RuntimeError("encode produced non-finite vectors")
        if sparse_out:
            sparse = np.concatenate(sparse_out, axis=0).astype(np.float32)
        else:
            sparse = np.zeros((len(seqs), self.vocab_size), dtype=np.float32)
        return vectors, sparse


def _quantize_int8(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = np.max(np.abs(vectors), axis=1, keepdims=True).clip(min=1e-6) / 127.0
    codes = np.clip(np.round(vectors / scale), -127, 127).astype(np.int8)
    return codes, scale.squeeze(1).astype(np.float32)


def _pack_binary(vectors: np.ndarray) -> np.ndarray:
    bits = (vectors >= 0).astype(np.uint8)
    return np.packbits(bits, axis=1)


def _hamming_scores(query: np.ndarray, packed: np.ndarray, dim: int) -> np.ndarray:
    qbits = np.packbits((query >= 0).astype(np.uint8))
    xor = np.bitwise_xor(packed, qbits)
    counts = np.unpackbits(xor, axis=1)[:, :dim].sum(axis=1)
    return -counts.astype(np.float32)


class Index:
    def __init__(
        self,
        vectors: np.ndarray,
        chunks: list[dict],
        meta: dict,
        sparse: np.ndarray | None = None,
        codes: np.ndarray | None = None,
        scales: np.ndarray | None = None,
        binary: np.ndarray | None = None,
    ):
        self.vectors = vectors.astype(np.float32)
        self.chunks = chunks
        self.meta = meta
        self.sparse = None if sparse is None else sparse.astype(np.float32)
        self.codes = codes
        self.scales = scales
        self.binary = binary
        self.dtype = meta.get("index_dtype", "float32")
        self.article_pool = bool(meta.get("article_pool", False))
        self.pool_score = str(meta.get("pool_score") or POOL_SCORE)
        self.sparse_weight = float(meta.get("sparse_weight", 0.0))
        self.binary_rescore = bool(meta.get("binary_rescore", False))
        self.dim = int(meta.get("dim") or (self.vectors.shape[1] if self.vectors.size else 0))

    @property
    def nbytes(self) -> int:
        total = 0
        if self.dtype == "int8" and self.codes is not None and self.scales is not None:
            total += int(self.codes.nbytes + self.scales.nbytes)
        elif self.dtype == "binary" and self.binary is not None:
            total += int(self.binary.nbytes)
            if self.binary_rescore:
                total += int(self.vectors.nbytes)
        else:
            total += int(self.vectors.nbytes)
        if self.sparse is not None and self.sparse_weight:
            total += int(self.sparse.nbytes)
        return total

    @classmethod
    def build(
        cls,
        embedder: Embedder,
        chunks: list[dict],
        batch_size: int = 128,
        ids: list[list[int]] | None = None,
        index_dtype: str = "float32",
        article_pool: bool = False,
        pool_score: str = POOL_SCORE,
        sparse_weight: float = 0.0,
        binary_rescore: bool = False,
        dim: int | None = None,
    ) -> Index:
        log.info(
            "building index n=%s dim=%s model_id=%s dtype=%s",
            len(chunks),
            embedder.dim,
            embedder.model_id,
            index_dtype,
        )
        if sparse_weight and index_dtype == "binary":
            raise ValueError("sparse_weight cannot be combined with index_dtype=binary")
        if ids is None:
            ids = [embedder.tokenizer.encode(c["text"], max_len=embedder.max_len) for c in chunks]
        elif len(ids) != len(chunks):
            raise ValueError("pretokenized ids must match chunk count")
        vectors, sparse = embedder.encode_ids_sparse(ids, batch_size=batch_size, role="doc")
        use_dim = embedder.dim if dim is None else dim
        vectors = prefix_normalize(vectors, use_dim)
        codes = scales = binary = None
        if index_dtype == "int8":
            codes, scales = _quantize_int8(vectors)
        elif index_dtype == "binary":
            binary = _pack_binary(vectors)
        elif index_dtype != "float32":
            raise ValueError("index_dtype must be float32, int8, or binary")
        meta = {
            "model_id": embedder.model_id,
            "dim": use_dim,
            "tokenizer_hash": embedder.tokenizer.fingerprint(),
            "n": len(chunks),
            "index_dtype": index_dtype,
            "article_pool": article_pool,
            "pool_score": pool_score,
            "sparse_weight": sparse_weight,
            "binary_rescore": binary_rescore,
        }
        keep_sparse = sparse if sparse_weight else None
        if index_dtype == "float32" or binary_rescore:
            keep_vectors = vectors
        else:
            keep_vectors = np.zeros((0, use_dim), dtype=np.float32)
        return cls(
            keep_vectors,
            chunks,
            meta,
            sparse=keep_sparse,
            codes=codes,
            scales=scales,
            binary=binary,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        log.info("saving index path=%s n=%s", path, len(self.chunks))
        if self.vectors.size:
            np.save(path / "vectors.npy", self.vectors)
        if self.codes is not None:
            np.save(path / "codes.npy", self.codes)
        if self.scales is not None:
            np.save(path / "scales.npy", self.scales)
        if self.binary is not None:
            np.save(path / "binary.npy", self.binary)
        if self.sparse is not None:
            np.save(path / "sparse.npy", self.sparse)
        with (path / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Index:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        vectors_path = path / "vectors.npy"
        dim = int(meta.get("dim") or 0)
        n = int(meta.get("n") or 0)
        if vectors_path.exists():
            vectors = np.load(vectors_path)
        else:
            vectors = np.zeros((n, dim), dtype=np.float32)
        chunks = []
        with (path / "chunks.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(json.loads(line))
        codes = np.load(path / "codes.npy") if (path / "codes.npy").exists() else None
        scales = np.load(path / "scales.npy") if (path / "scales.npy").exists() else None
        binary = np.load(path / "binary.npy") if (path / "binary.npy").exists() else None
        sparse = np.load(path / "sparse.npy") if (path / "sparse.npy").exists() else None
        log.info("loaded index path=%s n=%s model_id=%s", path, len(chunks), meta.get("model_id"))
        return cls(vectors, chunks, meta, sparse=sparse, codes=codes, scales=scales, binary=binary)

    def _dense_scores(self, query_vec: np.ndarray, k: int = 10) -> np.ndarray:
        q = prefix_normalize(query_vec.astype(np.float32).reshape(1, -1), self.dim)[0]
        if self.dtype == "int8" and self.codes is not None and self.scales is not None:
            docs = self.codes.astype(np.float32) * self.scales[:, None]
            docs = prefix_normalize(docs, self.dim)
            return docs @ q
        if self.dtype == "binary" and self.binary is not None:
            scores = _hamming_scores(q, self.binary, self.dim)
            if self.binary_rescore and self.vectors.size:
                short = min(max(50, k), self.vectors.shape[0])
                idx = np.argpartition(-scores, kth=short - 1)[:short]
                rescored = np.full_like(scores, -1e9)
                rescored[idx] = self.vectors[idx] @ q
                return rescored
            return scores
        return self.vectors @ q

    def search(
        self,
        query_vec: np.ndarray,
        k: int = 10,
        query_sparse: np.ndarray | None = None,
        article_pool: bool | None = None,
    ) -> list[dict]:
        n = len(self.chunks)
        if n == 0:
            return []
        scores = self._dense_scores(query_vec, k=k)
        if self.sparse_weight and self.sparse is not None and query_sparse is not None:
            sparse_q = query_sparse.astype(np.float32).reshape(-1)
            scores = scores + self.sparse_weight * (self.sparse @ sparse_q)
        pool = self.article_pool if article_pool is None else article_pool
        if pool:
            return self._article_hits(scores, k)
        k = min(k, n)
        idx = np.argpartition(-scores, kth=k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        hits = []
        for i in idx:
            item = dict(self.chunks[int(i)])
            item["score"] = float(scores[int(i)])
            hits.append(item)
        return hits

    def _article_hits(self, scores: np.ndarray, k: int) -> list[dict]:
        grouped: dict[str, list[tuple[int, float]]] = {}
        for i, chunk in enumerate(self.chunks):
            article = str(chunk.get("article") or chunk.get("id"))
            grouped.setdefault(article, []).append((i, float(scores[i])))
        ranked: list[tuple[int, float]] = []
        for items in grouped.values():
            best_i, best_chunk = max(items, key=lambda item: item[1])
            pooled = aggregate_pool_score([score for _i, score in items], self.pool_score)
            ranked.append((best_i, pooled if self.pool_score != "max" else best_chunk))
        ranked.sort(key=lambda item: item[1], reverse=True)
        hits = []
        for i, score in ranked[:k]:
            item = dict(self.chunks[i])
            item["score"] = score
            hits.append(item)
        return hits

    def search_text(self, embedder: Embedder, query: str, k: int = 10) -> list[dict]:
        if embedder.model_id != self.meta.get("model_id"):
            log.error(
                "model_id mismatch embedder=%s index=%s",
                embedder.model_id,
                self.meta.get("model_id"),
            )
            raise ValueError("embedder model_id does not match index; reindex required")
        index_tok = self.meta.get("tokenizer_hash")
        embed_tok = embedder.tokenizer.fingerprint()
        if index_tok and index_tok != embed_tok:
            log.error("tokenizer_hash mismatch embedder=%s index=%s", embed_tok, index_tok)
            raise ValueError("embedder tokenizer does not match index; reindex required")
        ids = [embedder.tokenizer.encode(query, max_len=embedder.max_len)]
        dense, sparse = embedder.encode_ids_sparse(ids, role="query")
        vec = prefix_normalize(dense, self.dim)[0]
        hits = self.search(vec, k=k, query_sparse=sparse[0] if self.sparse_weight else None)
        if hits:
            log.debug("search hits=%s top_score=%.4f", len(hits), hits[0]["score"])
        else:
            log.debug("search returned no hits")
        return hits
