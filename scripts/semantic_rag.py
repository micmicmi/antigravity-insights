"""Local RAG Semantic Search & Vector Embeddings Engine for Antigravity Transcripts.

Indexes `~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl` into
dense vector embeddings (uses `sentence-transformers` if installed, otherwise
`scikit-learn` TF-IDF + TruncatedSVD LSA dense vectors in NumPy) and persists the
vector index locally for sub-second semantic search by meaning.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from analyze_insights import (
    DEFAULT_BRAIN_ROOT,
    _clean_arg_str,
    extract_tool_name,
    find_transcripts,
    infer_project_from_paths,
)

DEFAULT_INDEX_DIR = Path.home() / ".gemini" / "antigravity" / ".insights_rag"


def extract_chunks(brain_root: Path = DEFAULT_BRAIN_ROOT, max_chunk_chars: int = 1200) -> List[Dict[str, Any]]:
    """Extract clean semantic chunks (user requests + planner summaries) with project metadata."""
    chunks: List[Dict[str, Any]] = []
    for path in find_transcripts(brain_root):
        conv_id = path.parents[2].name
        touched_paths: List[str] = []
        raw_items: List[Dict[str, Any]] = []
        prompt_sample = ""

        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue

                    rec_type = str(rec.get("type") or "")
                    source = str(rec.get("source") or "")
                    content = str(rec.get("content") or "")

                    if rec_type == "USER_INPUT" and source == "USER_EXPLICIT":
                        clean = content.replace("<USER_REQUEST>", "").replace("</USER_REQUEST>", "").strip()
                        if clean:
                            if len(prompt_sample) < 3000:
                                prompt_sample += "\n" + clean[:400]
                            raw_items.append(
                                {
                                    "conversation_id": conv_id,
                                    "step_index": rec.get("step_index"),
                                    "created_at": rec.get("created_at"),
                                    "role": "user",
                                    "text": clean[:max_chunk_chars],
                                }
                            )
                    elif rec_type == "PLANNER_RESPONSE":
                        for tc in rec.get("tool_calls") or []:
                            args = tc.get("args") if isinstance(tc, dict) else {}
                            if isinstance(args, dict):
                                fpath = _clean_arg_str(args.get("Path"))
                                cmd = _clean_arg_str(args.get("CommandLine"))
                                if fpath:
                                    touched_paths.append(fpath)
                                if cmd:
                                    touched_paths.append(cmd)
                        # Capture final assistant text or thinking summary
                        text_parts = []
                        if content.strip():
                            text_parts.append(content.strip())
                        thinking = str(rec.get("thinking") or "").strip()
                        if thinking and not text_parts:
                            text_parts.append(thinking[:400])
                        joined = "\n".join(text_parts).strip()
                        if len(joined) >= 40:
                            raw_items.append(
                                {
                                    "conversation_id": conv_id,
                                    "step_index": rec.get("step_index"),
                                    "created_at": rec.get("created_at"),
                                    "role": "assistant",
                                    "text": joined[:max_chunk_chars],
                                }
                            )
        except Exception:
            continue

        if not raw_items:
            continue
        project = infer_project_from_paths(touched_paths, fallback_text=prompt_sample)
        for item in raw_items:
            item["project"] = project
            chunks.append(item)

    return chunks


class LocalVectorRAG:
    """Persistent vector index supporting semantic retrieval across Antigravity transcripts."""

    def __init__(self, index_dir: Path = DEFAULT_INDEX_DIR):
        self.index_dir = index_dir
        self.meta_path = index_dir / "meta.json"
        self.vec_path = index_dir / "vectors.npy"
        self.model_path = index_dir / "vectorizer.pkl"
        self.chunks: List[Dict[str, Any]] = []
        self.vectors: Optional[np.ndarray] = None
        self.backend: str = "lsa_svd"
        self._vectorizer: Any = None
        self._svd: Any = None
        self._st_model: Any = None

    def _try_load_sentence_transformer(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            return None

    def build(self, brain_root: Path = DEFAULT_BRAIN_ROOT) -> Dict[str, Any]:
        chunks = extract_chunks(brain_root=brain_root)
        self.chunks = chunks
        if not chunks:
            return {"status": "empty", "chunks": 0, "backend": "none"}

        texts = [f"[{c['project']}] {c['text']}" for c in chunks]
        st = self._try_load_sentence_transformer()
        if st is not None:
            self.backend = "sentence_transformers"
            self._st_model = st
            emb = st.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self.vectors = np.asarray(emb, dtype=np.float32)
            self._vectorizer = None
            self._svd = None
        else:
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize

            self.backend = "lsa_svd"
            # Word + char_wb n-grams support both English and Hebrew semantic matching
            vec = TfidfVectorizer(
                max_features=12000,
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w\w+\b",
            )
            tfidf = vec.fit_transform(texts)
            n_comp = max(2, min(192, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = svd.fit_transform(tfidf)
            self.vectors = normalize(dense).astype(np.float32)
            self._vectorizer = vec
            self._svd = svd

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(
            json.dumps({"backend": self.backend, "chunks": self.chunks}, ensure_ascii=False),
            encoding="utf-8",
        )
        np.save(self.vec_path, self.vectors)
        if self.backend == "lsa_svd":
            with self.model_path.open("wb") as fh:
                pickle.dump({"vectorizer": self._vectorizer, "svd": self._svd}, fh)

        return {
            "status": "ok",
            "backend": self.backend,
            "chunks": len(self.chunks),
            "dimensions": int(self.vectors.shape[1]),
            "index_dir": str(self.index_dir),
        }

    def load(self, brain_root: Path = DEFAULT_BRAIN_ROOT, rebuild: bool = False) -> Dict[str, Any]:
        if rebuild or not (self.meta_path.exists() and self.vec_path.exists()):
            return self.build(brain_root=brain_root)
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.backend = meta.get("backend", "lsa_svd")
        self.chunks = meta.get("chunks", [])
        self.vectors = np.load(self.vec_path)
        if self.backend == "lsa_svd" and self.model_path.exists():
            with self.model_path.open("rb") as fh:
                blob = pickle.load(fh)
                self._vectorizer = blob["vectorizer"]
                self._svd = blob["svd"]
        elif self.backend == "sentence_transformers":
            self._st_model = self._try_load_sentence_transformer()
        return {"status": "loaded", "backend": self.backend, "chunks": len(self.chunks)}

    def search(
        self,
        query: str,
        top_k: int = 8,
        project_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if self.vectors is None or not self.chunks or not query.strip():
            return []

        if self.backend == "sentence_transformers" and self._st_model is not None:
            q_vec = self._st_model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        else:
            from sklearn.preprocessing import normalize

            q_tfidf = self._vectorizer.transform([query])
            q_dense = self._svd.transform(q_tfidf)
            q_vec = normalize(q_dense)[0].astype(np.float32)

        scores = self.vectors @ q_vec
        order = np.argsort(-scores)
        proj_lower = project_filter.strip().lower() if project_filter else None

        results: List[Dict[str, Any]] = []
        for idx in order:
            c = self.chunks[int(idx)]
            if proj_lower and proj_lower not in str(c.get("project", "")).lower():
                continue
            sim = float(scores[int(idx)])
            if sim <= 0.05:
                break
            results.append(
                {
                    "score": round(sim, 3),
                    "conversation_id": c["conversation_id"],
                    "project": c["project"],
                    "role": c["role"],
                    "step_index": c["step_index"],
                    "created_at": c["created_at"],
                    "snippet": c["text"][:320].replace("\n", " "),
                }
            )
            if len(results) >= top_k:
                break
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic RAG vector search over Antigravity transcripts.")
    parser.add_argument("query", nargs="?", default=None, help="Semantic query text.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of vector index.")
    parser.add_argument("--project", type=str, default=None, help="Filter results by project.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rag = LocalVectorRAG()
    info = rag.load(rebuild=args.rebuild)
    if not args.query:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    hits = rag.search(args.query, top_k=args.top_k, project_filter=args.project)
    if args.json:
        print(json.dumps({"index": info, "query": args.query, "hits": hits}, ensure_ascii=False, indent=2))
        return

    print(f"Semantic RAG Search ({info['backend']}, {info['chunks']} chunks) -> {args.query!r}")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h['score']:.3f}] [{h['project']} | {h['conversation_id'][:8]} #{h['step_index']}] ({h['role']}) {h['snippet'][:180]}")


if __name__ == "__main__":
    main()
