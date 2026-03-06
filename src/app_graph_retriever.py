import json
import math
import os
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from hashlib import md5
from typing import Any

import igraph as ig
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional runtime dependency behavior
    SentenceTransformer = None


FIELD_EDGE_WEIGHTS = {
    "appid": 1.2,
    "app_name": 1.1,
    "organization": 1.0,
    "author": 0.95,
    "tag": 1.0,
    "body_part": 0.9,
    "area": 0.9,
    "language": 0.6,
}


def _min_max_normalize(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    min_val = np.min(x)
    max_val = np.max(x)
    if np.isclose(max_val - min_val, 0):
        return np.ones_like(x)
    return (x - min_val) / (max_val - min_val)


def _norm_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        items = re.split(r"[,/;|，、]+", value)
        return [x.strip() for x in items if x.strip()]
    return [str(value).strip()]


def _split_sentences(text: str, max_chars: int = 220) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    coarse = re.split(r"[。！？!?；;\n]+", text)
    coarse = [c.strip() for c in coarse if c.strip()]
    chunks: list[str] = []
    for piece in coarse:
        if len(piece) <= max_chars:
            chunks.append(piece)
            continue
        start = 0
        while start < len(piece):
            chunks.append(piece[start : start + max_chars])
            start += max_chars
    return chunks


@dataclass
class AppDoc:
    record_id: str
    app_id: str
    app_name: str
    organization: str
    author: str
    tags: list[str]
    body_parts: list[str]
    areas: list[str]
    languages: list[str]
    descriptions: list[str]


class AppGraphRetriever:
    def __init__(self, index_dir: str = "./import/app_retrieval"):
        self.index_dir = index_dir
        self.graph_path = os.path.join(index_dir, "graph.graphml")
        self.meta_path = os.path.join(index_dir, "meta.json")
        self.tfidf_path = os.path.join(index_dir, "tfidf.pkl")
        self.dense_path = os.path.join(index_dir, "dense.npy")
        self.graph: ig.Graph | None = None
        self.meta: dict[str, Any] = {}
        self.tfidf_vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.tfidf_node_names: list[str] = []
        self.dense_matrix: np.ndarray | None = None
        self.is_loaded = False

    def build(
        self,
        data_path: str,
        embedding_model: str = "",
        use_llm_triplets: bool = False,
        llm_model: str = "gpt-4o-mini",
        max_chunk_chars: int = 220,
    ) -> None:
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        app_docs = self._parse_documents(raw)
        node_meta: dict[str, dict[str, Any]] = {}
        edge_weights: dict[tuple[str, str], float] = defaultdict(float)
        app_to_node: dict[str, str] = {}
        app_payload: dict[str, dict[str, Any]] = {}
        exact_lookup: dict[str, list[str]] = defaultdict(list)
        field_values_by_app: dict[str, dict[str, list[str] | str]] = {}

        def add_node(kind: str, text: str, app_ids: list[str], extra: dict[str, Any] | None = None) -> str:
            content = (text or "").strip()
            node_id = f"{kind}::{md5(content.encode('utf-8')).hexdigest()}" if kind != "app" else f"app::{content}"
            if node_id not in node_meta:
                node_meta[node_id] = {
                    "kind": kind,
                    "text": content,
                    "app_ids": sorted(set(app_ids)),
                    "extra": extra or {},
                }
            else:
                merged_ids = set(node_meta[node_id]["app_ids"]).union(app_ids)
                node_meta[node_id]["app_ids"] = sorted(merged_ids)
            return node_id

        def add_edge(left: str, right: str, weight: float) -> None:
            if left == right:
                return
            key = (left, right) if left < right else (right, left)
            edge_weights[key] += max(0.0, float(weight))

        for app in app_docs:
            app_node = add_node("app", app.app_id, [app.app_id], {"record_id": app.record_id})
            app_to_node[app.app_id] = app_node
            profile_parts = [
                app.app_id,
                app.app_name,
                app.organization,
                app.author,
                " ".join(app.tags),
                " ".join(app.body_parts),
                " ".join(app.areas),
                " ".join(app.languages),
                " ".join(app.descriptions),
            ]
            node_meta[app_node]["text"] = " ".join([x for x in profile_parts if x]).strip()
            app_payload[app.app_id] = {
                "record_id": app.record_id,
                "app_id": app.app_id,
                "app_name": app.app_name,
                "organization": app.organization,
                "author": app.author,
                "tags": app.tags,
            }
            field_values_by_app[app.app_id] = {
                "app_id": app.app_id,
                "app_name": app.app_name,
                "organization": app.organization,
                "author": app.author,
                "tags": app.tags,
                "body_parts": app.body_parts,
                "areas": app.areas,
                "languages": app.languages,
            }

            def add_attr(field: str, value: str, score_bias: float = 1.0) -> None:
                v = (value or "").strip()
                if not v:
                    return
                attr_node = add_node("attr", f"{field}:{v}", [app.app_id], {"field": field, "value": v})
                add_edge(app_node, attr_node, FIELD_EDGE_WEIGHTS.get(field, 0.7) * score_bias)
                vn = _norm_text(v)
                if vn:
                    exact_lookup[vn].append(attr_node)
                if field == "appid":
                    exact_lookup[_norm_text(app.app_id)].append(app_node)

            add_attr("appid", app.app_id, 1.3)
            add_attr("app_name", app.app_name, 1.2)
            add_attr("organization", app.organization, 1.0)
            add_attr("author", app.author, 0.9)
            for t in app.tags:
                add_attr("tag", t, 1.1)
            for bp in app.body_parts:
                add_attr("body_part", bp, 1.0)
            for area in app.areas:
                add_attr("area", area, 1.0)
            for lang in app.languages:
                add_attr("language", lang, 0.7)

            all_attr_values = [app.app_name, app.organization, app.author, app.app_id] + app.tags + app.body_parts + app.areas
            chunk_nodes: list[str] = []
            chunk_counter = 0
            for desc in app.descriptions:
                for chunk in _split_sentences(desc, max_chars=max_chunk_chars):
                    chunk_node = add_node("chunk", f"{app.app_id}#{chunk_counter}:{chunk}", [app.app_id], {})
                    node_meta[chunk_node]["text"] = chunk
                    chunk_nodes.append(chunk_node)
                    add_edge(app_node, chunk_node, 0.75)
                    chunk_norm = _norm_text(chunk)
                    if chunk_norm:
                        exact_lookup[chunk_norm].append(chunk_node)
                    for field_value in all_attr_values:
                        fv = _norm_text(field_value)
                        if fv and fv in chunk_norm:
                            attr_node = add_node("attr", f"mention:{field_value}", [app.app_id], {"field": "mention", "value": field_value})
                            add_edge(chunk_node, attr_node, 0.35)
                            add_edge(app_node, attr_node, 0.2)
                    chunk_counter += 1

            for i in range(len(chunk_nodes) - 1):
                add_edge(chunk_nodes[i], chunk_nodes[i + 1], 0.2)

            if use_llm_triplets:
                triples = self._extract_triplets_with_llm(app, llm_model)
                for h, r, t in triples:
                    triple_text = f"{h} {r} {t}"
                    rel_node = add_node("relation", triple_text, [app.app_id], {"head": h, "relation": r, "tail": t})
                    add_edge(app_node, rel_node, 0.9)
                    head_node = add_node("concept", h, [app.app_id], {})
                    tail_node = add_node("concept", t, [app.app_id], {})
                    add_edge(rel_node, head_node, 0.5)
                    add_edge(rel_node, tail_node, 0.5)

        node_names = list(node_meta.keys())
        name_to_index = {n: i for i, n in enumerate(node_names)}
        self.graph = ig.Graph(directed=False)
        self.graph.add_vertices(len(node_names))
        self.graph.vs["name"] = node_names
        self.graph.vs["kind"] = [node_meta[n]["kind"] for n in node_names]
        self.graph.vs["text"] = [node_meta[n]["text"] for n in node_names]
        self.graph.vs["app_ids"] = ["|".join(node_meta[n]["app_ids"]) for n in node_names]
        edge_list = []
        weights = []
        for (left, right), weight in edge_weights.items():
            if weight <= 0:
                continue
            edge_list.append((name_to_index[left], name_to_index[right]))
            weights.append(weight)
        if edge_list:
            self.graph.add_edges(edge_list)
            self.graph.es["weight"] = weights
        else:
            self.graph.es["weight"] = []

        tfidf_node_names = [n for n in node_names if node_meta[n]["text"]]
        corpus = [node_meta[n]["text"] for n in tfidf_node_names]
        tfidf_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
        tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

        dense_matrix = None
        if embedding_model:
            dense_matrix = self._build_dense_embeddings(embedding_model, corpus)

        self.meta = {
            "app_to_node": app_to_node,
            "app_payload": app_payload,
            "exact_lookup": dict(exact_lookup),
            "field_values_by_app": field_values_by_app,
            "node_app_links": {n: node_meta[n]["app_ids"] for n in node_names},
            "node_kind_by_name": {n: node_meta[n]["kind"] for n in node_names},
            "tfidf_node_names": tfidf_node_names,
        }
        self.tfidf_vectorizer = tfidf_vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.tfidf_node_names = tfidf_node_names
        self.dense_matrix = dense_matrix
        self._save_index()
        self.is_loaded = True

    def load(self) -> None:
        if not os.path.exists(self.graph_path):
            raise FileNotFoundError(f"graph index not found: {self.graph_path}")
        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"meta index not found: {self.meta_path}")
        if not os.path.exists(self.tfidf_path):
            raise FileNotFoundError(f"tfidf index not found: {self.tfidf_path}")
        self.graph = ig.Graph.Read_GraphML(self.graph_path)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        with open(self.tfidf_path, "rb") as f:
            tfidf_pack = pickle.load(f)
        self.tfidf_vectorizer = tfidf_pack["vectorizer"]
        self.tfidf_matrix = tfidf_pack["matrix"]
        self.tfidf_node_names = tfidf_pack["node_names"]
        if os.path.exists(self.dense_path):
            self.dense_matrix = np.load(self.dense_path)
        else:
            self.dense_matrix = None
        self.is_loaded = True

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.is_loaded:
            self.load()
        if self.graph is None:
            return []
        query = (query or "").strip()
        if not query:
            return []
        query_norm = _norm_text(query)
        seed_scores: dict[str, float] = defaultdict(float)
        direct_app_scores: dict[str, float] = defaultdict(float)
        evidence: dict[str, set[str]] = defaultdict(set)
        self._collect_structured_seed_scores(query_norm, seed_scores, direct_app_scores, evidence)
        self._collect_tfidf_seed_scores(query, seed_scores, direct_app_scores, evidence)
        self._collect_dense_seed_scores(query, seed_scores, direct_app_scores, evidence)

        node_names = self.graph.vs["name"]
        reset = np.zeros(len(node_names), dtype=float)
        for node_name, value in seed_scores.items():
            node_idx = self.graph.vs.find(name=node_name).index if node_name in node_names else None
            if node_idx is not None:
                reset[node_idx] += max(0.0, value)
        if reset.sum() <= 0:
            for app_id, node_name in self.meta["app_to_node"].items():
                node_idx = self.graph.vs.find(name=node_name).index
                direct_app_scores[app_id] += 0.1
                reset[node_idx] += 1.0
        reset = reset / reset.sum()
        ppr = self.graph.personalized_pagerank(
            vertices=range(len(node_names)),
            damping=0.6,
            directed=False,
            weights="weight",
            reset=reset.tolist(),
            implementation="prpack",
        )
        app_payload = self.meta["app_payload"]
        app_ids = list(app_payload.keys())
        ppr_scores = {}
        for app_id in app_ids:
            app_node = self.meta["app_to_node"][app_id]
            app_idx = self.graph.vs.find(name=app_node).index
            ppr_scores[app_id] = float(ppr[app_idx])
        ppr_norm = self._normalize_score_dict(ppr_scores)
        direct_norm = self._normalize_score_dict(direct_app_scores, default_keys=app_ids)
        coverage_scores = {app_id: float(len(evidence.get(app_id, []))) for app_id in app_ids}
        coverage_norm = self._normalize_score_dict(coverage_scores, default_keys=app_ids)

        ranked = []
        for app_id in app_ids:
            final_score = 0.52 * ppr_norm.get(app_id, 0.0) + 0.38 * direct_norm.get(app_id, 0.0) + 0.10 * coverage_norm.get(app_id, 0.0)
            ranked.append(
                {
                    "app_id": app_id,
                    "record_id": app_payload[app_id].get("record_id", ""),
                    "app_name": app_payload[app_id].get("app_name", ""),
                    "organization": app_payload[app_id].get("organization", ""),
                    "score": round(float(final_score), 6),
                    "evidence": sorted(evidence.get(app_id, [])),
                }
            )
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def _collect_structured_seed_scores(
        self,
        query_norm: str,
        seed_scores: dict[str, float],
        direct_app_scores: dict[str, float],
        evidence: dict[str, set[str]],
    ) -> None:
        for node_name in self.meta.get("exact_lookup", {}).get(query_norm, []):
            seed_scores[node_name] += 3.2
            for app_id in self.meta["node_app_links"].get(node_name, []):
                direct_app_scores[app_id] += 2.8
                evidence[app_id].add(f"exact:{query_norm}")

        app_fields = self.meta.get("field_values_by_app", {})
        query_tokens = set(re.findall(r"[\w\u4e00-\u9fff]+", query_norm))
        for app_id, fields in app_fields.items():
            app_node = self.meta["app_to_node"][app_id]

            appid = _norm_text(fields.get("app_id", ""))
            app_name = _norm_text(fields.get("app_name", ""))
            org = _norm_text(fields.get("organization", ""))
            author = _norm_text(fields.get("author", ""))
            tags = [_norm_text(t) for t in fields.get("tags", [])]
            body_parts = [_norm_text(t) for t in fields.get("body_parts", [])]
            areas = [_norm_text(t) for t in fields.get("areas", [])]

            if appid and (appid in query_norm or query_norm in appid):
                seed_scores[app_node] += 2.6
                direct_app_scores[app_id] += 2.6
                evidence[app_id].add("field:appid")
            if app_name and (app_name in query_norm or query_norm in app_name):
                seed_scores[app_node] += 2.2
                direct_app_scores[app_id] += 2.3
                evidence[app_id].add("field:app_name")
            if org and (org in query_norm or query_norm in org):
                seed_scores[app_node] += 1.8
                direct_app_scores[app_id] += 1.8
                evidence[app_id].add("field:organization")
            if author and (author in query_norm or query_norm in author):
                seed_scores[app_node] += 1.6
                direct_app_scores[app_id] += 1.6
                evidence[app_id].add("field:author")

            for v in tags:
                if not v:
                    continue
                if v in query_norm or v in query_tokens:
                    seed_scores[app_node] += 1.2
                    direct_app_scores[app_id] += 1.3
                    evidence[app_id].add(f"field:tag:{v}")
            for v in body_parts:
                if not v:
                    continue
                if v in query_norm or v in query_tokens:
                    seed_scores[app_node] += 1.0
                    direct_app_scores[app_id] += 1.0
                    evidence[app_id].add(f"field:body_part:{v}")
            for v in areas:
                if not v:
                    continue
                if v in query_norm or v in query_tokens:
                    seed_scores[app_node] += 1.0
                    direct_app_scores[app_id] += 1.0
                    evidence[app_id].add(f"field:area:{v}")

    def _collect_tfidf_seed_scores(
        self,
        query: str,
        seed_scores: dict[str, float],
        direct_app_scores: dict[str, float],
        evidence: dict[str, set[str]],
    ) -> None:
        if self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            return
        q = self.tfidf_vectorizer.transform([query])
        sims = (self.tfidf_matrix @ q.T).toarray().ravel()
        if sims.size == 0:
            return
        top_n = min(30, sims.shape[0])
        if top_n <= 0:
            return
        top_indices = np.argpartition(-sims, top_n - 1)[:top_n]
        top_indices = sorted(top_indices, key=lambda i: sims[i], reverse=True)
        for idx in top_indices:
            sim = float(sims[idx])
            if sim <= 0:
                continue
            node_name = self.tfidf_node_names[idx]
            kind = self.meta["node_kind_by_name"].get(node_name, "")
            seed_scores[node_name] += 1.5 * sim
            for app_id in self.meta["node_app_links"].get(node_name, []):
                bonus = 1.1 * sim if kind == "app" else 0.8 * sim
                direct_app_scores[app_id] += bonus
                evidence[app_id].add(f"tfidf:{kind}")

    def _collect_dense_seed_scores(
        self,
        query: str,
        seed_scores: dict[str, float],
        direct_app_scores: dict[str, float],
        evidence: dict[str, set[str]],
    ) -> None:
        if self.dense_matrix is None:
            return
        q_emb = self._encode_dense([query], model_name="", fit_new_model=False)
        if q_emb is None:
            return
        sims = np.dot(self.dense_matrix, q_emb[0])
        if sims.size == 0:
            return
        top_n = min(20, sims.shape[0])
        top_indices = np.argpartition(-sims, top_n - 1)[:top_n]
        top_indices = sorted(top_indices, key=lambda i: sims[i], reverse=True)
        for idx in top_indices:
            sim = float(sims[idx])
            if sim <= 0:
                continue
            node_name = self.tfidf_node_names[idx]
            kind = self.meta["node_kind_by_name"].get(node_name, "")
            seed_scores[node_name] += 1.2 * sim
            for app_id in self.meta["node_app_links"].get(node_name, []):
                direct_app_scores[app_id] += (1.0 * sim if kind == "app" else 0.65 * sim)
                evidence[app_id].add(f"dense:{kind}")

    def _normalize_score_dict(self, scores: dict[str, float], default_keys: list[str] | None = None) -> dict[str, float]:
        keys = list(scores.keys())
        if default_keys is not None:
            keys = sorted(set(keys).union(default_keys))
        if not keys:
            return {}
        arr = np.array([scores.get(k, 0.0) for k in keys], dtype=float)
        if np.allclose(arr, 0):
            return {k: 0.0 for k in keys}
        norm = _min_max_normalize(arr)
        return {k: float(v) for k, v in zip(keys, norm)}

    def _save_index(self) -> None:
        if self.graph is None:
            raise RuntimeError("graph is empty, build index first")
        os.makedirs(self.index_dir, exist_ok=True)
        self.graph.write_graphml(self.graph_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        with open(self.tfidf_path, "wb") as f:
            pickle.dump(
                {
                    "vectorizer": self.tfidf_vectorizer,
                    "matrix": self.tfidf_matrix,
                    "node_names": self.tfidf_node_names,
                },
                f,
            )
        if self.dense_matrix is not None:
            np.save(self.dense_path, self.dense_matrix)

    def _parse_documents(self, raw: dict[str, Any]) -> list[AppDoc]:
        docs: list[AppDoc] = []
        for record_id, item in raw.items():
            base = item.get("BaseInfo", {})
            app_id = str(base.get("AppId") or item.get("AppId") or record_id).strip()
            app_name = str(base.get("AppName", "")).strip()
            organization = str(base.get("Organization", "")).strip()
            author = str(base.get("Author", "")).strip()
            tags = _safe_list(base.get("Tags", []))
            body_parts = _safe_list(base.get("BodyParts", []))
            languages = []
            areas = []
            descriptions = []
            for lang_key, lang_info in item.get("Languages", {}).items():
                if lang_key:
                    languages.append(str(lang_key).strip())
                meta_loc = lang_info.get("MetaLocalized", {})
                areas.extend(_safe_list(meta_loc.get("Areas", [])))
                meta_tags = _safe_list(meta_loc.get("Tags", []))
                for mt in meta_tags:
                    if mt not in tags:
                        tags.append(mt)
                descriptions.append(str(lang_info.get("Description", "")).strip())
            docs.append(
                AppDoc(
                    record_id=record_id,
                    app_id=app_id,
                    app_name=app_name,
                    organization=organization,
                    author=author,
                    tags=tags,
                    body_parts=body_parts,
                    areas=areas,
                    languages=languages,
                    descriptions=descriptions,
                )
            )
        return docs

    def _extract_triplets_with_llm(self, app: AppDoc, llm_model: str) -> list[tuple[str, str, str]]:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if not api_key or not base_url:
            return []
        text = "\n".join([x for x in app.descriptions if x]).strip()
        if not text:
            return []
        from src.utils import LLM_Model

        llm = LLM_Model(llm_model)
        prompt = (
            "Extract concise factual triples from the following medical app text. "
            "Return JSON array only, format: [[head, relation, tail], ...], max 20 triples.\n"
            f"Text:\n{text}"
        )
        try:
            response = llm.infer(
                [
                    {"role": "system", "content": "You return strict JSON only."},
                    {"role": "user", "content": prompt},
                ]
            )
            triples_raw = json.loads(response)
            triples = []
            for item in triples_raw:
                if not isinstance(item, list) or len(item) != 3:
                    continue
                h, r, t = (str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip())
                if h and r and t:
                    triples.append((h, r, t))
            return triples[:20]
        except Exception:
            return []

    def _build_dense_embeddings(self, model_name: str, corpus: list[str]) -> np.ndarray | None:
        encoded = self._encode_dense(corpus, model_name=model_name, fit_new_model=True)
        if encoded is None:
            return None
        return encoded

    def _encode_dense(self, texts: list[str], model_name: str, fit_new_model: bool) -> np.ndarray | None:
        if SentenceTransformer is None:
            return None
        model_cache_path = os.path.join(self.index_dir, "dense_model_name.txt")
        try:
            chosen_model = model_name
            if not fit_new_model:
                if os.path.exists(model_cache_path):
                    with open(model_cache_path, "r", encoding="utf-8") as f:
                        chosen_model = f.read().strip()
            if not chosen_model:
                return None
            model = SentenceTransformer(chosen_model)
            emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            emb = np.asarray(emb, dtype=np.float32)
            if fit_new_model:
                os.makedirs(self.index_dir, exist_ok=True)
                with open(model_cache_path, "w", encoding="utf-8") as f:
                    f.write(chosen_model)
            return emb
        except Exception:
            return None
