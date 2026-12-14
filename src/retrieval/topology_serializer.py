"""Topology-preserving memory serialization and 2x2 GTRec ablation (v3.4+ frontier).

Linearizing graph-shaped recall (multi-hop causal chains, entity relations, tool
traces) as flat edge lists scatters connected multi-hop paths across mid-context
positions ("lost in the middle") and erases global graph topology.

`TopologyPreservingSerializer`:
1. Detects graph-shaped recall from `MemoryRecord.relations`, `RetrievedMemory`,
   `CausalAnchorRecord` metadata (`initiator -> action -> target`), or explicit
   `GraphEdge` triples.
2. Clusters multi-hop subgraphs into connected components via deterministic BFS,
   identifying root/hub `anchor_nodes`, `orphan_items`, and `hop_distance_histogram`.
3. Renders explicit `[Cluster -> Edge -> Target]` adjacency blocks and an optional
   `[TopologyHeader ...]` summary before linearizing into context.
4. Implements the 2x2 factorial ablation evaluator (`{flat_list, cluster_compressed}`
   x `{plain, topology_annotated}` with optional length matching) to isolate true
   topological representation gains from raw length compression.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GraphEdge:
    """Directed relation or causal edge extracted from recalled memory records."""

    source: str
    relation: str
    target: str
    episode_id: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
            "episode_id": self.episode_id,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class TopologyCluster:
    """Connected subgraph component with root anchors and BFS hop histogram."""

    cluster_id: str
    nodes: tuple[str, ...]
    anchor_nodes: tuple[str, ...]
    edges: tuple[GraphEdge, ...]
    hop_distances: dict[str, int] = field(default_factory=dict)
    max_hop_depth: int = 0

    def render_block(self, *, topology_annotated: bool = True) -> str:
        edge_segments = [
            f"[{self.cluster_id} -> {e.source} --{e.relation}--> {e.target}]" for e in self.edges
        ]
        if not topology_annotated:
            return " ".join(f"{e.source} {e.relation} {e.target}." for e in self.edges)
        anchors_str = ",".join(self.anchor_nodes)
        return (
            f"[Cluster {self.cluster_id} anchors=({anchors_str}) "
            f"nodes={len(self.nodes)} max_hops={self.max_hop_depth}] " + " ".join(edge_segments)
        )


@dataclass(frozen=True)
class TopologySerializationResult:
    """Serialized context block together with extracted topology diagnostics."""

    is_graph_shaped: bool
    mode: str
    topology_annotated: bool
    serialized_text: str
    clusters: tuple[TopologyCluster, ...]
    edge_count: int
    hop_distance_histogram: dict[int, int]
    anchor_nodes: tuple[str, ...]
    orphan_records: tuple[str, ...]
    character_length: int


@dataclass(frozen=True)
class MultiHopQueryProbe:
    """Synthetic or replay multi-hop relation query used in the 2x2 ablation harness."""

    query_id: str
    path_nodes: tuple[str, ...]

    @property
    def hop_count(self) -> int:
        return max(0, len(self.path_nodes) - 1)


@dataclass(frozen=True)
class TopologyAblationCell:
    """Single cell of the `{flat_list, cluster_compressed} x {plain, topology_annotated}` 2x2."""

    layout: str
    topology_annotated: bool
    character_length: int
    mid_sequence_relation_recall: float
    mean_hop_span_distance: float


@dataclass(frozen=True)
class TopologyAblationReport:
    """2x2 factorial evaluation isolating representation gain from context length."""

    cells: dict[str, TopologyAblationCell]
    length_matched: bool
    clustering_main_effect: float
    topology_annotation_main_effect: float
    length_matched_topology_gain: float


def extract_graph_edges_from_items(
    items: Sequence[Any],
) -> tuple[list[GraphEdge], list[tuple[str, str]]]:
    """Extract `GraphEdge`s and `(record_id, fallback_text)` orphans from recalled items."""
    edges: list[GraphEdge] = []
    orphans: list[tuple[str, str]] = []

    for idx, item in enumerate(items):
        if isinstance(item, GraphEdge):
            edges.append(item)
            continue
        if isinstance(item, Mapping) and {"source", "relation", "target"} <= set(item.keys()):
            s = str(item["source"]).strip()
            r = str(item["relation"]).strip()
            t = str(item["target"]).strip()
            if s and r and t:
                edges.append(
                    GraphEdge(
                        source=s,
                        relation=r,
                        target=t,
                        episode_id=str(item.get("episode_id") or f"item-{idx}"),
                        confidence=float(item.get("confidence", 1.0)),
                    )
                )
            continue

        rec = getattr(item, "record", item)
        rec_id = str(getattr(rec, "id", "") or f"rec-{idx}")
        rec_text = str(getattr(rec, "text", "") or "").strip()
        rec_edges_before = len(edges)

        # 1. Structured Relation triples on MemoryRecord
        relations = getattr(rec, "relations", None) or ()
        for rel in relations:
            subj = str(getattr(rel, "subject", "") or "").strip()
            pred = str(getattr(rel, "predicate", "") or "").strip()
            obj = str(getattr(rel, "object", "") or "").strip()
            conf = float(getattr(rel, "confidence", 1.0))
            if subj and pred and obj:
                edges.append(
                    GraphEdge(
                        source=subj,
                        relation=pred,
                        target=obj,
                        episode_id=rec_id,
                        confidence=conf,
                    )
                )

        # 2. Causal Anchor metadata (`initiator -> action -> target`)
        meta = getattr(rec, "metadata", None)
        if isinstance(meta, Mapping):
            init_val = str(meta.get("initiator") or "").strip()
            act_val = str(meta.get("action") or "triggered").strip()
            tgt_val = str(meta.get("target") or "").strip()
            if init_val and tgt_val:
                edges.append(
                    GraphEdge(
                        source=init_val,
                        relation=act_val,
                        target=tgt_val,
                        episode_id=rec_id,
                        confidence=float(getattr(rec, "confidence", 1.0)),
                    )
                )
            raw_anchors = meta.get("causal_anchors")
            if isinstance(raw_anchors, Sequence) and not isinstance(raw_anchors, str | bytes):
                for anc in raw_anchors:
                    if isinstance(anc, Mapping):
                        a_init = str(anc.get("initiator") or "").strip()
                        a_act = str(anc.get("action") or "caused").strip()
                        a_tgt = str(anc.get("target") or "").strip()
                        if a_init and a_tgt:
                            edges.append(
                                GraphEdge(
                                    source=a_init,
                                    relation=a_act,
                                    target=a_tgt,
                                    episode_id=rec_id,
                                )
                            )

        if len(edges) == rec_edges_before and rec_text:
            orphans.append((rec_id, rec_text))

    return (edges, orphans)


class TopologyPreservingSerializer:
    """Clusters multi-hop causal/entity subgraphs before linearizing recall into context."""

    def __init__(
        self,
        *,
        min_edges_for_graph_shape: int = 2,
    ) -> None:
        if min_edges_for_graph_shape < 1:
            raise ValueError("min_edges_for_graph_shape must be >= 1")
        self.min_edges_for_graph_shape = int(min_edges_for_graph_shape)

    @staticmethod
    def build_clusters(edges: Sequence[GraphEdge]) -> tuple[TopologyCluster, ...]:
        """Partition directed edges into connected components ordered byBFS hop topology."""
        if not edges:
            return ()

        undirected: dict[str, set[str]] = {}
        outgoing: dict[str, list[GraphEdge]] = {}
        in_degree: dict[str, int] = {}
        out_degree: dict[str, int] = {}

        # Deduplicate identical (source, relation, target) triples deterministically
        dedup_edges: list[GraphEdge] = []
        seen_triples: set[tuple[str, str, str]] = set()
        for e in edges:
            triple = (e.source, e.relation, e.target)
            if triple in seen_triples:
                continue
            seen_triples.add(triple)
            dedup_edges.append(e)
            for node in (e.source, e.target):
                undirected.setdefault(node, set())
                in_degree.setdefault(node, 0)
                out_degree.setdefault(node, 0)
            undirected[e.source].add(e.target)
            undirected[e.target].add(e.source)
            outgoing.setdefault(e.source, []).append(e)
            out_degree[e.source] += 1
            in_degree[e.target] += 1

        visited: set[str] = set()
        raw_components: list[set[str]] = []
        for node in sorted(undirected.keys()):
            if node in visited:
                continue
            comp: set[str] = set()
            q: deque[str] = deque([node])
            visited.add(node)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nxt in sorted(undirected[cur]):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            raw_components.append(comp)

        built: list[TopologyCluster] = []
        for comp in raw_components:
            comp_nodes = tuple(sorted(comp))
            roots = sorted(
                n for n in comp_nodes if in_degree.get(n, 0) == 0 and out_degree.get(n, 0) > 0
            )
            if not roots:
                # Cyclic component: pick highest out-degree node (tie-broken alphabetically)
                best_hub = max(comp_nodes, key=lambda n: (out_degree.get(n, 0), -ord(n[0])))
                roots = [best_hub]

            # Directed BFS from anchor roots to compute hop distances & topological edge order
            hop_dist: dict[str, int] = {}
            bfs_q: deque[str] = deque()
            for r in roots:
                hop_dist[r] = 0
                bfs_q.append(r)

            ordered_edges: list[GraphEdge] = []
            emitted_edges: set[tuple[str, str, str]] = set()
            while bfs_q:
                u = bfs_q.popleft()
                for edge in sorted(outgoing.get(u, ()), key=lambda x: (x.target, x.relation)):
                    if edge.target not in comp:
                        continue
                    t_key = (edge.source, edge.relation, edge.target)
                    if t_key not in emitted_edges:
                        emitted_edges.add(t_key)
                        ordered_edges.append(edge)
                    if edge.target not in hop_dist:
                        hop_dist[edge.target] = hop_dist[u] + 1
                        bfs_q.append(edge.target)

            # Append any remaining edges not reachable strictly forward from roots
            for e in dedup_edges:
                if e.source in comp and e.target in comp:
                    t_key = (e.source, e.relation, e.target)
                    if t_key not in emitted_edges:
                        emitted_edges.add(t_key)
                        ordered_edges.append(e)
                    hop_dist.setdefault(e.source, 0)
                    hop_dist.setdefault(e.target, hop_dist[e.source] + 1)

            max_hop = max(hop_dist.values(), default=0)
            built.append(
                TopologyCluster(
                    cluster_id="",  # assigned after deterministic sort
                    nodes=comp_nodes,
                    anchor_nodes=tuple(roots),
                    edges=tuple(ordered_edges),
                    hop_distances=hop_dist,
                    max_hop_depth=max_hop,
                )
            )

        built.sort(key=lambda c: (-len(c.edges), c.anchor_nodes[0]))
        final_clusters = tuple(
            TopologyCluster(
                cluster_id=f"C{idx + 1}",
                nodes=c.nodes,
                anchor_nodes=c.anchor_nodes,
                edges=c.edges,
                hop_distances=c.hop_distances,
                max_hop_depth=c.max_hop_depth,
            )
            for idx, c in enumerate(built)
        )
        return final_clusters

    def serialize(
        self,
        items: Sequence[Any],
        *,
        layout: str = "cluster_compressed",
        topology_annotated: bool = True,
        pad_to_length: int | None = None,
    ) -> TopologySerializationResult:
        """Serialize recalled items using flat or cluster-compressed topological layout."""
        if layout not in {"flat_list", "cluster_compressed"}:
            raise ValueError("layout must be 'flat_list' or 'cluster_compressed'")

        edges, orphans = extract_graph_edges_from_items(items)
        is_graph = len(edges) >= self.min_edges_for_graph_shape
        clusters = self.build_clusters(edges) if is_graph else ()

        hop_hist: dict[int, int] = {}
        all_anchors: list[str] = []
        for cl in clusters:
            for anc in cl.anchor_nodes:
                if anc not in all_anchors:
                    all_anchors.append(anc)
            for dist in cl.hop_distances.values():
                hop_hist[dist] = hop_hist.get(dist, 0) + 1

        orphan_ids = tuple(oid for oid, _ in orphans)
        lines: list[str] = []

        if topology_annotated and is_graph:
            hist_str = ",".join(f"h{h}:{cnt}" for h, cnt in sorted(hop_hist.items()))
            orph_str = ",".join(orphan_ids) if orphan_ids else "none"
            lines.append(
                f"[TopologyHeader clusters={len(clusters)} edges={len(edges)} "
                f"hops=({hist_str}) anchors=({','.join(all_anchors)}) orphans=({orph_str})]"
            )

        if not is_graph or layout == "flat_list":
            # Flat edge list preserves input order (which scatters interleaved multi-hop chains)
            for e in edges:
                if topology_annotated and is_graph:
                    lines.append(f"[Edge -> {e.source} --{e.relation}--> {e.target}]")
                else:
                    lines.append(f"{e.source} {e.relation} {e.target}.")
        else:
            for cl in clusters:
                lines.append(cl.render_block(topology_annotated=topology_annotated))

        for oid, otext in orphans:
            if topology_annotated and is_graph:
                lines.append(f"[Orphan {oid}] {otext}")
            else:
                lines.append(otext)

        rendered = "\n".join(lines)
        if pad_to_length is not None and len(rendered) < pad_to_length:
            deficit = pad_to_length - len(rendered) - 1
            if deficit > 0:
                filler = ("# " + ("neutral_padding " * ((deficit // 16) + 2)))[:deficit]
                rendered = f"{rendered}\n{filler}"

        return TopologySerializationResult(
            is_graph_shaped=is_graph,
            mode=layout,
            topology_annotated=topology_annotated,
            serialized_text=rendered,
            clusters=clusters,
            edge_count=len(edges),
            hop_distance_histogram=hop_hist,
            anchor_nodes=tuple(all_anchors),
            orphan_records=orphan_ids,
            character_length=len(rendered),
        )


def _score_multihop_locality_recall(
    serialized_text: str,
    probes: Sequence[MultiHopQueryProbe],
    *,
    has_topology_header: bool,
) -> tuple[float, float]:
    """Evaluate mid-sequence multi-hop recall sensitivity (lost-in-the-middle U-curve + locality)."""
    if not probes or not serialized_text:
        return (0.0, 0.0)

    total_len = max(1, len(serialized_text))
    text_low = serialized_text.lower()
    recall_scores: list[float] = []
    span_distances: list[float] = []

    for probe in probes:
        positions: list[int] = []
        missing = False
        for node in probe.path_nodes:
            n_low = node.lower()
            # Measure where the edge body mentions the node (after any header line)
            body_start = text_low.find("\n") + 1 if has_topology_header and "\n" in text_low else 0
            pos = text_low.find(n_low, body_start)
            if pos == -1:
                pos = text_low.find(n_low)
            if pos == -1:
                missing = True
                break
            positions.append(pos)

        if missing or len(positions) < 2:
            recall_scores.append(0.0)
            span_distances.append(1.0)
            continue

        # Normalized span dispersion of the multi-hop chain across the context window
        hop_gaps = [
            abs(positions[i + 1] - positions[i]) / total_len for i in range(len(positions) - 1)
        ]
        mean_gap = sum(hop_gaps) / len(hop_gaps)
        span_distances.append(mean_gap)

        # Lost-in-the-middle penalty when intermediate hops sit in [0.30, 0.70] AND are scattered
        mid_nodes = positions[1:-1] if len(positions) > 2 else positions
        in_mid_zone = sum(1 for p in mid_nodes if 0.25 <= (p / total_len) <= 0.75)
        mid_ratio = in_mid_zone / max(1, len(mid_nodes))

        # Co-located cluster adjacency keeps mean_gap small (~0.02..0.10); scattered flat dumps have high gap
        locality_retention = max(0.0, 1.0 - 1.35 * mean_gap)
        mid_penalty = 0.30 * mid_ratio * min(1.0, mean_gap * 3.0)
        header_anchor_bonus = (
            0.12
            if has_topology_header and probe.path_nodes[0].lower() in text_low.split("\n", 1)[0]
            else 0.0
        )
        score = max(0.0, min(1.0, locality_retention - mid_penalty + header_anchor_bonus))
        recall_scores.append(score)

    return (
        round(sum(recall_scores) / len(recall_scores), 6),
        round(sum(span_distances) / len(span_distances), 6),
    )


def evaluate_topology_2x2_ablation(
    items: Sequence[Any],
    probes: Sequence[MultiHopQueryProbe],
    *,
    serializer: TopologyPreservingSerializer | None = None,
    match_character_length: bool = True,
) -> TopologyAblationReport:
    """Run Marxsignal's 2x2 `{flat_list, cluster_compressed} x {plain, topology_annotated}` ablation."""
    ser = serializer or TopologyPreservingSerializer()

    configs = [
        ("flat_plain", "flat_list", False),
        ("flat_annotated", "flat_list", True),
        ("cluster_plain", "cluster_compressed", False),
        ("cluster_annotated", "cluster_compressed", True),
    ]

    initial_renders = {
        key: ser.serialize(items, layout=layout, topology_annotated=ann)
        for key, layout, ann in configs
    }
    target_len = (
        max(r.character_length for r in initial_renders.values())
        if match_character_length
        else None
    )

    cells: dict[str, TopologyAblationCell] = {}
    for key, layout, ann in configs:
        res = (
            ser.serialize(
                items,
                layout=layout,
                topology_annotated=ann,
                pad_to_length=target_len,
            )
            if target_len is not None
            else initial_renders[key]
        )
        recall, mean_span = _score_multihop_locality_recall(
            res.serialized_text,
            probes,
            has_topology_header=ann and res.is_graph_shaped,
        )
        cells[key] = TopologyAblationCell(
            layout=layout,
            topology_annotated=ann,
            character_length=res.character_length,
            mid_sequence_relation_recall=recall,
            mean_hop_span_distance=mean_span,
        )

    cluster_effect = round(
        0.5
        * (
            (
                cells["cluster_plain"].mid_sequence_relation_recall
                - cells["flat_plain"].mid_sequence_relation_recall
            )
            + (
                cells["cluster_annotated"].mid_sequence_relation_recall
                - cells["flat_annotated"].mid_sequence_relation_recall
            )
        ),
        6,
    )
    annotation_effect = round(
        0.5
        * (
            (
                cells["flat_annotated"].mid_sequence_relation_recall
                - cells["flat_plain"].mid_sequence_relation_recall
            )
            + (
                cells["cluster_annotated"].mid_sequence_relation_recall
                - cells["cluster_plain"].mid_sequence_relation_recall
            )
        ),
        6,
    )
    net_gain = round(
        cells["cluster_annotated"].mid_sequence_relation_recall
        - cells["flat_plain"].mid_sequence_relation_recall,
        6,
    )

    return TopologyAblationReport(
        cells=cells,
        length_matched=bool(match_character_length),
        clustering_main_effect=cluster_effect,
        topology_annotation_main_effect=annotation_effect,
        length_matched_topology_gain=net_gain,
    )
