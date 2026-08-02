"""FalkorDB implementation of PyG's GraphStore abstract class."""

from __future__ import annotations

import copy
import warnings
from typing import Dict, List, Optional, Tuple

import torch
from torch_geometric.data.graph_store import EdgeAttr, EdgeLayout, GraphStore

from .utils import NodeIDMapper, build_edge_query, build_node_ids_query

EdgeType = Tuple[str, str, str]
EdgeTensors = Tuple[torch.Tensor, torch.Tensor]


class FalkorDBGraphStore(GraphStore):
    """A PyG :class:`~torch_geometric.data.GraphStore` backed by FalkorDB.

    Edges are fetched on first access via Cypher queries and then cached
    locally so that subsequent calls do not round-trip to the database.

    Args:
        graph: A ``falkordb.Graph`` instance (the result of
            ``FalkorDB(...).select_graph(name)``).
        node_type_to_label: Optional mapping from PyG node type strings to
            FalkorDB node labels.  Defaults to the identity mapping.
        edge_type_to_rel: Optional mapping from PyG edge type triples
            ``(src_type, rel_type, dst_type)`` to FalkorDB relationship type
            strings.  Defaults to using the middle element of the triple.
        read_only: Issue reads with ``GRAPH.RO_QUERY`` so they can be served
            by a replica.  Set to ``False`` for servers without RO_QUERY.
    """

    def __init__(
        self,
        graph,
        node_type_to_label: Optional[Dict[str, str]] = None,
        edge_type_to_rel: Optional[Dict[EdgeType, str]] = None,
        read_only: bool = True,
    ) -> None:
        super().__init__()
        self._graph = graph
        self._node_type_to_label: Dict[str, str] = node_type_to_label or {}
        self._edge_type_to_rel: Dict[EdgeType, str] = edge_type_to_rel or {}
        self._read_only = read_only

        self._edge_index_cache: Dict[
            Tuple[EdgeType, EdgeLayout], Tuple[EdgeTensors, EdgeAttr]
        ] = {}
        # Cache: node_type -> NodeIDMapper
        self._id_mappers: Dict[str, NodeIDMapper] = {}
        # Registered edge attrs (populated by put_edge_index or discovered lazily)
        self._edge_attrs: Dict[EdgeType, EdgeAttr] = {}
        # Per-edge-type count of edges dropped during ID remapping
        self.dropped_edges: Dict[EdgeType, int] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _execute(self, query: str, **kwargs):
        """Run a read-only Cypher query against FalkorDB.

        Falls back to ``query`` when the handle predates ``ro_query`` (or is a
        stand-in that does not implement it), so a caller-supplied graph from an
        older client degrades instead of raising ``AttributeError`` mid-epoch.
        """
        if self._read_only:
            ro_query = getattr(self._graph, "ro_query", None)
            if ro_query is not None:
                return ro_query(query, **kwargs)
            warnings.warn(
                "The supplied FalkorDB graph handle has no ro_query(); falling "
                "back to query(). Reads will not be servable by a replica. "
                "Upgrade the falkordb client or pass read_only=False to silence "
                "this.",
                stacklevel=3,
            )
            self._read_only = False
        return self._graph.query(query, **kwargs)

    def _label(self, node_type: str) -> str:
        """Resolve a PyG node type to a FalkorDB label."""
        return self._node_type_to_label.get(node_type, node_type)

    def _rel_type(self, edge_type: EdgeType) -> str:
        """Resolve a PyG edge type triple to a FalkorDB relationship type."""
        return self._edge_type_to_rel.get(edge_type, edge_type[1])

    def _get_or_build_mapper(self, node_type: str) -> NodeIDMapper:
        """Return (and cache) the NodeIDMapper for *node_type*."""
        if node_type not in self._id_mappers:
            label = self._label(node_type)
            result = self._execute(build_node_ids_query(label))
            ids = [int(row[0]) for row in result.result_set]
            self._id_mappers[node_type] = NodeIDMapper(ids)
        return self._id_mappers[node_type]

    def id_mapper(self, node_type: str) -> NodeIDMapper:
        """Return the :class:`NodeIDMapper` for *node_type*, building it lazily.

        Use this to translate between FalkorDB internal node IDs and the
        contiguous PyG indices the model sees.
        """
        return self._get_or_build_mapper(node_type)

    def _fetch_edge_index(self, edge_type: EdgeType) -> EdgeTensors:
        """Query FalkorDB and return a COO edge index remapped to PyG indices."""
        src_type, _, dst_type = edge_type
        rel = self._rel_type(edge_type)
        src_label = self._label(src_type)
        dst_label = self._label(dst_type)

        result = self._execute(build_edge_query(src_label, rel, dst_label))

        src_mapper = self._get_or_build_mapper(src_type)
        dst_mapper = self._get_or_build_mapper(dst_type)

        new_src, new_dst = [], []
        total = 0
        for row in result.result_set:
            total += 1
            ps = src_mapper.falkor_to_pyg(int(row[0]))
            pd = dst_mapper.falkor_to_pyg(int(row[1]))
            if ps is not None and pd is not None:
                new_src.append(ps)
                new_dst.append(pd)

        dropped = total - len(new_src)
        self.dropped_edges[edge_type] = dropped
        if dropped:
            warnings.warn(
                f"{dropped} of {total} {edge_type} edges referenced nodes "
                f"outside the :{src_label}/:{dst_label} ID maps and were "
                f"dropped. This usually means the relationship also connects "
                f"other labels than the ones in the edge type.",
                stacklevel=2,
            )
        elif total == 0:
            warnings.warn(
                f"No edges matched {edge_type} "
                f"(:{src_label})-[:{rel}]->(:{dst_label}). Registering an empty "
                f"edge type — check the relationship type and label spellings.",
                stacklevel=2,
            )

        src_t = torch.tensor(new_src, dtype=torch.long)
        dst_t = torch.tensor(new_dst, dtype=torch.long)
        return src_t, dst_t

    def _size_for(self, edge_type: EdgeType) -> Tuple[int, int]:
        """Return ``(num_src_nodes, num_dst_nodes)`` for *edge_type*."""
        src_type, _, dst_type = edge_type
        return (
            self._get_or_build_mapper(src_type).num_nodes,
            self._get_or_build_mapper(dst_type).num_nodes,
        )

    # ------------------------------------------------------------------
    # Public cache management
    # ------------------------------------------------------------------

    def clear_cache(self, edge_type: Optional[EdgeType] = None) -> None:
        """Drop cached topology so the next access re-reads from FalkorDB.

        Cleared edge types must be fetched again before building a PyG loader.
        Use the no-argument form after adding or removing nodes: it also drops
        the node ID mappers. Clearing a single edge type keeps those mappers.
        """
        if edge_type is None:
            self._edge_index_cache.clear()
            self._edge_attrs.clear()
            self._id_mappers.clear()
            self.dropped_edges.clear()
            return
        self._evict_edge_type(edge_type)

    def _evict_edge_type(self, edge_type: EdgeType) -> bool:
        keys = [key for key in self._edge_index_cache if key[0] == edge_type]
        for key in keys:
            del self._edge_index_cache[key]
        self._edge_attrs.pop(edge_type, None)
        self.dropped_edges.pop(edge_type, None)
        return bool(keys)

    # ------------------------------------------------------------------
    # GraphStore abstract method implementations
    # ------------------------------------------------------------------

    def _put_edge_index(self, edge_index: EdgeTensors, edge_attr: EdgeAttr) -> bool:
        """Replace an edge type's cached topology without writing to FalkorDB."""
        et = edge_attr.edge_type
        attr = copy.copy(edge_attr)
        if attr.size is None:
            # A missing size truncates the CSC colptr, silently dropping
            # trailing nodes that have no outgoing edges.
            attr.size = self._size_for(et)
        self._evict_edge_type(et)
        self._edge_index_cache[(et, attr.layout)] = (edge_index, attr)
        self._edge_attrs[et] = attr
        return True

    def _edge_to_layout(
        self, attr: EdgeAttr, layout: EdgeLayout, store: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # PyG normally writes through put_edge_index, but a conversion is not
        # a topology replacement.
        row, col, perm = super()._edge_to_layout(attr, layout, store=False)
        if store and attr.layout != layout:
            converted = copy.copy(attr)
            converted.layout = layout
            if perm is not None:
                converted.is_sorted = False
            self._edge_index_cache[(attr.edge_type, layout)] = ((row, col), converted)
        return row, col, perm

    def _get_edge_index(self, edge_attr: EdgeAttr) -> Optional[EdgeTensors]:
        """Return a matching cached index, fetching COO from FalkorDB on a miss."""
        et = edge_attr.edge_type
        layout = edge_attr.layout
        key = (et, layout)

        if key not in self._edge_index_cache:
            if layout != EdgeLayout.COO:
                return None

            # A fresh fetch supersedes any locally cached compressed layout.
            self._evict_edge_type(et)
            edge_index = self._fetch_edge_index(et)
            attr = EdgeAttr(edge_type=et, layout=layout, size=self._size_for(et))
            self._edge_index_cache[key] = (edge_index, attr)
            self._edge_attrs[et] = attr

        edge_index, attr = self._edge_index_cache[key]
        if edge_attr.size is not None and edge_attr.size != attr.size:
            return None
        if layout == EdgeLayout.COO and edge_attr.is_sorted and not attr.is_sorted:
            return None
        return edge_index

    def _remove_edge_index(self, edge_attr: EdgeAttr) -> bool:
        """Evict a cached edge index.

        This is cache eviction, not a database delete: a subsequent get will
        re-read the relationship from FalkorDB.
        """
        return self._evict_edge_type(edge_attr.edge_type)

    def get_all_edge_attrs(self) -> List[EdgeAttr]:
        """Return all registered :class:`~torch_geometric.data.EdgeAttr` objects.

        Copies are returned so that callers mutating them cannot corrupt the
        registry.
        """
        return [copy.copy(attr) for attr in self._edge_attrs.values()]
