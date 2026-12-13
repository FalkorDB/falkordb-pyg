# falkordb-pyg

[![PyPI version](https://img.shields.io/pypi/v/falkordb-pyg.svg)](https://pypi.org/project/falkordb-pyg/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)

**PyTorch Geometric Remote Backend for FalkorDB** — train GNNs directly on graphs stored in FalkorDB, without loading the entire graph into memory.

## What is it?

`falkordb-pyg` implements PyG's [Remote Backend interface](https://pytorch-geometric.readthedocs.io/en/latest/advanced/remote.html) (`FeatureStore` + `GraphStore`) for [FalkorDB](https://www.falkordb.com/), a high-performance graph database built on Redis. Once connected, you can plug the backend directly into `NeighborLoader`, `LinkNeighborLoader`, and other standard PyG data loaders — no changes to your model or training code required.

**Key features:**
- Zero-copy lazy loading — features and topology are fetched on demand and cached locally
- Heterogeneous graph support (multiple node and edge types)
- Automatic FalkorDB → PyG node ID remapping (non-contiguous IDs handled transparently)
- Drop-in replacement for any other PyG remote backend

## Installation

> **Prerequisite:** PyTorch and PyTorch Geometric must be installed first.
> Follow the [PyTorch](https://pytorch.org/get-started/locally/) and
> [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
> installation guides for your platform and CUDA version.

```bash
pip install falkordb-pyg
```

Or install with PyTorch and PyG included (CPU-only defaults):

```bash
pip install 'falkordb-pyg[torch]'
```

> **Requires:** Python ≥ 3.10, PyTorch ≥ 2.0, PyTorch Geometric ≥ 2.4, FalkorDB Python client ≥ 1.0.

## Quick Start

### 1. Start FalkorDB

```bash
docker run -p 6379:6379 falkordb/falkordb:latest
```

### 2. Load data into FalkorDB

```python
from falkordb import FalkorDB

db = FalkorDB(host="localhost", port=6379)
graph = db.select_graph("papers")

# Create nodes with features and labels
graph.query("CREATE (:paper {x: [1.0, 0.0, 1.0], y: 0})")
graph.query("CREATE (:paper {x: [0.0, 1.0, 0.5], y: 1})")

# Create edges
graph.query(
    "MATCH (a:paper), (b:paper) WHERE ID(a) = 0 AND ID(b) = 1 CREATE (a)-[:cites]->(b)"
)
```

### 3. Create the remote backend

```python
from falkordb_pyg import get_remote_backend

feature_store, graph_store = get_remote_backend(
    host="localhost",
    port=6379,
    graph_name="papers",
)
```

### 4. Use with NeighborLoader

```python
from torch_geometric.loader import NeighborLoader
import torch

train_nodes = torch.tensor([0])

loader = NeighborLoader(
    data=(feature_store, graph_store),
    num_neighbors={("paper", "cites", "paper"): [10, 10]},
    batch_size=32,
    input_nodes=("paper", train_nodes),
)

for batch in loader:
    paper_x = batch["paper"].x
    paper_y = batch["paper"].y
    edge_index = batch["paper", "cites", "paper"].edge_index
    # ... forward pass, loss, backward ...
```

## API Reference

### `get_remote_backend`

```python
from falkordb_pyg import get_remote_backend

feature_store, graph_store = get_remote_backend(
    host="localhost",  # FalkorDB / Redis hostname
    port=6379,  # FalkorDB / Redis port
    graph_name="default",  # Graph name in FalkorDB
    node_type_to_label=None,  # Dict[str, str] — PyG type → FalkorDB label
    edge_type_to_rel=None,  # Dict[Tuple, str] — PyG edge triple → rel type
    dtypes=None,  # Map (PyG node type, property name) to a torch dtype
    read_only=True,  # Use GRAPH.RO_QUERY for reads
    graph=None,  # Reuse an existing graph handle
)
```

Returns a `(FalkorDBFeatureStore, FalkorDBGraphStore)` tuple.

Reads use `GRAPH.RO_QUERY` by default so a replica can serve them. Set
`read_only=False` if your server does not support that command.

For an authenticated or TLS connection, pass an existing graph handle:

```python
from falkordb import FalkorDB
from falkordb_pyg import get_remote_backend

db = FalkorDB(host=host, username=username, password=password, ssl=True)
feature_store, graph_store = get_remote_backend(graph=db.select_graph("papers"))
```

Both stores share the supplied handle; `host`, `port`, and `graph_name` are
ignored when `graph` is provided.

Database labels, relationship types, and feature property names must be
non-empty strings without backticks or null characters. Names containing spaces
or hyphens are supported.

---

### `FalkorDBFeatureStore`

Implements [`torch_geometric.data.FeatureStore`](https://pytorch-geometric.readthedocs.io/en/latest/modules/data.html#torch_geometric.data.FeatureStore).

| Method | Description |
|---|---|
| `get_tensor(group_name, attr_name, index=None)` | Fetch a node-feature tensor (lazy, cached) |
| `put_tensor(tensor, group_name, attr_name)` | Store a tensor in the local cache |
| `remove_tensor(group_name, attr_name)` | Remove a cached tensor |
| `get_tensor_size(group_name, attr_name)` | Return the full shape of a tensor |
| `get_all_tensor_attrs()` | List all registered `TensorAttr` objects |
| `clear_cache(group_name=None, attr_name=None)` | Evict feature tensors without changing the database |

Integer and boolean scalar properties now keep their type instead of being
converted to floats. Use `dtypes` to request a different tensor type.

**Constructor:**

```python
FalkorDBFeatureStore(
    graph,  # falkordb.Graph instance
    node_type_to_label=None,  # Optional Dict[str, str]
    dtypes=None,  # Map (PyG group name, property name) to a torch dtype
)
```

---

### `FalkorDBGraphStore`

Implements [`torch_geometric.data.GraphStore`](https://pytorch-geometric.readthedocs.io/en/latest/modules/data.html#torch_geometric.data.GraphStore).

| Method | Description |
|---|---|
| `get_edge_index(edge_type, layout=...)` | Fetch and cache a COO edge index from FalkorDB, or retrieve a cached layout |
| `put_edge_index(edge_index, edge_type, layout=...)` | Replace cached topology with a COO, CSR, or CSC index without writing to FalkorDB |
| `remove_edge_index(edge_type, layout=...)` | Evict all cached layouts for the given edge type without deleting relationships |
| `coo()`, `csr()`, `csc()` | View registered edge types in the requested layout using PyG conversion |
| `get_all_edge_attrs()` | List copies of the registered `EdgeAttr` objects |
| `id_mapper(node_type)` | Translate between FalkorDB node IDs and contiguous PyG indices |
| `clear_cache(edge_type=None)` | Clear an edge type, or clear all edge data and node ID mappings when called without arguments |

Pass `layout="coo"` to read and cache edges from FalkorDB. A direct CSR or CSC
lookup requires that layout to already be cached; use `csr(store=True)` or
`csc(store=True)` to cache a conversion first. If you specify a `size` on
lookup, it must match the stored dimensions. COO reads from FalkorDB are
not guaranteed to be sorted; requesting `is_sorted=True` requires a COO
index cached with that flag.

After clearing the cache, fetch the affected edge types again before creating a
new PyG loader. After adding or removing nodes, clear both `graph_store` and
`feature_store` with `clear_cache()` so remapped node indices still align with
their features.

The store warns if a fetch matches no edges or drops edges whose endpoints
cannot be mapped. `graph_store.dropped_edges[edge_type]` reports how many
edges were dropped when the cached COO index was fetched. Clearing, removing,
or replacing the cached topology removes its count until the next fetch.

**Constructor:**

```python
FalkorDBGraphStore(
    graph,  # falkordb.Graph instance
    node_type_to_label=None,  # Optional Dict[str, str]
    edge_type_to_rel=None,  # Optional Dict[Tuple[str,str,str], str]
)
```

---

### `FalkorDBTensorAttr`

A [`TensorAttr`](https://pytorch-geometric.readthedocs.io/en/latest/modules/data.html#torch_geometric.data.TensorAttr) subclass where `index` defaults to `None` instead of `UNSET`.

```python
from falkordb_pyg.feature_store import FalkorDBTensorAttr

attr = FalkorDBTensorAttr(group_name="paper", attr_name="x")
attr_indexed = FalkorDBTensorAttr(
    group_name="paper", attr_name="x", index=torch.tensor([0, 1, 2])
)
```

---

### `NodeIDMapper`

Bidirectional mapping between FalkorDB internal node IDs and contiguous 0-based PyG indices.

```python
from falkordb_pyg.utils import NodeIDMapper

mapper = NodeIDMapper(falkordb_ids=[100, 200, 300])
mapper.falkor_to_pyg(200)  # -> 1
mapper.pyg_to_falkor(1)  # -> 200
mapper.num_nodes  # -> 3
```

## Node ID Remapping

FalkorDB assigns internal integer IDs to nodes that may not be contiguous or start at zero. `falkordb-pyg` transparently builds a `NodeIDMapper` for each node type on first access, converting FalkorDB IDs to contiguous PyG indices. Edges referencing IDs not present in the mapper are silently dropped.

## Comparison with Kuzu PyG Integration

| Feature | Kuzu | FalkorDB |
|---|---|---|
| Database type | In-process embedded | Client-server (Redis-based) |
| Query language | Cypher | OpenCypher |
| PyG integration | Native `FeatureStore`/`GraphStore` | `falkordb-pyg` |
| Heterogeneous graphs | ✅ | ✅ |
| Lazy feature loading | ✅ | ✅ |
| Multi-host deployment | ❌ | ✅ |

## Examples

See [`examples/train_example.py`](examples/train_example.py) for a complete GraphSAGE training script.

## Contributing

Contributions are welcome! Please open an issue or pull request on [GitHub](https://github.com/FalkorDB/falkordb-pyg).

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Add tests for your changes
4. Run the test suite: `pytest tests/`
5. Submit a pull request

## License

MIT — see [LICENSE](LICENSE).