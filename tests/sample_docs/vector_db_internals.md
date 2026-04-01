# Vector Database Internals

Vector databases enable fast approximate nearest-neighbor (ANN) search over high-dimensional
embedding vectors. Understanding their internals helps you tune them for production workloads.

## Indexing Algorithms

### HNSW (Hierarchical Navigable Small Worlds)

HNSW builds a multi-layer proximity graph. The top layer contains few nodes with long-range edges;
lower layers add more nodes with shorter edges. Search traverses from top to bottom.

Key parameters:
- `M`: Number of bidirectional edges per node. Higher M → better recall, more memory, slower build.
- `ef_construction`: Size of dynamic candidate list during build. Higher → better recall, slower build.
- `ef_search`: Size of candidate list during query. Higher → better recall, slower query.

Typical values: `M=16`, `ef_construction=200`, `ef_search=100` for good recall/speed balance.

### IVF (Inverted File Index)

IVF partitions the vector space into `nlist` Voronoi cells using k-means clustering.
During search, only the `nprobe` nearest cells are scanned.

Parameters:
- `nlist`: Number of clusters. Rule of thumb: `sqrt(n_vectors)` for balanced partitions.
- `nprobe`: Cells to search at query time. Larger → better recall, slower.

IVF trains faster than HNSW for large datasets but recall degrades more with tight `nprobe` budgets.

### IVF-PQ (Product Quantization)

Product quantization compresses vectors by splitting them into `m` sub-vectors, each quantized
to one of 2^8 = 256 centroids. Reduces memory 4-32x with modest recall loss.

Best for: billion-scale datasets where memory cost of raw HNSW is prohibitive.

### DiskANN

DiskANN stores the index on SSD instead of RAM, enabling billion-scale ANN on a single machine.
Queries stream relevant graph edges from disk.

## Milvus Architecture

Milvus is a distributed vector database built on top of cloud-native components.

### Core Components

```
Client → Proxy → Query Coordinator
                  ├── Query Node (dense/sparse search)
                  ├── Query Node (dense/sparse search)
                  └── Query Node (dense/sparse search)
                  
         Data Coordinator
                  ├── Data Node (ingestion + WAL)
                  └── Data Node (ingestion + WAL)
                  
         Index Coordinator
                  └── Index Node (async index build)

Shared Storage: MinIO / S3 (segments, indexes)
Message Queue: Pulsar / Kafka (WAL, change stream)
Metadata Store: etcd (collection schemas, partition info)
```

### Collections and Partitions

A **collection** in Milvus is analogous to a table in a relational database.
**Partitions** allow physical sharding of data within a collection, useful for multi-tenancy
or time-based data isolation.

### Schema Design

Milvus supports rich schemas with multiple field types:

- `INT64`, `VARCHAR`, `FLOAT`, `BOOL`: Scalar fields for metadata filtering
- `FLOAT_VECTOR`: Dense embedding vector
- `SPARSE_FLOAT_VECTOR`: Sparse vector (e.g. from BM25)
- `JSON`: Dynamic metadata without fixed schema

### Hybrid Search

Milvus supports searching multiple vector fields simultaneously:

```python
results = collection.hybrid_search(
    reqs=[
        AnnSearchRequest(
            data=[dense_query_vec],
            anns_field="dense_vector",
            param={"metric_type": "COSINE", "ef": 200},
            limit=50,
        ),
        AnnSearchRequest(
            data=[sparse_query_vec],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=50,
        ),
    ],
    rerank=WeightedRanker(0.7, 1.0),  # sparse_weight, dense_weight
    limit=20,
    output_fields=["text", "doc_id", "section_path"],
)
```

`WeightedRanker` linearly combines normalized scores. `RRFRanker` uses reciprocal rank fusion.

## Performance Tuning

### Memory Management

Milvus uses a tiered memory hierarchy:
1. **Growing segment** (in memory): Receives new inserts, uses mmap for index.
2. **Sealed segment** (in memory or disk): Immutable, indexed.
3. **Historical segment** (on disk + S3): Older data, loaded on demand.

Configure `queryNode.mmap.mmapEnabled=true` and `queryNode.cache.cacheSize` appropriately.

### Index Build

Index builds happen asynchronously after segments are sealed.
Monitor with `collection.get_index_build_progress()`.
Do not query until index is built — you'll fall back to brute-force search.

### Filtering and Index Optimization

Boolean expressions like `doc_id == "x"` can short-circuit retrieval by filtering before ANN search
if the scalar index is built. Create a scalar index with:

```python
index_params.add_index(field_name="doc_id", index_type="Trie")
```

For numeric range filters, use `STL_SORT` or `INVERTED` index types.

## Zilliz Cloud

Zilliz Cloud is the managed Milvus service. Differences from self-hosted:

- Automatic scaling, backup, and upgrades
- Free tier: 1 cluster, 1 collection, up to 1M vectors
- Authentication: username + password or API key (not IAM)
- Endpoint: `https://<cluster-id>.api.gcp-us-west1.zilliztech.com`

Connection via pymilvus:

```python
from pymilvus import MilvusClient

client = MilvusClient(
    uri="https://<cluster>.api.gcp-us-west1.zilliztech.com",
    user="db_user",
    password="password",
    server_pem_path=None,  # TLS is handled by cloud
)
```
