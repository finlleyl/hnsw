# hnsw

`github.com/finlleyl/hnsw` is an embedded, in-memory approximate nearest-neighbour index for
float32 embeddings under cosine distance. It is pure Go, uses only the standard library, and
all methods are safe for concurrent use. There is no cgo, unsafe code, background goroutine,
or external service.

The index supports string, signed and unsigned integer, and 16-byte array keys, including
named versions of those types. Vectors are validated, copied and normalized on Add and Search.

## Install

Requires Go 1.24 or later:

```sh
go get github.com/finlleyl/hnsw@v0.9.0
```

Pin a released tag, not `@main`.

## Example

<!-- readme:start -->
```go
ix, err := hnsw.New[string](3, hnsw.Options{})
if err != nil {
	log.Fatal(err)
}
if err := ix.Add("first", []float32{1, 0, 0}); err != nil {
	log.Fatal(err)
}
if err := ix.Add("second", []float32{0, 1, 0}); err != nil {
	log.Fatal(err)
}

results, err := ix.Search([]float32{1, 0, 0}, 1, hnsw.SearchOptions{})
if err != nil {
	log.Fatal(err)
}
fmt.Printf("%s %.1f\n", results[0].Key, results[0].Distance)
```
<!-- readme:end -->

Output:

```text
first 0.0
```

The complete runnable example with imports is in [`example_test.go`](example_test.go). CI runs
the example and checks that this README fragment matches it exactly.

## API and defaults

`New[K](dim, Options{})` creates an index with fixed dimension `dim`. Zero options use:

| Option | Default | Meaning |
|---|---:|---|
| `M` | 16 | Links per node on upper layers; layer 0 uses 2M |
| `EfConstruction` | 200 | Build-time search beam |
| `Ef` | 320 | Default query-time search beam |
| `Seed` | 0 | Deterministic level draws for a fixed operation order |

`Add` inserts or replaces a key and returns an error for a wrong dimension, NaN, Inf or a zero
vector. Re-adding the same key and vector is a no-op. Exact duplicates and vectors within
cosine distance 1e-6 share a node; all their keys remain searchable.

`Search(query, k, SearchOptions{})` returns up to k results, nearest first. Use
`SearchOptions{Ef: n}` to override the beam for one query. A larger ef usually improves recall
and costs more time. An empty index returns no results. Fewer than k results are possible when
there are fewer live keys, a node is unreachable, or the tombstone walk budget stops a search;
the latter increments `Stats().BudgetStops`. Tie order is unspecified.

`Delete`, `Contains`, `Len`, `Keys` and `Stats` complete the API. `Keys` runs its loop body
without an index lock, so the body may call other methods. Ordinary invalid input returns an
error; match sentinel errors with `errors.Is`.

All methods are safe for concurrent use. The contract is per key: after Add returns, Contains
sees the key and Search returns it subject to recall; after Delete returns, later searches do
not return it. No multi-key snapshot is promised.

## Persistence and durability

- `WriteTo` and `Load` work with `io.Writer` and `io.Reader`.
- `SaveFile` and `LoadFile` provide file persistence. SaveFile writes and syncs a temporary
  file in the same directory, then atomically renames it over the destination.
- Load validates the complete graph before returning an index. A failed Load returns no index.
- The file includes tombstones and is not compatible with coder/hnsw's encoding.

SaveFile is crash-atomic: the path contains the old complete file or the new complete file.
There is **no WAL**. Changes after the last successful save are lost on a crash. Keep a system
of record and replay it after recovery. Add and Delete are idempotent; `Keys` can be used to
reconcile a saved index with the source of truth.

Add, Delete and WriteTo block while Compact or another writer is running. Searches continue
during Compact and WriteTo. A Writer passed to WriteTo must not call Add, Delete, Compact or
WriteTo on the same index.

## Deletion, compaction and erasure

Delete removes the key immediately but leaves a tombstone: its embedding remains in RAM and in
later saves because the graph still traverses it. Graph space is reclaimed only by Compact.

Compact rebuilds the graph from live nodes. Searches continue on the old graph; Add, Delete and
WriteTo block until the swap. Cancelling its context discards the work without changing the
index. Peak memory is approximately old size plus live size. An active `Keys` iterator can keep
the old graph alive until it ends.

Run Compact when `Stats().Deleted > Stats().Nodes/2` or `Stats().BudgetStops` grows. There is no
background compaction goroutine.

**Erasure:** deleting a key does not erase its embedding. To remove it from memory and the next
snapshot, call Delete, then Compact, then save the index. If several keys share a vector, the
vector remains until all those keys are deleted. Manage older snapshots or backups according to
the same retention requirements.

## Memory and performance

At M=16 with uint64 keys, estimated live heap per vector is approximately:

```text
4*dimension + 226 bytes
```

Growth slack, string keys and aliases add memory. For example, the Nightly measurement of
1,000,000 vectors at d=768 recorded about 3310 bytes per vector on darwin/arm64. Measurements
for other dimensions and datasets are in `docs/measurements`.

Go's default GC target can allow roughly twice the live heap. Set `GOMEMLIMIT` below the
service or container limit, leaving room for non-index data and the old-plus-live peak during
Compact. Large builds and compactions can take many minutes and currently block writers.

Real-embedding recall was measured on 999000 DBpedia vectors with 1000 held-out queries, M=16,
EfConstruction=200 and ef=320:

| d | Recall@10 |
|---:|---:|
| 768 | .9911 |
| 1536 | .9911 |
| 3072 | .9913 |

These are measurements from one dataset and machine, not a guarantee for every workload. The
index is in RAM; mmap operation, payloads, filtered search, custom metrics and quantization are
outside the current scope.

## Migrating from coder/hnsw

| coder/hnsw | This package |
|---|---|
| `hnsw.NewGraph[K]()` | `hnsw.New[K](dim, hnsw.Options{})` |
| `g.Add(hnsw.MakeNode(key, vector))` | `ix.Add(key, vector)`; check the returned error |
| `g.Search(query, k)` | `ix.Search(query, k, hnsw.SearchOptions{})` |
| `g.EfSearch = n` | `Options.Ef` for the default or `SearchOptions.Ef` per query |
| `g.Delete(key)` | `ix.Delete(key)`; both return whether the key existed |
| `g.Lookup(key)` | No vector lookup; keep vectors in the system of record |
| `g.Export` / `g.Import` | `ix.WriteTo` / `hnsw.Load` |
| `SavedGraph` | `SaveFile` / `LoadFile`; formats are incompatible |
| Custom `Distance` | Not supported; this package is cosine-only |
| External `sync.RWMutex` | Remove it; all methods here are concurrency-safe |

There is no coder/hnsw file importer. Rebuild the index from source vectors. M and Seed are
configurable; the level multiplier is fixed at 1/ln(M). Duplicate vectors may share one node
instead of producing independent graph nodes.

## Compatibility and measurements

The file format is **v1**, frozen at `v0.9.0`. All v1.x releases read and write that format;
downgrading is unsupported. The Go API follows semantic versioning, and merged fixes are
tagged within seven days.

Recorded gates:

| Gate | Subject |
|---|---|
| [G1](docs/measurements/g1.md) | Split-writer latency |
| [G2](docs/measurements/g2.md) | Near-duplicate handling |
| [G3](docs/measurements/g3.md) | Tombstone walk budget |
| [G4](docs/measurements/g4.md) | amd64 kernels and recall-at-QPS |
| [G5](docs/measurements/g5.md) | Real-embedding recall and compaction |

## License

Apache-2.0. See [LICENSE](LICENSE).
