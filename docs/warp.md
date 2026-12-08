# Pure Warp collision detection

The detector in [`python/fast_collision_warp.py`](../python/fast_collision_warp.py) implements approximate spatio-temporal top-four vertex-triangle and edge-edge proximity detection. GPU detection uses Warp kernels exclusively. NumPy builds fixed topology and a Morton query ordering once. The CUDA library and C++ oracle bridge are used only by the comparison benchmark.

## Use it

Run `uv sync --locked` from the repository. The locked environment uses Warp 1.20.0; Python 3.11 or newer is required. Add `python/` to `PYTHONPATH` when importing the detector from a solver.

```python
import warp as wp
from fast_collision_warp import WarpCollisionDetector

detector = WarpCollisionDetector(rest_positions, faces, query_radius=0.0075)
positions_gpu = wp.array(rest_positions, dtype=wp.vec3, device="cuda")

# Compile before capture, then start a fresh trajectory.
detector.encode(positions_gpu)
detector.reset()
with wp.ScopedCapture() as capture:
    detector.encode(positions_gpu)

# Update positions_gpu in place before each replay.
wp.capture_launch(capture.graph)

# Device outputs, ready for another kernel on the same stream:
# detector.counts[0], detector.vt_query, detector.vt_target
# detector.counts[1], detector.ee_query, detector.ee_target

# Optional synchronized readback:
vertex_triangle_pairs, edge_edge_pairs = detector.pairs()
```

`detect(numpy_positions)` uploads positions and returns NumPy pair arrays. `encode(device_positions)` enqueues detection without a host readback or synchronization. Buffers belong to the detector and are overwritten at the next detection. Use one instance per trajectory and stream. `reset()` clears results and temporal state and also works before replaying a previously captured graph.

Topology and query radius are fixed at construction. Device input must be a contiguous `wp.vec3` array with the original vertex count, on the detector's CUDA device, with finite coordinates. Host input is checked for nonfinite values. Metadata validation rejects incompatible arrays, gradients, and radius changes before launch. Discrete contact selection is not differentiable.

## Contact contract

- Return at most four distinct targets per vertex and per canonical edge owner.
- Preserve original face IDs. Assign undirected edge IDs by first occurrence while visiting faces and their three sides; expose this mapping as `detector.edges`.
- Emit edge pairs with the smaller original edge ID first.
- Exclude incident vertex-triangle and edge-edge pairs.
- Apply the benchmark's capped one-ring rule: the first eight neighbors in edge order define adjacency, and adjacent nonincident pairs are accepted only below distance `0.0024` in input coordinate units.
- Recompute distances against the current positions before emitting any cached contact.

The candidate search is approximate. It does not enumerate every pair within the radius, guarantee exact top-four recall, or perform continuous collision detection. Cold starts, new contacts, rapid deformation, and dense or irregular folds can miss contacts. The report includes both the benchmark's three-frame temporal recall and single-frame recall; these are different guarantees. Results can vary slightly because hash reservoirs and reverse hints use atomics.

## Implementation

Each step launches four kernels:

1. Clear output/hash counters, advance GPU temporal state, and check displacement since the most recent hash refresh.
2. Refresh an eight-slot rotating face hash every second step, or sooner when displacement exceeds half the query radius.
3. Propagate vertex-triangle candidates from temporal contacts, neighboring vertices, face adjacency, the hash, and reverse hints. Expand the selected frontier and compact the final top four.
4. Derive edge candidates from current vertex contacts, temporal edge contacts, graph neighbors, and reverse hints; apply canonical ownership and compact the final top four.

Four threads cooperate on each query. Rechecked temporal candidates supply a shared distance bound before new candidates are tested. Explicit register selection avoids dynamic vector indexing spills, and separate candidate loops avoid running hash loops on inactive steps. Device state is double-buffered. Reverse hints persist as candidates and are checked against current geometry; retaining them avoids clearing a large hint array each step. Closest nonlocal vertex hits are prioritized for propagation across creases, and rotating secondary edge probes improve coverage on irregular meshes.

The implementation uses the standard Warp wheel; it does not require the optional `intersection-next` branch or a native Warp rebuild.

## Reproduce the comparison

```bash
# Select the intended CUDA toolkit before building.
bash scripts/build_cuda.sh
bash scripts/score_warp.sh --json .build/cuda/warp_results.json

# Smaller batches make GPU reservations easier on shared machines.
uv run --no-sync python python/bench_warp.py --scenes 0 1 2 3 --json .build/cuda/part_a.json
uv run --no-sync python python/bench_warp.py --scenes 4 5 6 7 --json .build/cuda/part_b.json
uv run --no-sync python python/bench_warp.py --scenes 8 9 10 11 --json .build/cuda/part_c.json

uv run --no-sync pytest -q python/test_fast_collision_warp.py python/test_warp_geometry.py
```

On the shared Horde machine, source `/home/horde/warp-cuda/activate.sh` and wrap builds/tests with the machine's `gpu_run shared` function and measurements with `gpu_run exclusive`. The recorded measurements checked for unrelated GPU processes from inside the exclusive reservation. The scripts do not acquire a second GPU lock themselves.

The small C++ adapter includes the unchanged `cuda/bench/main.cpp` scene generator and frozen `cuda/bench/oracle.hpp`. Both backends receive identical GPU-resident frames and run on the same stream. The benchmark checks original edge ordering, illegal indices, incidence, duplicates, and canonical ownership. It scores the original evaluation frames using the original tie-aware three-frame oracle, and also records single-frame recall.

Timing is the median of three samples, each averaging five complete steady-state trajectories after the benchmark's five warmup steps. Every repetition resets the detector and replays the full warmup trajectory before the measured graph. Construction, compilation, host uploads, and output readback are excluded for both backends. First-frame GPU latency is measured separately after reset, with compilation complete. This is a device-only comparison, not Python call latency.

## Validation

The test suite checks random, parallel, and degenerate distance primitives against independent double-precision geometry, exact top-four selection on an unambiguous case, all eight adjacency slots, partial thread blocks, canonical and unique outputs, graph replay, reset, input validation, and teleporting previously contacting surfaces apart. It also proves that the off-stride hash path is skipped without motion and forced after motion. The existing CUDA topology and ownership regressions pass alongside these tests.

## Measurements

Measured on 2026-12-08 with an NVIDIA L40 (48 GB), CUDA 13.4.92, host driver 570.158.01 with CUDA compatibility libraries, Warp 1.20.0, and Python 3.12.16. The container had a four-core CPU quota; its throttling counters did not increase during any of the three measurement batches. GPU work held an exclusive machine reservation.

The [complete JSON report](warp_l40_20261208.json) contains individual timing samples, first-frame latency, per-scene quality, CPU counters, and source hashes. The CUDA reference is repository commit `7ec3dbe02aec702b8e90f43ccf2795836be62521`, built with the repository's `-O3 --use_fast_math` settings for `sm_89`. The original scene generator, oracle, and CUDA implementations are unchanged.

| Backend | Sum GPU ms/step, 12 scenes | Avg VT critical | Avg EE critical | Avg VT top-four | Avg EE top-four | Avg bloat | Invalid | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pure Warp | **0.8062** | **99.923%** | **99.082%** | **99.734%** | **97.692%** | 0.3064 | 0 | PASS |
| CUDA ST-kNN, hash stride 2 | 0.9414 | 99.821% | 98.907% | 99.602% | 97.316% | 0.3060 | 0 | PASS |
| CUDA BVH8, stride 1 | 1.6300 | 100.000% | 99.983% | 100.000% | 99.988% | 0.3082 | 0 | PASS |

Warp is **1.17× faster than CUDA ST-kNN** by the benchmark's sum-of-scene-times metric, with higher average recall in all four categories and nearly unchanged output bloat. It is **2.02× faster than CUDA BVH8**, with lower recall than that exhaustive baseline. These recall columns use the original three-frame scoring window; average single-frame VT/EE critical recall is 99.919%/99.067% for Warp and 99.817%/98.892% for CUDA ST-kNN. PASS uses the repository's published quality thresholds.

| Scene | Warp ms/step | CUDA ST-kNN ms/step | CUDA BVH8 ms/step | Speedup over ST-kNN |
|---|---:|---:|---:|---:|
| 8K Two-Layer Shear | 0.0431 | 0.0515 | 0.0919 | 1.19× |
| 8K Folding Impact | 0.0416 | 0.0424 | 0.0824 | 1.02× |
| 8K Single-Layer Fold | 0.0514 | 0.0576 | 0.1200 | 1.12× |
| 8K Rotated Crossing | 0.0545 | 0.0605 | 0.1019 | 1.11× |
| 32K Two-Layer Shear | 0.1293 | 0.1076 | 0.2447 | 0.83× |
| 32K Single-Layer Fold | 0.1335 | 0.1045 | 0.2253 | 0.78× |
| 8K Tight Twist | 0.0533 | 0.0590 | 0.1336 | 1.11× |
| 8K Fast Flick | 0.0445 | 0.0572 | 0.0545 | 1.29× |
| Coarse X-Crossing | 0.0347 | 0.0546 | 0.0670 | 1.57× |
| 10K Unstructured Fold | 0.0744 | 0.1182 | 0.1557 | 1.59× |
| 12K Irregular Sleeve | 0.0778 | 0.1163 | 0.1479 | 1.50× |
| Coarse-on-Fine Contact | 0.0683 | 0.1120 | 0.2051 | 1.64× |

The two 32K scenes remain **20.1% and 27.7% slower** than CUDA ST-kNN. Warp uses four threads per query and merges their top-four lists, while CUDA ST-kNN uses one thread per query. This extra cooperative work is a likely throughput cost on larger meshes and remains an optimization target. On 32K shear, Warp also achieves higher EE top-four recall: 98.701% versus 95.779%. The current implementation wins the aggregate and ten individual timings, but has not achieved a large speedup across every mesh size. The 1.02× folding-impact difference is small and should not be treated as a robust advantage across machines.

The sum of first-frame GPU latencies is 0.9288 ms for Warp, 1.1538 ms for CUDA ST-kNN, and 1.9801 ms for CUDA BVH8. This excludes construction and compilation and does not establish cold-start recall. The normal quality evaluations follow the original Suite v3 evaluation schedule.

Validation completed with **18 tests passed and 5 subtests passed**, including both existing CUDA regression modules:

```bash
uv run --no-sync pytest -q python/test_fast_collision_warp.py python/test_warp_geometry.py \
    python/test_stknn_ring_exclusion.py python/test_bvh8_edge_topk.py
```
