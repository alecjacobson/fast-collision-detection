"""Share the unchanged C++ scenes/oracle and CUDA baseline with Warp benchmarks."""

import ctypes as ct
from pathlib import Path

import numpy as np
import warp as wp

from fast_collision import CollisionDetector


def pointer(array):
    return ct.c_void_p(array.ctypes.data)


class ReferenceSuite:
    """Load exact Suite v3 frames and frozen scoring without porting the oracle."""

    def __init__(self):
        path = Path(__file__).resolve().parents[1] / ".build/cuda/libWarpOracle.so"
        self.lib = ct.CDLL(str(path))
        signatures = {
            "fcd_scene_count": ([], ct.c_int),
            "fcd_scene_name": ([ct.c_int], ct.c_char_p),
            "fcd_scene_info": ([ct.c_int, ct.c_void_p, ct.c_void_p], None),
            "fcd_scene_data": ([ct.c_int] + [ct.c_void_p] * 3, None),
            "fcd_scene_frame": ([ct.c_int, ct.c_int, ct.c_void_p], None),
            "fcd_check_create": ([ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int], ct.c_void_p),
            "fcd_check_destroy": ([ct.c_void_p], None),
            "fcd_check_edge_count": ([ct.c_void_p], ct.c_int),
            "fcd_check_topology": ([ct.c_void_p] * 3, None),
            "fcd_check_evaluate": ([ct.c_void_p, ct.c_void_p, ct.c_float], None),
            "fcd_check_score": ([ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p], None),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result

    def scene(self, index):
        info, radius = np.zeros(4, np.int32), np.zeros(1, np.float32)
        self.lib.fcd_scene_info(index, pointer(info), pointer(radius))
        vertices, faces, steps, evaluations = info
        rest, triangles = np.empty((vertices, 3), np.float32), np.empty((faces, 3), np.int32)
        eval_steps = np.empty(evaluations, np.int32)
        self.lib.fcd_scene_data(index, pointer(rest), pointer(triangles), pointer(eval_steps))
        frames = []
        for step in range(steps):
            frame = np.empty_like(rest)
            self.lib.fcd_scene_frame(index, step, pointer(frame))
            frames.append(frame)
        return self.lib.fcd_scene_name(index).decode(), rest, triangles, float(radius[0]), frames, eval_steps

    def checker(self, rest, faces):
        return OracleCheck(self.lib, rest, faces)


def pair_keys(pairs):
    pairs = pairs.astype(np.uint64)
    return (pairs[:, 0] << np.uint64(32)) | pairs[:, 1]


class OracleCheck:
    def __init__(self, library, rest, faces):
        self.lib = library
        self.handle = library.fcd_check_create(pointer(rest), len(rest), pointer(faces), len(faces))
        self.edges = np.empty((library.fcd_check_edge_count(self.handle), 2), np.int32)
        self.adjacency = np.empty((len(rest), 8), np.int32)
        library.fcd_check_topology(self.handle, pointer(self.edges), pointer(self.adjacency))

    def evaluate(self, positions, radius):
        self.lib.fcd_check_evaluate(self.handle, pointer(positions), radius)

    def score(self, vertex_keys, edge_keys):
        vertex_keys, edge_keys = np.ascontiguousarray(vertex_keys, np.uint64), np.ascontiguousarray(edge_keys, np.uint64)
        scores = np.empty(5, np.float64)
        self.lib.fcd_check_score(self.handle, pointer(vertex_keys), len(vertex_keys), pointer(edge_keys), len(edge_keys), pointer(scores))
        return scores

    def close(self):
        if self.handle:
            self.lib.fcd_check_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class CudaBaseline:
    """Enqueue the original CUDA backend on Warp's stream for matched timing."""

    def __init__(self, rest, faces, radius, backend="st-knn"):
        self.detector = CollisionDetector(rest, faces, backend=backend, query_radius=radius)
        self.radius = radius
        self.device = wp.get_device("cuda")
        self.encode_function = self.detector._lib.fcd_cuda_encode_detect
        self.encode_function.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_float] + [ct.c_void_p] * 5 + [ct.c_uint32] * 2 + [ct.c_void_p]
        self.encode_function.restype = ct.c_int
        self.vt_query = wp.empty(self.detector.max_vt_pairs, dtype=int, device=self.device)
        self.vt_target = wp.empty_like(self.vt_query)
        self.ee_query = wp.empty(self.detector.max_ee_pairs, dtype=int, device=self.device)
        self.ee_target = wp.empty_like(self.ee_query)
        self.counts = wp.empty(2, dtype=int, device=self.device)
        self.edges = self.detector.edges

    def encode(self, positions):
        result = self.encode_function(self.detector._handle, positions.ptr, self.radius,
                                      self.vt_query.ptr, self.vt_target.ptr, self.ee_query.ptr, self.ee_target.ptr,
                                      self.counts.ptr, 0, 0, wp.get_stream(self.device).cuda_stream)
        if result < 0:
            raise RuntimeError(f"CUDA baseline enqueue failed: {result}")

    def reset(self):
        self.detector.reset()

    def pairs(self):
        counts = self.counts.numpy()
        return (np.column_stack((self.vt_query.numpy()[:counts[0]], self.vt_target.numpy()[:counts[0]])),
                np.column_stack((self.ee_query.numpy()[:counts[1]], self.ee_target.numpy()[:counts[1]])))
