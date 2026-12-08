"""Distance primitives with bounded branches for coherent GPU batches."""
import warp as wp


@wp.func
def insert_contact(ids: wp.vec4i, distances: wp.vec4, candidate: int, distance: float):
    carry_id, carry_distance = candidate, distance
    result_ids, result_distances = wp.vec4i(-1), wp.vec4(0.0)
    for slot in range(4):
        nearer = carry_distance < distances[slot]
        result_ids[slot] = wp.where(nearer, carry_id, ids[slot])
        next_id = wp.where(nearer, ids[slot], carry_id)
        result_distances[slot] = wp.min(carry_distance, distances[slot])
        carry_distance = wp.max(carry_distance, distances[slot])
        carry_id = next_id
    return result_ids, result_distances


@wp.func
def edge_distance_squared(p: wp.vec3, q: wp.vec3, a: wp.vec3, b: wp.vec3):
    direction, other, offset = q - p, b - a, p - a
    length, other_length = wp.length_sq(direction), wp.length_sq(other)
    inverse = wp.where(length > 1.0e-12, 1.0 / length, 0.0)
    other_inverse = wp.where(other_length > 1.0e-12, 1.0 / other_length, 0.0)
    projection, other_projection = wp.dot(direction, offset), wp.dot(other, offset)
    alignment = wp.dot(direction, other)
    normal = wp.cross(direction, other)
    denominator = wp.length_sq(normal)
    s = float(0.0)
    if length > 1.0e-12 and other_length > 1.0e-12 and denominator > 1.0e-12 * length * other_length:
        s = wp.clamp(wp.dot(wp.cross(other, offset), normal) / denominator, 0.0, 1.0)
    t = (alignment * s + other_projection) * other_inverse
    if t <= 0.0:
        t = 0.0
        s = wp.clamp(-projection * inverse, 0.0, 1.0)
    elif t >= 1.0:
        t = 1.0
        s = wp.clamp((alignment - projection) * inverse, 0.0, 1.0)
    return wp.length_sq((p + s * direction) - (a + t * other))


@wp.func
def triangle_distance_squared(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    ab, bc, ca = b - a, c - b, a - c
    ap, bp, cp = p - a, p - b, p - c
    normal = wp.cross(ab, ca)
    n2 = wp.length_sq(normal)
    outside = (wp.dot(wp.cross(ab, normal), ap) < 0.0
               or wp.dot(wp.cross(bc, normal), bp) < 0.0
               or wp.dot(wp.cross(ca, normal), cp) < 0.0)
    if outside or n2 == 0.0:
        d0 = wp.length_sq(ab * wp.clamp(wp.dot(ab, ap) / wp.max(wp.length_sq(ab), 1.0e-30), 0.0, 1.0) - ap)
        d1 = wp.length_sq(bc * wp.clamp(wp.dot(bc, bp) / wp.max(wp.length_sq(bc), 1.0e-30), 0.0, 1.0) - bp)
        d2 = wp.length_sq(ca * wp.clamp(wp.dot(ca, cp) / wp.max(wp.length_sq(ca), 1.0e-30), 0.0, 1.0) - cp)
        return wp.min(d0, wp.min(d1, d2))
    height = wp.dot(normal, ap)
    return height * height / n2
