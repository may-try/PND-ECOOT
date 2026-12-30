"""Read STL and preserve MATLAB's conservative 2.5D terrain semantics.

All positions are in metres. ``xy`` is (N, 2), paths are (K, 3), and terrain
arrays are (Y rows, X columns). The highest surface excludes underpasses.
"""

from pathlib import Path
import re
import struct

import numpy as np
from scipy.ndimage import maximum_filter


def _finite_scalar(value, name, *, positive=False, nonnegative=False):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not np.isfinite(number) or (positive and number <= 0) or (nonnegative and number < 0):
        raise ValueError(f"invalid {name}")
    return number


def _read_stl(path):
    """Binary STL is recognized by its record count, even with 'solid' headers."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:
            if count == 0:
                raise ValueError("STL contains no triangles")
            records = np.frombuffer(data, dtype=np.dtype([
                ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")
            ]), offset=84, count=count)
            triangles = records["vertices"].astype(np.float64)
            if not np.isfinite(triangles).all():
                raise ValueError("STL vertices must be finite")
            return triangles
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("STL is neither a complete binary STL nor ASCII STL") from exc
    # Check the entire facet structure, rather than silently collecting any
    # three lines called 'vertex' from a truncated or malformed file.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or not lines[0].lower().startswith("solid") or not lines[-1].lower().startswith("endsolid"):
        raise ValueError("invalid ASCII STL header or trailer")
    triangles = []
    index = 1
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    normal = re.compile(rf"facet\s+normal\s+({number})\s+({number})\s+({number})", re.I)
    vertex = re.compile(rf"vertex\s+({number})\s+({number})\s+({number})", re.I)
    while index < len(lines) - 1:
        if index + 6 >= len(lines) - 1 or normal.fullmatch(lines[index]) is None:
            raise ValueError("malformed or truncated ASCII STL facet")
        if lines[index + 1].lower() != "outer loop" or lines[index + 5].lower() != "endloop" or lines[index + 6].lower() != "endfacet":
            raise ValueError("malformed ASCII STL facet structure")
        triangle = []
        for offset in (2, 3, 4):
            match = vertex.fullmatch(lines[index + offset])
            if match is None:
                raise ValueError("invalid ASCII STL vertex")
            triangle.append([float(value) for value in match.groups()])
        triangles.append(triangle)
        index += 7
    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.size == 0 or not np.isfinite(triangles).all():
        raise ValueError("STL must contain finite triangles")
    return triangles


def load_stl(stl_file, settings):
    """Load triangles and rasterize every intersected cell conservatively.

    Required settings: grid_resolution > 0, inflation_radius >= 0,
    ground_height (finite). Inflation uses the circular integer-pixel radius
    ceil(inflation_radius/grid_resolution), matching MATLAB imdilate.
    """
    resolution = _finite_scalar(settings["grid_resolution"], "grid_resolution", positive=True)
    inflation_radius = _finite_scalar(settings["inflation_radius"], "inflation_radius", nonnegative=True)
    ground_height = _finite_scalar(settings["ground_height"], "ground_height")
    triangles = _read_stl(stl_file)
    points = triangles.reshape(-1, 3)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    if np.any(maximum[:2] <= minimum[:2]):
        raise ValueError("STL must span both X and Y")
    with np.errstate(over="ignore", invalid="ignore"):
        counts = np.ceil((maximum[:2] - minimum[:2]) / resolution)
    if not np.isfinite(counts).all() or np.any(counts > 20_000_000) or np.prod(counts) > 20_000_000:
        raise ValueError("terrain grid exceeds 20 million cells; choose coarser resolution")
    nx, ny = map(int, counts)
    x_edges = minimum[0] + np.arange(nx + 1) * resolution
    y_edges = minimum[1] + np.arange(ny + 1) * resolution
    elevation = np.full((ny, nx), ground_height)
    triangle_cells = {}
    for triangle_id, triangle in enumerate(triangles):
        low = np.floor((triangle[:, :2].min(axis=0) - minimum[:2]) / resolution).astype(int)
        high = np.floor((triangle[:, :2].max(axis=0) - minimum[:2]) / resolution).astype(int)
        low = np.clip(low, 0, [nx - 1, ny - 1])
        high = np.clip(high, 0, [nx - 1, ny - 1])
        # Include both sides of an exact grid-boundary face (including walls).
        for axis in range(2):
            edge_value = minimum[axis] + low[axis] * resolution
            if low[axis] > 0 and abs(triangle[:, axis].min() - edge_value) < 1e-8:
                low[axis] -= 1
        cols, rows = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1))
        center_x = x_edges[cols] + resolution / 2
        center_y = y_edges[rows] + resolution / 2
        intersects = np.ones(rows.shape, dtype=bool)
        for edge in range(3):
            delta = triangle[(edge + 1) % 3, :2] - triangle[edge, :2]
            axis_vector = np.array([-delta[1], delta[0]])
            if np.linalg.norm(axis_vector) < 1e-12:
                continue
            projections = triangle[:, :2] @ axis_vector
            centers = center_x * axis_vector[0] + center_y * axis_vector[1]
            radius = resolution / 2 * np.abs(axis_vector).sum()
            intersects &= (centers + radius >= projections.min() - 1e-8) & (centers - radius <= projections.max() + 1e-8)
        rr, cc = rows[intersects], cols[intersects]
        elevation[rr, cc] = np.maximum(elevation[rr, cc], triangle[:, 2].max())
        for row, col in zip(rr, cc):
            # String keys survive strict JSON serialization and load_run.
            triangle_cells.setdefault(str(int(row * nx + col)), []).append(triangle_id)
    with np.errstate(over="ignore"):
        radius_ratio = np.float64(inflation_radius) / resolution
    if not np.isfinite(radius_ratio):
        raise ValueError("inflation radius is too large for the grid resolution")
    pixel_radius = int(np.ceil(radius_ratio))
    if pixel_radius >= np.ceil(np.hypot(nx - 1, ny - 1)) and pixel_radius > 0:
        # A disk spanning the complete grid gives the global maximum; avoid
        # allocating a gigantic footprint for a finite but extreme radius.
        inflated = np.full_like(elevation, elevation.max())
    elif pixel_radius:
        dx, dy = np.meshgrid(np.arange(-pixel_radius, pixel_radius + 1), np.arange(-pixel_radius, pixel_radius + 1))
        inflated = maximum_filter(elevation, footprint=dx * dx + dy * dy <= pixel_radius * pixel_radius, mode="constant", cval=-np.inf)
    else:
        inflated = elevation.copy()
    mesh_points = points.copy()
    return {
        "stl_file": str(Path(stl_file)), "mesh_points": mesh_points,
        "mesh_faces": np.arange(len(points), dtype=np.int64).reshape(-1, 3),
        "grid_resolution": resolution, "x_edges": x_edges, "y_edges": y_edges,
        "raw_elevation": elevation, "elevation": inflated,
        "ground_height": ground_height, "inflation_radius": inflation_radius,
        "effective_inflation_radius": pixel_radius * resolution,
        "bounds": np.array([[x_edges[0], x_edges[-1]], [y_edges[0], y_edges[-1]]]),
        "_triangle_cells": triangle_cells, "_triangles": mesh_points.reshape(-1, 3, 3),
    }


def _xy_and_cells(terrain_map, xy):
    if np.iscomplexobj(xy):
        raise ValueError("xy must be real")
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy must have shape (N, 2)")
    ny, nx = terrain_map["elevation"].shape
    uv = (xy - np.array([terrain_map["x_edges"][0], terrain_map["y_edges"][0]])) / terrain_map["grid_resolution"]
    in_bounds = np.isfinite(xy).all(axis=1) & (uv[:, 0] >= 0) & (uv[:, 0] <= nx) & (uv[:, 1] >= 0) & (uv[:, 1] <= ny)
    safe_uv = np.where(np.isfinite(uv), uv, 0)
    cells = np.clip(np.floor(safe_uv), [0, 0], [nx - 1, ny - 1]).astype(int)
    return xy, uv, cells, in_bounds


def sample_height(terrain_map, xy, use_inflated=True, compute_backend="cpu"):
    """Return (height[N], in_bounds[N]); out-of-bounds height is NaN.

    Exact grid lines include both neighboring cells, taking their maximum.
    """
    if compute_backend not in ('cpu', 'gpu'):
        raise ValueError('compute_backend must be "cpu" or "gpu".')
    xy, uv, cells, in_bounds = _xy_and_cells(terrain_map, xy)
    if compute_backend == 'gpu' and len(xy) >= 2048:
        from objective.gpu_geometry import gpu_sample_height
        return gpu_sample_height(terrain_map, xy, use_inflated)
    data = terrain_map["elevation" if use_inflated else "raw_elevation"]
    ny, nx = data.shape
    safe_uv = np.where(np.isfinite(uv), uv, 0)
    x, y = safe_uv.T
    cols, rows = cells.T
    on_x_edge = (np.abs(x - np.rint(x)) < 1e-9) & (x < nx) & (cols > 0)
    on_y_edge = (np.abs(y - np.rint(y)) < 1e-9) & (y < ny) & (rows > 0)
    height = data[rows, cols]
    if (on_x_edge | on_y_edge).any():
        west, south = cols - on_x_edge, rows - on_y_edge
        height = np.maximum(height, data[south, cols])
        height = np.maximum(height, data[rows, west])
        height = np.maximum(height, data[south, west])
    return np.where(in_bounds, height, np.nan).astype(float, copy=False), in_bounds


def actual_surface_height(terrain_map, xy):
    """Exact highest triangle height at XY, without raster or inflation.

    Vertical faces are included by intersecting their projected edges. Ground
    height is the lower surface. A synthetic grid without a mesh falls back
    to raw sample_height, which permits deterministic unit-test fixtures.
    """
    xy, uv, cells, in_bounds = _xy_and_cells(terrain_map, xy)
    if "mesh_points" not in terrain_map or "mesh_faces" not in terrain_map:
        return sample_height(terrain_map, xy, False)
    triangles = terrain_map.get("_triangles")
    if triangles is None:
        triangles = terrain_map["mesh_points"][terrain_map["mesh_faces"]]
    height = np.full(len(xy), np.nan)
    nx = terrain_map["elevation"].shape[1]
    triangle_cells = terrain_map.get("_triangle_cells")
    for point_id in np.flatnonzero(in_bounds):
        point = xy[point_id]
        ids = triangle_cells.get(str(int(cells[point_id, 1] * nx + cells[point_id, 0])), []) if triangle_cells is not None else range(len(triangles))
        height[point_id] = terrain_map["ground_height"]
        if not len(ids):
            continue
        selected = triangles[ids]
        a, b, c = selected[:, 0, :2], selected[:, 1, :2], selected[:, 2, :2]
        ab, ac, ap = b - a, c - a, point - a
        determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        normal = np.abs(determinant) > 1e-12
        if normal.any():
            beta = (ap[normal, 0] * ac[normal, 1] - ap[normal, 1] * ac[normal, 0]) / determinant[normal]
            gamma = (ab[normal, 0] * ap[normal, 1] - ab[normal, 1] * ap[normal, 0]) / determinant[normal]
            inside = (beta >= -1e-9) & (gamma >= -1e-9) & (beta + gamma <= 1 + 1e-9)
            t = selected[normal]
            heights = t[:, 0, 2] + beta * (t[:, 1, 2] - t[:, 0, 2]) + gamma * (t[:, 2, 2] - t[:, 0, 2])
            if inside.any():
                height[point_id] = max(height[point_id], heights[inside].max())
        for triangle in selected[~normal]:
            for edge in range(3):
                start, end = triangle[edge], triangle[(edge + 1) % 3]
                delta = end[:2] - start[:2]
                squared = float(delta @ delta)
                if squared <= 1e-24:
                    if np.linalg.norm(point - start[:2]) <= 1e-9:
                        height[point_id] = max(height[point_id], start[2], end[2])
                else:
                    fraction = float((point - start[:2]) @ delta / squared)
                    if -1e-9 <= fraction <= 1 + 1e-9 and np.linalg.norm(point - (start[:2] + fraction * delta)) <= 1e-9:
                        height[point_id] = max(height[point_id], start[2] + fraction * (end[2] - start[2]))
    return height, in_bounds


def resample_polyline(path, step):
    """Uniform arc samples including every original vertex; arrays (K,3)/(K,)."""
    step = _finite_scalar(step, "step", positive=True)
    path = np.asarray(path, dtype=float)
    if path.size == 0:
        return np.empty((0, 3)), np.empty(0)
    if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all():
        raise ValueError("path must have shape (K, 3) with finite coordinates")
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]
    path = path[keep]
    if len(path) == 1:
        return path.copy(), np.array([0.0])
    original_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    arc = np.unique(np.r_[original_arc, np.arange(0, original_arc[-1], step), original_arc[-1]])
    samples = np.column_stack([np.interp(arc, original_arc, path[:, axis]) for axis in range(3)])
    return samples, arc
