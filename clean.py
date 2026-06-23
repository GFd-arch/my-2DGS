from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN


SUPPORTED_EXTENSIONS = (".ply", ".obj", ".xyz", ".txt", ".csv", ".npy")
PLY_TYPES = {
    "char": ("i1", "b"),
    "int8": ("i1", "b"),
    "uchar": ("u1", "B"),
    "uint8": ("u1", "B"),
    "short": ("i2", "h"),
    "int16": ("i2", "h"),
    "ushort": ("u2", "H"),
    "uint16": ("u2", "H"),
    "int": ("i4", "i"),
    "int32": ("i4", "i"),
    "uint": ("u4", "I"),
    "uint32": ("u4", "I"),
    "float": ("f4", "f"),
    "float32": ("f4", "f"),
    "double": ("f8", "d"),
    "float64": ("f8", "d"),
}


@dataclass
class ModelData:
    path: Path
    kind: str
    points: np.ndarray
    payload: object | None = None


def resolve_model_path(model: str | Path) -> Path:
    path = Path(model)
    if path.exists():
        return path

    if path.suffix:
        if path.is_absolute():
            raise FileNotFoundError(f"Input model not found: {path}")
        matches = list(Path.cwd().rglob(path.name))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            options = "\n".join(str(item) for item in matches)
            raise FileNotFoundError(f"Multiple files match {model!r}; please pass one full path:\n{options}")
        raise FileNotFoundError(f"Input model not found: {path}")

    for extension in SUPPORTED_EXTENSIONS:
        candidate = path.with_suffix(extension)
        if candidate.exists():
            return candidate

    matches = []
    for extension in SUPPORTED_EXTENSIONS:
        matches.extend(Path.cwd().rglob(f"{path.name}{extension}"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        options = "\n".join(str(item) for item in matches)
        raise FileNotFoundError(f"Multiple files match {model!r}; please pass one full path:\n{options}")

    raise FileNotFoundError(f"Input model not found: {model}")


def read_model(path: str | Path) -> ModelData:
    path = resolve_model_path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        points = np.load(path)
        return ModelData(path=path, kind="npy", points=_as_xyz(points), payload=points)
    if suffix in {".xyz", ".txt", ".csv"}:
        delimiter = "," if suffix == ".csv" else None
        data = np.loadtxt(path, delimiter=delimiter)
        return ModelData(path=path, kind="table", points=_as_xyz(data), payload=data)
    if suffix == ".ply":
        return _read_ply(path)
    if suffix == ".obj":
        return _read_obj(path)
    raise ValueError(f"Unsupported input format: {suffix}")


def write_model(model: ModelData, mask: np.ndarray, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    points = model.points[mask]

    if suffix == ".npy":
        data = model.payload if isinstance(model.payload, np.ndarray) else points
        np.save(output_path, data[mask])
    elif suffix in {".xyz", ".txt"}:
        data = model.payload if isinstance(model.payload, np.ndarray) else points
        np.savetxt(output_path, data[mask], fmt="%.8f")
    elif suffix == ".csv":
        data = model.payload if isinstance(model.payload, np.ndarray) else points
        np.savetxt(output_path, data[mask], delimiter=",", fmt="%.8f")
    elif suffix == ".ply":
        if model.kind == "ply":
            _write_ascii_ply_from_model(model, mask, output_path)
        else:
            _write_ascii_ply(output_path, points)
    elif suffix == ".obj":
        if model.kind == "obj":
            _write_obj(model, mask, output_path)
        else:
            _write_obj_points(output_path, points)
    else:
        raise ValueError(f"Unsupported output format: {suffix}")
    return output_path


def clean(
    input_model: str | Path = "26839416-e",
    output_path: str | Path | None = None,
    *,
    knn: int = 24,
    std_ratio: float = 1.7,
    mad_ratio: float = 4.0,
    radius_multiplier: float = 3.2,
    radius_min_neighbors: int = 8,
    dbscan_eps_multiplier: float = 4.5,
    dbscan_min_samples: int = 12,
    keep_largest_component: bool = True,
    enable_upper_cleanup: bool = True,
    upper_start_ratio: float = 0.78,
    head_band_low_ratio: float = 0.68,
    head_band_high_ratio: float = 0.86,
    head_radius_quantile: float = 0.75,
    head_radius_margin_multiplier: float = 1.8,
    top_trim_quantile: float = 0.995,
    top_trim_margin_multiplier: float = 2.5,
) -> Path:
    """Clean a reconstructed point model and remove dense artifacts near the head top.

    The old statistical/radius filters remove sparse floating points well, but dense
    wrong regions can survive because their local neighborhood looks valid. This
    function adds two stronger rules after common filtering:

    1. keep the main connected component, so detached dense blobs are removed;
    2. for the top part of the model, keep only points inside a robust head envelope
       estimated from the supported upper-body/head band.
    """

    model = read_model(input_model)
    points = _as_xyz(model.points)
    if len(points) == 0:
        raise ValueError("Input model contains no points")

    clean_mask = np.ones(len(points), dtype=bool)
    finite_mask = np.isfinite(points).all(axis=1)
    clean_mask &= finite_mask

    working_points = points[clean_mask]
    working_indices = np.flatnonzero(clean_mask)

    if len(working_points) >= max(knn + 2, 32):
        keep = _statistical_filter(working_points, knn=knn, std_ratio=std_ratio, mad_ratio=mad_ratio)
        clean_mask[working_indices[~keep]] = False
        working_points = points[clean_mask]
        working_indices = np.flatnonzero(clean_mask)

    if len(working_points) >= 32:
        scale = _estimate_point_scale(working_points)
        keep = _radius_filter(
            working_points,
            radius=radius_multiplier * scale,
            min_neighbors=radius_min_neighbors,
        )
        clean_mask[working_indices[~keep]] = False
        working_points = points[clean_mask]
        working_indices = np.flatnonzero(clean_mask)
    else:
        scale = _estimate_point_scale(working_points)

    if keep_largest_component and len(working_points) >= max(dbscan_min_samples * 3, 64):
        keep = _main_component_filter(
            working_points,
            eps=dbscan_eps_multiplier * scale,
            min_samples=dbscan_min_samples,
        )
        clean_mask[working_indices[~keep]] = False
        working_points = points[clean_mask]
        working_indices = np.flatnonzero(clean_mask)

    if enable_upper_cleanup and len(working_points) >= 64:
        scale = _estimate_point_scale(working_points)
        keep = _upper_head_cleanup(
            working_points,
            scale=scale,
            upper_start_ratio=upper_start_ratio,
            head_band_low_ratio=head_band_low_ratio,
            head_band_high_ratio=head_band_high_ratio,
            head_radius_quantile=head_radius_quantile,
            head_radius_margin_multiplier=head_radius_margin_multiplier,
            top_trim_quantile=top_trim_quantile,
            top_trim_margin_multiplier=top_trim_margin_multiplier,
        )
        clean_mask[working_indices[~keep]] = False

    if output_path is None:
        source = resolve_model_path(input_model)
        output_path = source.with_name(f"{source.stem}_cleaned{source.suffix or '.ply'}")

    return write_model(model, clean_mask, output_path)


def _as_xyz(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError("Point data must be a 2D array with at least x, y, z columns")
    return data[:, :3].copy()


def _estimate_point_scale(points: np.ndarray) -> float:
    if len(points) < 3:
        return 1.0
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=min(3, len(points)))
    nearest = distances[:, 1]
    nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
    if len(nearest) == 0:
        bbox = np.ptp(points, axis=0)
        return max(float(np.linalg.norm(bbox)) / max(len(points), 1), 1e-6)
    return max(float(np.median(nearest)), 1e-6)


def _statistical_filter(points: np.ndarray, *, knn: int, std_ratio: float, mad_ratio: float) -> np.ndarray:
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=min(knn + 1, len(points)))
    mean_distances = distances[:, 1:].mean(axis=1)

    mean_limit = float(mean_distances.mean() + std_ratio * mean_distances.std())
    median = float(np.median(mean_distances))
    mad = float(np.median(np.abs(mean_distances - median)))
    robust_limit = median + mad_ratio * 1.4826 * max(mad, 1e-12)
    return mean_distances <= min(mean_limit, robust_limit)


def _radius_filter(points: np.ndarray, *, radius: float, min_neighbors: int) -> np.ndarray:
    tree = cKDTree(points)
    counts = tree.query_ball_point(points, r=radius, return_length=True)
    return counts >= min_neighbors


def _main_component_filter(points: np.ndarray, *, eps: float, min_samples: int) -> np.ndarray:
    labels = DBSCAN(eps=eps, min_samples=min_samples, algorithm="kd_tree").fit_predict(points)
    valid_labels = labels[labels >= 0]
    if len(valid_labels) == 0:
        return np.ones(len(points), dtype=bool)
    unique, counts = np.unique(valid_labels, return_counts=True)
    main_label = unique[int(np.argmax(counts))]
    return labels == main_label


def _upper_head_cleanup(
    points: np.ndarray,
    *,
    scale: float,
    upper_start_ratio: float,
    head_band_low_ratio: float,
    head_band_high_ratio: float,
    head_radius_quantile: float,
    head_radius_margin_multiplier: float,
    top_trim_quantile: float,
    top_trim_margin_multiplier: float,
) -> np.ndarray:
    z_values = points[:, 2]
    z_min = float(z_values.min())
    z_max = float(z_values.max())
    height = max(z_max - z_min, 1e-9)

    upper_start = z_min + upper_start_ratio * height
    band_low = z_min + head_band_low_ratio * height
    band_high = z_min + head_band_high_ratio * height

    head_band_mask = (z_values >= band_low) & (z_values <= band_high)
    upper_mask = z_values >= upper_start
    if head_band_mask.sum() < 32 or upper_mask.sum() < 8:
        return np.ones(len(points), dtype=bool)

    keep = np.ones(len(points), dtype=bool)
    upper_indices = np.flatnonzero(upper_mask)
    xy_span = float(np.linalg.norm(np.ptp(points[:, :2], axis=0)))
    upper_eps = max(1.8 * scale, 0.006 * xy_span)
    upper_labels = DBSCAN(eps=upper_eps, min_samples=8, algorithm="kd_tree").fit_predict(points[upper_indices, :2])
    valid_upper_labels = upper_labels[upper_labels >= 0]
    if len(valid_upper_labels) > 0:
        unique, counts = np.unique(valid_upper_labels, return_counts=True)
        main_upper_label = unique[int(np.argmax(counts))]
        keep[upper_indices[upper_labels != main_upper_label]] = False

    head_band = points[head_band_mask & keep]
    if len(head_band) < 32:
        head_band = points[head_band_mask]
    center_xy = np.median(head_band[:, :2], axis=0)
    head_band_radius = np.linalg.norm(head_band[:, :2] - center_xy, axis=1)
    radius_limit = float(np.quantile(head_band_radius, head_radius_quantile))
    radius_limit += head_radius_margin_multiplier * scale

    radial_distance = np.linalg.norm(points[:, :2] - center_xy, axis=1)
    keep &= ~(upper_mask & (radial_distance > radius_limit))

    supported_upper_z = z_values[upper_mask & keep]
    if len(supported_upper_z) >= 16:
        top_limit = float(np.quantile(supported_upper_z, top_trim_quantile))
        top_limit += top_trim_margin_multiplier * scale
        keep &= z_values <= top_limit

    return keep


def _read_ply(path: Path) -> ModelData:
    raw = path.read_bytes()
    header_end = _find_ply_header_end(raw)
    header = raw[:header_end].decode("ascii", errors="strict")
    body = raw[header_end:]
    lines = header.splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError(f"Not a PLY file: {path}")

    vertex_count = None
    ply_format = None
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("format "):
            ply_format = stripped.split()[1]
        if stripped.startswith("element vertex "):
            vertex_count = int(stripped.split()[-1])
            in_vertex = True
            continue
        if stripped.startswith("element ") and not stripped.startswith("element vertex "):
            in_vertex = False
        if in_vertex and stripped.startswith("property "):
            parts = stripped.split()
            if parts[1] == "list":
                raise ValueError("PLY vertex list properties are not supported")
            properties.append((parts[-1], parts[1]))

    if ply_format is None or vertex_count is None:
        raise ValueError(f"Invalid PLY header: {path}")

    if ply_format == "ascii":
        data = _read_ascii_ply_vertices(body, vertex_count)
    elif ply_format in {"binary_little_endian", "binary_big_endian"}:
        data = _read_binary_ply_vertices(body, vertex_count, properties, ply_format)
    else:
        raise ValueError(f"Unsupported PLY format: {ply_format}")

    property_names = [name for name, _type_name in properties]
    if {"x", "y", "z"}.issubset(property_names):
        xyz_indices = [property_names.index(axis) for axis in ("x", "y", "z")]
        points = data[:, xyz_indices]
    else:
        points = _as_xyz(data)

    return ModelData(
        path=path,
        kind="ply",
        points=points,
        payload={"data": data, "properties": property_names, "property_types": [type_name for _, type_name in properties]},
    )


def _find_ply_header_end(raw: bytes) -> int:
    marker = b"end_header"
    marker_index = raw.find(marker)
    if marker_index < 0:
        raise ValueError("Invalid PLY header: missing end_header")
    newline_index = raw.find(b"\n", marker_index)
    if newline_index < 0:
        return len(raw)
    return newline_index + 1


def _read_ascii_ply_vertices(body: bytes, vertex_count: int) -> np.ndarray:
    lines = body.decode("ascii", errors="ignore").splitlines()[:vertex_count]
    return np.array([[float(value) for value in line.split()] for line in lines], dtype=float)


def _read_binary_ply_vertices(
    body: bytes,
    vertex_count: int,
    properties: list[tuple[str, str]],
    ply_format: str,
) -> np.ndarray:
    byte_order = "<" if ply_format == "binary_little_endian" else ">"
    struct_format = byte_order + "".join(_ply_struct_code(type_name) for _name, type_name in properties)
    vertex_size = struct.calcsize(struct_format)
    expected_size = vertex_size * vertex_count
    if len(body) < expected_size:
        raise ValueError("PLY file ended before all vertices were read")

    rows = [
        struct.unpack_from(struct_format, body, offset)
        for offset in range(0, expected_size, vertex_size)
    ]
    return np.asarray(rows, dtype=float)


def _ply_struct_code(type_name: str) -> str:
    if type_name not in PLY_TYPES:
        raise ValueError(f"Unsupported PLY property type: {type_name}")
    return PLY_TYPES[type_name][1]


def _write_ascii_ply(path: Path, points: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("end_header\n")
        for point in points:
            file.write(f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f}\n")


def _write_ascii_ply_from_model(model: ModelData, mask: np.ndarray, path: Path) -> None:
    payload = model.payload or {}
    data = payload.get("data")
    properties = payload.get("properties")
    property_types = payload.get("property_types")
    if data is None or not properties:
        _write_ascii_ply(path, model.points[mask])
        return

    clean_data = data[mask]
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(clean_data)}\n")
        for index, prop in enumerate(properties):
            type_name = property_types[index] if property_types else _default_ply_type(prop)
            file.write(f"property {type_name} {prop}\n")
        file.write("end_header\n")
        for row in clean_data:
            file.write(" ".join(_format_ply_value(value, property_types[index] if property_types else None) for index, value in enumerate(row)) + "\n")


def _default_ply_type(prop: str) -> str:
    return "uchar" if prop in {"red", "green", "blue", "alpha"} else "float"


def _format_ply_value(value: float, type_name: str | None = None) -> str:
    if type_name in PLY_TYPES and PLY_TYPES[type_name][0][0] in {"i", "u"}:
        return str(int(round(value)))
    if type_name is None and abs(value - round(value)) < 1e-9 and 0 <= value <= 255:
        return str(int(round(value)))
    return f"{value:.8f}"


def _read_obj(path: Path) -> ModelData:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    vertices = []
    vertex_line_indices = []
    for line_index, line in enumerate(lines):
        if line.startswith("v "):
            parts = line.split()
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            vertex_line_indices.append(line_index)
    if not vertices:
        raise ValueError(f"OBJ contains no vertices: {path}")
    payload = {"lines": lines, "vertex_line_indices": vertex_line_indices}
    return ModelData(path=path, kind="obj", points=np.asarray(vertices, dtype=float), payload=payload)


def _write_obj(model: ModelData, mask: np.ndarray, path: Path) -> None:
    payload = model.payload or {}
    lines: list[str] = payload["lines"]
    vertex_line_indices: list[int] = payload["vertex_line_indices"]

    old_to_new = {}
    next_index = 1
    for old_index, keep in enumerate(mask, start=1):
        if keep:
            old_to_new[old_index] = next_index
            next_index += 1

    vertex_lines = set(vertex_line_indices)
    output_lines = []
    vertex_counter = 0
    for line_index, line in enumerate(lines):
        if line_index in vertex_lines:
            if mask[vertex_counter]:
                output_lines.append(line)
            vertex_counter += 1
        elif line.startswith("f "):
            remapped = _remap_face(line, old_to_new)
            if remapped is not None:
                output_lines.append(remapped)
        else:
            output_lines.append(line)

    path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")


def _write_obj_points(path: Path, points: np.ndarray) -> None:
    lines = [f"v {point[0]:.8f} {point[1]:.8f} {point[2]:.8f}" for point in points]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _remap_face(line: str, old_to_new: dict[int, int]) -> str | None:
    remapped_tokens = []
    for token in line.split()[1:]:
        parts = token.split("/")
        vertex_index = int(parts[0])
        if vertex_index < 0:
            return None
        if vertex_index not in old_to_new:
            return None
        parts[0] = str(old_to_new[vertex_index])
        remapped_tokens.append("/".join(parts))
    return "f " + " ".join(remapped_tokens) if len(remapped_tokens) >= 3 else None


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean dense noisy points from a reconstructed 3D model.")
    parser.add_argument("input_model", nargs="?", default="26839416-e")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--upper-start-ratio", type=float, default=0.78)
    parser.add_argument("--head-radius-quantile", type=float, default=0.75)
    parser.add_argument("--disable-upper-cleanup", action="store_true")
    parser.add_argument("--keep-all-components", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    output = clean(
        input_model=args.input_model,
        output_path=args.output,
        upper_start_ratio=args.upper_start_ratio,
        head_radius_quantile=args.head_radius_quantile,
        enable_upper_cleanup=not args.disable_upper_cleanup,
        keep_largest_component=not args.keep_all_components,
    )
    print(f"Cleaned model written to: {output}")


if __name__ == "__main__":
    main()
