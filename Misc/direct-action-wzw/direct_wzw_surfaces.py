"""Oriented piecewise-flat surfaces and scalar NN features, using NumPy only.

These are finite-element regulators, not uniformized Riemann surfaces.  The
embedding in ``vertices`` is for display; ``face_coords`` defines the metric.
Removing a face creates a finite boundary, not a puncture operator insertion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np


@dataclass
class Surface:
    """Triangular surface with oriented intrinsic coordinates on each face.

    Arrays are copied and made read-only.  Every vertex must belong to a face.
    ``gradients[f, i]`` is the gradient of the ith barycentric basis function
    in face f's positively oriented orthonormal coordinate frame.  Gradients
    in different faces use different frames and cannot be directly averaged.
    """

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    face_coords: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vertices = np.array(self.vertices, dtype=float, copy=True)
        raw_faces = np.asarray(self.faces)
        if not np.issubdtype(raw_faces.dtype, np.integer):
            raise ValueError("faces must have an integer dtype")
        self.faces = np.array(raw_faces, dtype=np.int64, copy=True)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (V, 3)")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or not len(self.faces):
            raise ValueError("faces must be a nonempty array of shape (F, 3)")
        if not np.isfinite(self.vertices).all():
            raise ValueError("vertices must be finite")
        if self.faces.min() < 0 or self.faces.max() >= len(self.vertices):
            raise ValueError("face index outside the vertex array")
        if np.any(np.diff(np.sort(self.faces, axis=1), axis=1) == 0):
            raise ValueError("a face contains repeated vertices")
        if len(np.unique(self.faces)) != len(self.vertices):
            raise ValueError("unused vertices must be removed")
        if self.face_coords is None:
            triangles = self.vertices[self.faces]
            edge1 = triangles[:, 1] - triangles[:, 0]
            edge2 = triangles[:, 2] - triangles[:, 0]
            length = np.linalg.norm(edge1, axis=1)
            if np.any(length <= 0):
                raise ValueError("zero-length edge")
            x = np.einsum("fi,fi->f", edge1, edge2) / length
            y = np.linalg.norm(np.cross(edge1, edge2), axis=1) / length
            self.face_coords = np.zeros((len(self.faces), 3, 2))
            self.face_coords[:, 1, 0] = length
            self.face_coords[:, 2, 0] = x
            self.face_coords[:, 2, 1] = y
        else:
            self.face_coords = np.array(self.face_coords, dtype=float, copy=True)
        if self.face_coords.shape != (len(self.faces), 3, 2):
            raise ValueError("face_coords must have shape (F, 3, 2)")
        if not np.isfinite(self.face_coords).all():
            raise ValueError("face_coords must be finite")
        a = self.face_coords[:, 1] - self.face_coords[:, 0]
        b = self.face_coords[:, 2] - self.face_coords[:, 0]
        determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        scale = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        if np.any(determinant <= 1e-14 * scale**2):
            raise ValueError("intrinsic face coordinates must be nondegenerate and positive")
        lengths: dict[tuple[int, int], float] = {}
        for face, coords in zip(self.faces, self.face_coords):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                key = tuple(sorted((int(face[i]), int(face[j]))))
                length = float(np.linalg.norm(coords[i] - coords[j]))
                if key in lengths and not np.isclose(length, lengths[key], rtol=1e-10, atol=1e-14):
                    raise ValueError("intrinsic metrics disagree along a shared edge")
                lengths[key] = length
        self.metadata = dict(self.metadata)
        for array in (self.vertices, self.faces, self.face_coords):
            array.setflags(write=False)

    @cached_property
    def areas(self) -> np.ndarray:
        a = self.face_coords[:, 1] - self.face_coords[:, 0]
        b = self.face_coords[:, 2] - self.face_coords[:, 0]
        return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    @cached_property
    def gradients(self) -> np.ndarray:
        coords = self.face_coords
        out = np.empty((len(self.faces), 3, 2))
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            out[:, i, 0] = coords[:, j, 1] - coords[:, k, 1]
            out[:, i, 1] = coords[:, k, 0] - coords[:, j, 0]
        return out / (2 * self.areas[:, None, None])

    @cached_property
    def masses(self) -> np.ndarray:
        out = np.zeros(len(self.vertices))
        np.add.at(out, self.faces.ravel(), np.repeat(self.areas / 3, 3))
        return out

    @cached_property
    def stiffness(self) -> np.ndarray:
        local = self.areas[:, None, None] * np.einsum(
            "fik,fjk->fij", self.gradients, self.gradients
        )
        out = np.zeros((len(self.vertices), len(self.vertices)))
        for i in range(3):
            for j in range(3):
                np.add.at(out, (self.faces[:, i], self.faces[:, j]), local[:, i, j])
        return out

    def topology(self) -> dict[str, Any]:
        """Check edge incidence, orientation, vertex links and boundary cycles.

        Genus is the total genus if there is more than one connected component.
        A genus is reported only for a consistently oriented manifold mesh.
        """
        edges: dict[tuple[int, int], list[int]] = {}
        links: list[list[tuple[int, int]]] = [[] for _ in self.vertices]
        adjacency: list[set[int]] = [set() for _ in self.vertices]
        for face in self.faces:
            a, b, c = map(int, face)
            for x, y in ((a, b), (b, c), (c, a)):
                key = tuple(sorted((x, y)))
                edges.setdefault(key, []).append(1 if x < y else -1)
                adjacency[x].add(y)
                adjacency[y].add(x)
            links[a].append((b, c))
            links[b].append((c, a))
            links[c].append((a, b))

        def count_components(graph: dict[int, set[int]]) -> int:
            unseen = set(graph)
            count = 0
            while unseen:
                count += 1
                stack = [unseen.pop()]
                while stack:
                    for other in graph[stack.pop()]:
                        if other in unseen:
                            unseen.remove(other)
                            stack.append(other)
            return count

        components = count_components(dict(enumerate(adjacency)))
        boundary = [edge for edge, signs in edges.items() if len(signs) == 1]
        boundary_graph: dict[int, set[int]] = {}
        for a, b in boundary:
            boundary_graph.setdefault(a, set()).add(b)
            boundary_graph.setdefault(b, set()).add(a)
        boundary_cycles = all(len(neighbors) == 2 for neighbors in boundary_graph.values())
        boundary_components = count_components(boundary_graph)
        edge_manifold = all(len(signs) <= 2 for signs in edges.values())
        orientation_consistent = edge_manifold and all(
            len(signs) == 1 or sum(signs) == 0 for signs in edges.values()
        )
        bad_links = []
        for vertex, link_edges in enumerate(links):
            graph: dict[int, set[int]] = {}
            unique = set()
            for a, b in link_edges:
                unique.add(tuple(sorted((a, b))))
                graph.setdefault(a, set()).add(b)
                graph.setdefault(b, set()).add(a)
            degrees = [len(neighbors) for neighbors in graph.values()]
            connected = count_components(graph) == 1
            if vertex in boundary_graph:
                correct_degrees = degrees.count(1) == 2 and all(d in (1, 2) for d in degrees)
            else:
                correct_degrees = bool(degrees) and all(d == 2 for d in degrees)
            if not connected or not correct_degrees or len(unique) != len(link_edges):
                bad_links.append(vertex)
        duplicate_faces = len({tuple(sorted(map(int, f))) for f in self.faces}) != len(self.faces)
        manifold = edge_manifold and boundary_cycles and not bad_links and not duplicate_faces
        euler = len(self.vertices) - len(edges) + len(self.faces)
        twice_genus = 2 * components - boundary_components - euler
        genus = (
            twice_genus // 2
            if manifold and orientation_consistent and twice_genus >= 0 and twice_genus % 2 == 0
            else None
        )
        return {
            "V": len(self.vertices), "E": len(edges), "F": len(self.faces),
            "Euler": euler, "genus": genus, "connected_components": components,
            "boundary_components": boundary_components, "boundary_edges": len(boundary),
            "closed": not boundary, "orientation_consistent": orientation_consistent,
            "manifold": manifold, "edge_manifold": edge_manifold,
            "vertex_links_valid": not bad_links, "invalid_vertex_links": bad_links,
            "boundary_cycles_valid": boundary_cycles, "duplicate_faces": duplicate_faces,
        }

    @cached_property
    def _spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        inv_sqrt_mass = 1 / np.sqrt(self.masses)
        operator = inv_sqrt_mass[:, None] * self.stiffness * inv_sqrt_mass[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh((operator + operator.T) / 2)
        tolerance = 1e-11 * max(1.0, float(np.max(np.abs(eigenvalues))))
        if eigenvalues.min() < -tolerance:
            raise ArithmeticError("assembled Laplace operator is not positive semidefinite")
        eigenvalues[np.abs(eigenvalues) < tolerance] = 0
        modes = inv_sqrt_mass[:, None] * eigenvectors
        for column in range(modes.shape[1]):
            index = int(np.argmax(np.abs(modes[:, column])))
            if modes[index, column] < 0:
                modes[:, column] *= -1
        return eigenvalues, modes

    def laplace_spectrum(self, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the lowest eigenvalues and mass-orthonormal vertex modes.

        Boundary vertices are free: this corresponds to the natural Neumann
        scalar Laplacian.  It does not impose a WZW boundary condition.  Dense
        diagonalization is intended for small CPU experiments, not large meshes.
        """
        if isinstance(width, bool) or int(width) != width or not 1 <= width <= len(self.vertices):
            raise ValueError("width must be an integer between 1 and V")
        eigenvalues, modes = self._spectrum
        return eigenvalues[:int(width)].copy(), modes[:, :int(width)].copy()

    def spectral_features(self, width: int) -> np.ndarray:
        """Return V by width features, including a zero mode."""
        return self.laplace_spectrum(width)[1]

    def fourier_features(self, width: int) -> np.ndarray:
        """Real, mass-orthonormal Fourier features on the regular flat torus.

        Sampled aliases and zero sine modes are removed by Gram--Schmidt.
        These functions are subsequently interpreted as piecewise linear fields.
        """
        if self.metadata.get("construction") != "flat_torus":
            raise ValueError("Fourier coordinates are available only for flat_torus")
        if isinstance(width, bool) or int(width) != width or not 1 <= width <= len(self.vertices):
            raise ValueError("width must be an integer between 1 and V")
        n = int(self.metadata["n"])
        coordinates = np.asarray(self.metadata["parameter_coordinates"])
        modes = [np.ones(len(self.vertices)) / np.sqrt(self.masses.sum())]
        frequencies = [(i, j) for i in range(-(n // 2), n // 2 + 1)
                       for j in range(-(n // 2), n // 2 + 1) if j > 0 or (j == 0 and i > 0)]
        frequencies.sort(key=lambda k: (k[0]**2 + k[1]**2, k[0], k[1]))
        for frequency in frequencies:
            phase = 2 * np.pi * (coordinates @ np.asarray(frequency))
            for candidate in (np.cos(phase), np.sin(phase)):
                if len(modes) >= width:
                    return np.column_stack(modes)
                for _ in range(2):
                    for mode in modes:
                        candidate -= np.dot(self.masses * mode, candidate) * mode
                norm = np.sqrt(np.dot(self.masses, candidate**2))
                if norm > 1e-10 * np.sqrt(self.masses.sum()):
                    modes.append(candidate / norm)
        if len(modes) < width:
            raise ArithmeticError("insufficient independent Fourier features")
        return np.column_stack(modes[:int(width)])


def _grid_size(n: int, minimum: int) -> int:
    if isinstance(n, bool) or int(n) != n or n < minimum:
        raise ValueError(f"n must be an integer at least {minimum}")
    return int(n)


def flat_torus(n: int = 6, length: float = 1.0) -> Surface:
    """Square flat torus of side length, with a decorative torus embedding."""
    n = _grid_size(n, 3)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length must be positive and finite")
    parameters = np.array([(i / n, j / n) for j in range(n) for i in range(n)])
    u, v = (2 * np.pi * parameters).T
    vertices = np.column_stack(((2 + 0.65 * np.cos(v)) * np.cos(u),
                                (2 + 0.65 * np.cos(v)) * np.sin(u), 0.65 * np.sin(v)))
    faces, coords = [], []
    h = length / n
    index = lambda i, j: (j % n) * n + i % n
    for j in range(n):
        for i in range(n):
            a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
            faces.extend(((a, b, c), (a, c, d)))
            coords.extend(([[0, 0], [h, 0], [h, h]], [[0, 0], [np.sqrt(2) * h, 0], [h / np.sqrt(2), h / np.sqrt(2)]]))
    return Surface("flat_torus", vertices, np.array(faces), np.array(coords), {
        "construction": "flat_torus", "n": n, "length": float(length),
        "parameter_coordinates": parameters.tolist(), "uv": parameters.tolist(),
        "frame_angles": np.tile([0.0, np.pi / 4], n * n).tolist(),
        "metric": "intrinsic square flat torus",
        "embedding_is_metric": False, "uniformized": True,
    })


def plane_patch(n: int = 6, length: float = 1.0) -> Surface:
    """Finite square patch of the Euclidean plane; not the infinite plane."""
    n = _grid_size(n, 1)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length must be positive and finite")
    vertices = np.array([(length * (i / n - 0.5), length * (j / n - 0.5), 0)
                         for j in range(n + 1) for i in range(n + 1)])
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, d = a + 1, a + n + 1
            c = d + 1
            faces.extend(((a, b, c), (a, c, d)))
    return Surface("plane_patch", vertices, np.array(faces), metadata={
        "construction": "plane_patch", "n": n, "length": float(length),
        "metric": "finite Euclidean square", "infinite_plane": False,
        "frame_angles": np.tile([0.0, np.pi / 4], n * n).tolist(),
        "boundary_condition": "unspecified for group fields; scalar features use natural Neumann",
    })


def sphere(refinement: int = 1, radius: float = 1.0) -> Surface:
    """Octahedral sphere refined by radial midpoint projection.

    Each face has its chordal Euclidean metric.  Curvature is concentrated at
    vertices; the metric approaches the round sphere as refinement increases.
    """
    refinement = _grid_size(refinement, 0)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    vertices = [np.array(x, dtype=float) for x in
                ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
             (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    for _ in range(refinement):
        midpoints: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            edge = tuple(sorted((a, b)))
            if edge not in midpoints:
                point = vertices[a] + vertices[b]
                point = point / np.linalg.norm(point)
                midpoints[edge] = len(vertices)
                vertices.append(point)
            return midpoints[edge]

        refined = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        faces = refined
    return Surface("sphere", radius * np.array(vertices), np.array(faces), metadata={
        "construction": "sphere", "refinement": refinement, "radius": float(radius),
        "metric": "piecewise-flat chordal approximation to the round sphere",
        "curvature": "cone curvature at vertices", "uniformized": False,
    })


def connected_sum_genus(genus: int, n: int = 6) -> Surface:
    """Glue triangular holes in flat tori to make an oriented genus-g mesh.

    All triangle metrics are inherited from the flat tori.  New cone curvature
    occurs at the seams.  This is not a constant-curvature metric, does not
    specify arbitrary conformal moduli, and its display coordinates may fold.
    """
    genus = _grid_size(genus, 1)
    n = _grid_size(n, 4)
    if genus == 1:
        return flat_torus(n)
    base = flat_torus(n)
    count = len(base.vertices)
    vertices = np.concatenate([base.vertices + np.array([6.0 * copy, 0, 0]) for copy in range(genus)])
    parent = np.arange(len(vertices))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = int(parent[value])
        return value

    def union(a: int, b: int) -> None:
        parent[find(b)] = find(a)

    incoming_face = 2 * ((n // 2) * n + n // 2)
    outgoing_face = 0
    removed: list[set[int]] = [set() for _ in range(genus)]
    for copy in range(genus - 1):
        left = base.faces[outgoing_face] + copy * count
        right = base.faces[incoming_face] + (copy + 1) * count
        # Reverse orientation while fixing the right-angle vertex.
        # An arbitrary swap would identify a leg with the hypotenuse.
        for a, b in zip(left, right[[2, 1, 0]]):
            union(int(a), int(b))
        removed[copy].add(outgoing_face)
        removed[copy + 1].add(incoming_face)
    representatives = np.array([find(i) for i in range(len(vertices))])
    unique, inverse = np.unique(representatives, return_inverse=True)
    display = np.zeros((len(unique), 3))
    np.add.at(display, inverse, vertices)
    display /= np.bincount(inverse)[:, None]
    faces, coords = [], []
    for copy in range(genus):
        for index, face in enumerate(base.faces):
            if index not in removed[copy]:
                faces.append(inverse[face + copy * count])
                coords.append(base.face_coords[index])
    result = Surface(f"genus_{genus}", display, np.array(faces), np.array(coords), {
        "construction": "connected_sum_tori", "genus_requested": genus, "n": n,
        "metric": "piecewise-flat metric inherited from torus triangles",
        "curvature": "cone curvature at gluing vertices", "uniformized": False,
        "embedding_is_metric": False, "conformal_moduli_controlled": False,
    })
    topology = result.topology()
    if not topology["manifold"] or not topology["orientation_consistent"] or topology["genus"] != genus:
        raise ArithmeticError("connected-sum construction failed its manifold audit")
    return result


def remove_faces(surface: Surface, face_indices: list[int] | np.ndarray) -> Surface:
    """Excise specified faces, preserving intrinsic metrics and compacting vertices.

    The result must remain an oriented manifold with boundary.  Adjacent holes
    may merge; faces meeting at just a vertex may create an invalid link and are
    rejected.  Excision alone does not define a physical WZW boundary condition
    or a puncture insertion.
    """
    indices = np.asarray(face_indices)
    if indices.ndim != 1 or (indices.size and not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("face_indices must be a one-dimensional list of integers")
    indices = indices.astype(np.int64)
    if indices.size and (indices.min() < 0 or indices.max() >= len(surface.faces)):
        raise ValueError("removed face index outside the face array")
    keep = np.ones(len(surface.faces), dtype=bool)
    keep[indices] = False
    if not keep.any():
        raise ValueError("cannot remove every face")
    retained = surface.faces[keep]
    used, inverse = np.unique(retained, return_inverse=True)
    metadata = dict(surface.metadata)
    metadata.update({"construction": "face_excision", "parent_construction": surface.metadata.get("construction"),
                     "excised_faces": np.unique(indices).tolist(), "puncture_operator_inserted": False,
                     "boundary_condition": "unspecified for group fields; scalar features use natural Neumann"})
    for key in ("parameter_coordinates", "uv"):
        if key in metadata:
            metadata[key] = np.asarray(metadata[key])[used].tolist()
    if "frame_angles" in metadata:
        metadata["frame_angles"] = np.asarray(metadata["frame_angles"])[keep].tolist()
    result = Surface(surface.name + "_with_boundary", surface.vertices[used], inverse.reshape(-1, 3),
                     surface.face_coords[keep], metadata)
    topology = result.topology()
    if not topology["manifold"] or not topology["orientation_consistent"]:
        raise ValueError("face excision does not leave an oriented manifold with boundary")
    return result
