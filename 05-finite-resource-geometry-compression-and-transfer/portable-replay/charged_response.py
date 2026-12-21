"""Replay the charged-response release in the archived public KZ basis."""
import argparse
import json
import subprocess
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from wzw_progress import ProgressRun


def conjugating_basis(actual, archived):
    """Determine the basis from two endpoints, then test the interior points."""
    dimension = actual.shape[-1]
    identity = np.eye(dimension)
    endpoints = (0, len(actual) - 1)
    equations = np.concatenate([
        np.kron(identity, actual[index]) - np.kron(archived[index].T, identity)
        for index in endpoints
    ])
    _, singular_values, right = np.linalg.svd(equations)
    if singular_values[-1] > 1e-10 or singular_values[-2] < 1e-7:
        raise ValueError(f"Public KZ basis is undetermined: {singular_values}")
    raw = right[-1].conj().reshape((dimension, dimension), order="F")
    left_polar, _, right_polar = np.linalg.svd(raw)
    change = left_polar @ right_polar
    adjoint = change.conj().T
    interior_error = float(np.max(np.abs(adjoint @ actual[1:-1] @ change - archived[1:-1])))
    if interior_error > 1e-10:
        raise ValueError(f"Public KZ transport disagrees at held-out positions: {interior_error:.3g}")
    return np.real_if_close(change)


def rewrite_coordinates(system, change):
    return {
        **system,
        "basis": system["basis"] @ change,
        **{
            key: change.conj().T @ matrix @ change
            for key, matrix in system.items()
            if key.startswith(("omega_", "residue_"))
        },
    }


def check_physical_rebuild(crown, workspace):
    """Rebuild grade-three states and compare contractions in the frozen basis."""
    extractor = sys.modules["_crown_determinant_fixtures"]
    workspace.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="physical-", dir=workspace) as temporary:
        target = Path(temporary)
        subprocess.run(
            [
                sys.executable, str(crown.ROOT / "audit/build_physical_portable.py"),
                "3", "--output", str(target),
            ],
            check=True, cwd=crown.ROOT,
        )
        records = []
        for side in ("su2_3", "su3_2"):
            name = f"{side}_grade3_physical_capability.npz"
            with np.load(target / name) as rebuilt, np.load(crown.ROOT / "audit" / name) as saved:
                assert str(rebuilt["sectors_json"]) == str(saved["sectors_json"])
                assert str(rebuilt["labels_json"]) == str(saved["labels_json"])
                sectors = json.loads(str(rebuilt["sectors_json"]))
                groups = extractor.groups_of(sectors)
                rng = np.random.default_rng(481104)
                gamma = np.zeros((4, 4), complex)
                for i, j in np.ndindex(gamma.shape):
                    if (i - j) % 2 == 0:
                        gamma[i, j] = rng.normal() + 1j * rng.normal()
                maximum = 0.0
                for channel in range(2):
                    fresh_frame = rebuilt[f"c{channel}_phi"]
                    saved_frame = saved[f"c{channel}_phi"]
                    change = saved_frame @ np.linalg.pinv(fresh_frame)
                    if not np.allclose(change @ fresh_frame, saved_frame, rtol=0, atol=1e-10):
                        raise ValueError(f"Rebuilt and archived invariant spaces differ for {side}, channel {channel}")
                    for grade in range(4):
                        key = f"c{channel}_n{grade}_CAR_coefficient"
                        car_error = float(np.max(np.abs(change @ rebuilt[key] - saved[key])))
                        actual = extractor.direct_coeff(rebuilt, sectors, groups, gamma, channel, grade)
                        expected = extractor.direct_coeff(saved, sectors, groups, gamma, channel, grade)
                        det_error = float(np.max(np.abs(change @ actual - expected)) / max(1.0, np.max(np.abs(expected))))
                        maximum = max(maximum, car_error, det_error)
                if maximum >= 1e-10:
                    raise ValueError(f"Rebuilt physical contractions differ for {side}: {maximum:.3g}")
                records.append({"side": side, "largest_invariant_rebuild_error": maximum})
    return {"status": "PASS grade-three physical rebuild in the archived invariant basis", "records": records}
def replay(release, output, progress):
    spec = spec_from_file_location("crown_archive_verifier", release / "verify_release.py")
    crown = module_from_spec(spec)
    sys.modules[spec.name] = crown
    spec.loader.exec_module(crown)
    old = crown.module("previous_archive_verifier", crown.OLD / "verify_release.py")
    sys.path.insert(0, str(crown.OLD / "inputs/vendor"))
    from nnwzw.blocks import kz

    real_kz_system = kz.kz_system
    crown_public_kz = crown.public_kz

    def archive_public_kz(old_verifier):
        with np.load(crown.ROOT / "continuum/GRADE3_RESPONSES.npz") as reference:
            coordinates = {
                (2, 2, 3, 3): reference["su2_3_KZ"],
                (3, 3, 3, 3): reference["su3_2_KZ"],
            }
            positions = reference["x"]

        def kz_in_archive_basis(gens_per_site, dims, k_plus_h):
            system = real_kz_system(gens_per_site, dims, k_plus_h)
            if k_plus_h != 5 or tuple(dims) not in coordinates:
                return system
            actual = old.transports(system, positions)
            change = conjugating_basis(actual, coordinates[tuple(dims)])
            return rewrite_coordinates(system, change)

        with patch.object(kz, "kz_system", kz_in_archive_basis):
            return crown_public_kz(old_verifier)

    def checked_public_kz(old_verifier):
        with progress.task("Public KZ transport and pairings", total=None, unit="check") as task:
            result = archive_public_kz(old_verifier)
            task.advance()
            return result

    def checked_fock_rebuild():
        with progress.task("Rebuild grade-three charged states", total=1, unit="rebuild") as task:
            result = check_physical_rebuild(crown, output.parent)
            task.advance()
            return result

    with (
        patch.object(crown, "public_kz", checked_public_kz),
        patch.object(crown, "fock_rebuild", checked_fock_rebuild),
    ):
        with patch.object(sys, "argv", [str(release / "verify_release.py"), "--output", str(output)]):
            crown.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    release, output = args.release.resolve(), args.output.resolve()
    archive = Path(__file__).resolve().parents[1] / "paper_numerical_archive"
    if release.is_relative_to(archive) or output.is_relative_to(archive):
        parser.error("Use a disposable copy of the release and an output path outside the archive.")
    progress = ProgressRun(
        "Charged response release replay",
        "Public KZ basis, physical determinants and frozen predictions",
    )
    with progress:
        with progress.task("Verify the charged response release", total=1, unit="release") as task:
            replay(release, output, progress)
            task.advance()
