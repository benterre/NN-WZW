"""Freeze full bosonic parent/current/stress circuits for all 16 targets.

Factorization changes storage, not the elementary-normal polynomial or the
affine denominator subtraction. Numeric correlator integration is a separate
phase: successfully building these models is not numerical validation.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import pickle
import shutil
import time

from wzw_progress import ProgressRun
from readout_circuit import Circuit


def generators(n):
    specs, scales = [], []
    for size in range(2, n+1):
        for i in range(size-1):
            j = size-1
            specs.extend(({(i, j): (F(1, 2), F(0)), (j, i): (F(1, 2), F(0))},
                          {(i, j): (F(0), F(-1, 2)), (j, i): (F(0), F(1, 2))}))
            scales.extend((1., 1.))
        diagonal = {(i, i): (F(1, 2), F(0)) for i in range(size-1)}
        diagonal[(size-1, size-1)] = F(1-size, 2), F(0)
        specs.append(diagonal); scales.append(math.sqrt(2/((size-1)*size)))
    return [{(n-1-i, n-1-j): value for (i, j), value in spec.items()} for spec in specs], scales


def currents(engine, matrix, n):
    specs, scales = generators(n)
    answer = []
    for spec, scale in zip(specs, scales):
        real = engine.linear((matrix[j][i], c[0]) for (i, j), c in spec.items())
        imaginary = engine.linear((matrix[j][i], c[1]) for (i, j), c in spec.items())
        answer.append({"real": real, "imaginary": imaginary, "scale": scale})
    return answer, specs


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--products", default="4,6,8,9,10,12,15,16,20,25")
    parser.add_argument("--max-nodes", type=int, default=2000000)
    parser.add_argument("--max-memberships", type=int, default=50000000)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    sources = {name: digest(Path(__file__).parent/name) for name in ("build_rank_circuits.py", "readout_circuit.py")}
    protocol = {"source_sha256": sources, "arguments": vars(args)|{"output": str(args.output)},
                "scope": "freeze actual current and full affine-normal coset stress readouts; no finite expectation substituted"}
    protocol_file = args.output/"protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError("Use a new output for changed model-building source/protocol")
    protocol_file.write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    snapshot = args.output/"source"; snapshot.mkdir(exist_ok=True)
    for name in sources:
        shutil.copy2(Path(__file__).parent/name, snapshot/name)
    result = {"scope": "actual complete readouts; finite correlators still require integration", "parents": [], "models": {},
              "source_sha256": sources}
    with ProgressRun(name="Full SU(n)k readout circuits", description="Exact parent recursion and affine normal products; no quotient shortening") as reporter:
        for product in reporter.track(list(map(int, args.products.split(","))), description="Parent circuits", unit="parents"):
            target = args.output/f"parent_{product}.pkl"
            record_file = args.output/f"parent_{product}.json"
            if target.exists() and record_file.exists():
                record = json.loads(record_file.read_text())
                result["parents"].append(record)
                for identity in record["models"]:
                    result["models"][identity] = {"file": target.name, "parent": product}
                continue
            engine = Circuit(args.max_nodes, args.max_memberships)
            start = time.perf_counter()
            parent, parent_stress = engine.parent(product, 1)
            roots, models = {"parent_matrix": parent, "parent_stress": parent_stress}, {}
            factorizations = [(n, product//n) for n in range(2, 6) if product % n == 0 and n <= product//n <= 5]
            for small, large in factorizations:
                first = engine.embed(parent, small, large)
                second = engine.embed(parent, small, large, True)
                with reporter.task(f"SU({product}) denominator affine products", total=2, unit="sectors") as task:
                    t_first = engine.affine_stress(first, large); task.advance()
                    t_second = engine.affine_stress(second, small); task.advance()
                for n, k, physical, denominator in ((small, large, first, t_second),
                                                     (large, small, second, t_first)):
                    if small == large and models:
                        continue
                    identity = f"B{n}{k}"
                    js, basis = currents(engine, physical, n)
                    stress = engine.linear(((parent_stress, 1), (denominator, -1)))
                    models[identity] = {"n": n, "k": k, "currents": js, "matrix": physical,
                        "stress": stress, "generators": basis, "tensor_order": [small, large],
                        "stress_policy": "full same-parent denominator subtraction; affine normal product",
                        "finite_law": "draft asymmetric; main shared W and scalar phases; control independent-pairs"}
            roots["models"] = models
            # Bound method caches retain instances: clear before serializing and
            # releasing a complete parent so old graphs do not leak into the next.
            engine.partial.cache_clear(); engine.derivative.cache_clear(); engine.expand.cache_clear()
            with target.open("wb") as stream:
                pickle.dump({"circuit": engine, "roots": roots}, stream, protocol=5)
            record = {"product": product, "nodes": len(engine.nodes), "dependency_memberships": engine.memberships,
                      "models": list(models), "seconds": time.perf_counter()-start,
                      "data_file": target.name, "sha256": digest(target), "bytes": target.stat().st_size}
            record_file.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
            result["parents"].append(record)
            for identity in models:
                result["models"][identity] = {"file": target.name, "parent": product}
            (args.output/"manifest.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
            print(record, flush=True)
            del engine, parent, roots, models
        for n in reporter.track(range(2, 6), description="Direct physical ranks", unit="ranks"):
            for k in range(2, 6):
                identity = f"A{n}{k}"
                target = args.output/f"{identity}.pkl"
                engine = Circuit(args.max_nodes, args.max_memberships)
                matrix, stress = engine.parent(n, k)
                js, basis = currents(engine, matrix, n)
                model = {"n": n, "k": k, "currents": js, "matrix": matrix, "stress": stress,
                         "generators": basis, "stress_policy": "canonical direct free stress"}
                engine.partial.cache_clear(); engine.derivative.cache_clear(); engine.expand.cache_clear()
                with target.open("wb") as stream:
                    pickle.dump({"circuit": engine, "roots": {"models": {identity: model}}}, stream, protocol=5)
                result["models"][identity] = {"file": target.name, "sha256": digest(target), "nodes": len(engine.nodes)}
                del engine
        (args.output/"manifest.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
