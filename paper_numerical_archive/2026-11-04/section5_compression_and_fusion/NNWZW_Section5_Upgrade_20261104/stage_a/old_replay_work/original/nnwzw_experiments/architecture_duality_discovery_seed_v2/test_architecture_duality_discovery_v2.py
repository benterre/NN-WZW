from architecture_duality_discovery_v2 import run_scan


def test_expanded_scan_has_no_unexplained_collisions():
    result = run_scan()
    assert result["unexplained_collisions"] == []
    labels = [set(x["labels"]) for x in result["collisions"]]
    assert {"B2_6:tensor_orbits", "D3_5:resolved_packets"} in labels
    assert {"C2_3:full", "C3_2:full", "B2_3:full"} in labels
