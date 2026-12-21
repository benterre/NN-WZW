"""Create a disposable workspace for the original Section 5 drivers."""
from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copytree

ARCHIVE = Path(__file__).resolve().parents[1] / "paper_numerical_archive/2026-11-04"
UPGRADE = ARCHIVE / "section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104"
CHARGED = ARCHIVE / "charged_response"

APPENDIX_E_OUTPUTS = {
    Path("."): {"scoring", "replay", "fresh_replay_logs"},
    Path("confirmatory"): {
        "transfer", "transfer_capabilities", "compression", "transfer_manifest.json",
        "compression_manifest.json", "TRANSFER_SEALED.json", "COMPRESSION_SEALED.json",
        "COMPRESSION_ADAPTIVE_SEALED.json",
    },
}
CROWN = Path("section5_crown_20261104")
CHARGED_OUTPUTS = {
    CROWN / "continuum": {"GRADE3_PROTOCOL.json", "GRADE4_PROTOCOL.json"},
    CROWN / "learning": {"pure", "NO_REFIT_PROTOCOL.json", "GRADE4_NO_REFIT_PROTOCOL.json"},
}


def prepare(campaign, destination, fresh):
    source = UPGRADE if campaign == "appendix-e" else CHARGED
    outputs = APPENDIX_E_OUTPUTS if campaign == "appendix-e" else CHARGED_OUTPUTS
    if destination.is_relative_to(ARCHIVE.parent):
        raise ValueError("Choose a replay destination outside the archived release.")
    if campaign == "appendix-e" and fresh:
        excluded = [folder / entry for folder, entries in outputs.items() for entry in entries]
        for protocol in ("S5-T2", "S5-C2"):
            frozen = json.loads((source / "protocols" / f"{protocol}.json").read_text())
            for filename in frozen["dependencies_sha256"]:
                if any(Path(filename).is_relative_to(entry) for entry in excluded):
                    raise ValueError(f"The fresh workspace would omit a frozen dependency: {filename}")

    def ignore_generated(directory, names):
        return outputs.get(Path(directory).relative_to(source), set()).intersection(names)

    copytree(source, destination, ignore=ignore_generated if fresh else None)
    if campaign == "appendix-e" and not fresh:
        # The verifier rebuilds the compressed Gram in full coordinates.
        # Use the serialized projection used to make the scored predictions.
        replay = destination / "src/replay.py"
        source_text = replay.read_text(encoding="utf-8")
        original = "value=r.task.phi[label].numpy()@"
        if source_text.count(original) != 1:
            raise ValueError("The archived compression verifier changed.")
        replay.write_text(
            source_text.replace(original, "value=saved[f'{label}_phi']@"), encoding="utf-8",
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("campaign", choices=("appendix-e", "charged-response"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Prepare empty confirmation outputs")
    args = parser.parse_args()
    prepare(args.campaign, args.destination.resolve(), args.fresh)
