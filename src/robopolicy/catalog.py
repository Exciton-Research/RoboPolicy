"""A scoped release/evidence inventory, not a ranking of unrelated tasks."""

import os
from pathlib import Path

from .artifacts import read_json, sha256, write_json
from .releases import verify_release


def catalog_results(root, output):
    root, output = Path(root).resolve(), Path(output)
    if not root.is_dir():
        raise ValueError("Choose an existing model release directory")
    entries = []
    for file in sorted(root.rglob("release.json")):
        release = verify_release(file.parent)
        evidence = read_json(file.parent / "results/evaluation.json")
        binding = read_json(file.parent / "workbench.json")
        receipt = file.parent.parent / (file.parent.name + ".publication.json")
        publication = read_json(receipt) if receipt.is_file() else None
        if publication and publication.get("release_sha256") != sha256(file):
            raise ValueError("Publication receipt belongs to a different release manifest")
        entries.append(
            {
                "model_id": release["model_id"],
                "version": release["version"],
                "backend": release["backend"],
                "release": file.parent.relative_to(root).as_posix(),
                "manifest_sha256": sha256(file),
                "weights_sha256": release["files"]["model.safetensors"]["sha256"],
                "source_checkpoint_sha256": release["source_checkpoint_sha256"],
                "evidence_kind": evidence["evidence_kind"],
                "metrics": evidence["metrics"],
                "scope": evidence["scope"],
                "protocol": evidence["protocol"],
                "workbench_status": binding["status"],
                "task": binding.get("task"),
                "publication": publication,
            }
        )
    if not entries:
        raise ValueError("No model releases found")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "robopolicy-results-catalog-v1",
        "release_root": os.path.relpath(root, output.parent),
        "comparison_rule": "Group by task, embodiment, observation/control contract and protocol before comparing scores.",
        "models": entries,
    }
    write_json(output.with_suffix(".json"), report)
    lines = [
        "# Model releases and evidence",
        "",
        report["comparison_rule"],
        "",
        "| Model | Backend | Evidence | Result | Workbench | Publication |",
        "|---|---|---|---|---|---|",
    ]
    for item in entries:
        metric = item["metrics"]
        if item["evidence_kind"] == "simulation":
            summary = f"{metric['successes']}/{metric['trials']} native simulated trials"
        else:
            summary = f"Native validation objective {metric['final_native_eval_loss']:g}; task success unknown"
        link = os.path.relpath(root / item["release"] / "README.md", output.parent)
        publication = item["publication"]
        publication_label = (
            "prepared locally"
            if not publication
            else ("published" if publication.get("published") else "uploaded; tag pending")
        )
        lines.append(
            f"| [{item['model_id']} {item['version']}]({link}) | {item['backend']} | {item['evidence_kind']} | {summary} | {item['workbench_status']} | {publication_label} |"
        )
    lines += [
        "",
        "These are scoped checkpoint records, not a leaderboard of general robot capability.",
        "",
    ]
    output.with_suffix(".md").write_text("\n".join(lines))
    return report
