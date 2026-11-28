from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from videoespresso_eval_common import read_json, read_jsonl, sha256_file, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze-summary", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    return parser.parse_args()


def merge_rows(
    manifest_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    recovery_rows: list[dict[str, Any]],
    manifest_sha: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors: list[str] = []
    manifest_ids = [str(row.get("id")) for row in manifest_rows]
    manifest_id_set = set(manifest_ids)
    if len(manifest_ids) != len(manifest_id_set):
        errors.append("duplicate_manifest_id")

    base_ids = [str(row.get("id")) for row in base_rows]
    recovery_ids = [str(row.get("id")) for row in recovery_rows]
    if len(base_ids) != len(set(base_ids)):
        errors.append("duplicate_base_id")
    if len(recovery_ids) != len(set(recovery_ids)):
        errors.append("duplicate_recovery_id")

    unexpected_base = sorted(set(base_ids) - manifest_id_set)
    unexpected_recovery = sorted(set(recovery_ids) - manifest_id_set)
    if unexpected_base:
        errors.append(f"unexpected_base_ids:{len(unexpected_base)}")
    if unexpected_recovery:
        errors.append(f"unexpected_recovery_ids:{len(unexpected_recovery)}")

    bad_manifest_hash_ids = sorted(
        str(row.get("id"))
        for row in [*base_rows, *recovery_rows]
        if row.get("manifest_sha256") != manifest_sha
    )
    if bad_manifest_hash_ids:
        errors.append(f"prediction_manifest_sha_mismatch:{len(bad_manifest_hash_ids)}")

    base_success = {str(row["id"]): row for row in base_rows if row.get("status") == "ok"}
    base_error_ids = sorted(str(row["id"]) for row in base_rows if row.get("status") != "ok")
    recovery_non_ok_ids = sorted(str(row["id"]) for row in recovery_rows if row.get("status") != "ok")
    if recovery_non_ok_ids:
        errors.append(f"recovery_non_ok:{len(recovery_non_ok_ids)}")
    recovery_success = {str(row["id"]): row for row in recovery_rows if row.get("status") == "ok"}

    unresolved_ids = manifest_id_set - set(base_success)
    if set(recovery_ids) != unresolved_ids:
        errors.append(
            f"recovery_id_contract:missing={len(unresolved_ids - set(recovery_ids))},"
            f"unexpected={len(set(recovery_ids) - unresolved_ids)}"
        )
    overlap_success = sorted(set(base_success) & set(recovery_success))
    if overlap_success:
        errors.append(f"recovery_overlaps_base_success:{len(overlap_success)}")

    model_names = sorted(
        {str(row.get("model_name")) for row in [*base_rows, *recovery_rows] if row.get("model_name")}
    )
    model_paths = sorted(
        {str(row.get("model_path")) for row in [*base_rows, *recovery_rows] if row.get("model_path")}
    )
    if len(model_names) != 1:
        errors.append(f"model_name_count:{len(model_names)}")
    if len(model_paths) != 1:
        errors.append(f"model_path_count:{len(model_paths)}")

    merged_map = {**base_success, **recovery_success}
    missing_merged = sorted(manifest_id_set - set(merged_map))
    unexpected_merged = sorted(set(merged_map) - manifest_id_set)
    if missing_merged:
        errors.append(f"missing_merged_ids:{len(missing_merged)}")
    if unexpected_merged:
        errors.append(f"unexpected_merged_ids:{len(unexpected_merged)}")
    merged_rows = [merged_map[row_id] for row_id in manifest_ids if row_id in merged_map]
    if any(row.get("status") != "ok" for row in merged_rows):
        errors.append("merged_contains_non_ok")

    report = {
        "errors": errors,
        "valid": not errors,
        "counts": {
            "manifest": len(manifest_rows),
            "base_records": len(base_rows),
            "base_success": len(base_success),
            "base_errors": len(base_error_ids),
            "unresolved_before_recovery": len(unresolved_ids),
            "recovery_records": len(recovery_rows),
            "recovery_success": len(recovery_success),
            "merged": len(merged_rows),
            "merged_unique_ids": len({row["id"] for row in merged_rows}),
            "merged_errors": sum(row.get("status") != "ok" for row in merged_rows),
        },
        "base_error_ids": base_error_ids,
        "recovery_non_ok_ids": recovery_non_ok_ids,
        "missing_merged_ids": missing_merged,
        "unexpected_merged_ids": unexpected_merged,
        "bad_manifest_hash_ids": bad_manifest_hash_ids,
        "model_names": model_names,
        "model_paths": model_paths,
    }
    return merged_rows, report


def main() -> int:
    args = parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Refusing to overwrite an existing merged output or summary")
    manifest_sha = sha256_file(args.manifest)
    freeze = read_json(args.freeze_summary)
    expected_manifest_sha = ((freeze.get("artifacts") or {}).get("answer_eval") or {}).get("sha256")
    manifest_rows = list(read_jsonl(args.manifest))
    base_rows = list(read_jsonl(args.base))
    recovery_rows = list(read_jsonl(args.recovery))
    merged_rows, report = merge_rows(manifest_rows, base_rows, recovery_rows, manifest_sha)

    if freeze.get("quality_gate_pass") is not True:
        report["errors"].append("quality_gate_not_passed")
    if expected_manifest_sha != manifest_sha:
        report["errors"].append("freeze_manifest_sha_mismatch")
    if len(manifest_rows) != args.expected_rows:
        report["errors"].append(f"manifest_count:{len(manifest_rows)}!={args.expected_rows}")
    report["valid"] = not report["errors"]
    report.update(
        {
            "schema_version": "videoespresso_recovery_merge_v1",
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "freeze_summary": str(args.freeze_summary.resolve()),
            "freeze_summary_sha256": sha256_file(args.freeze_summary),
            "base": str(args.base.resolve()),
            "base_sha256": sha256_file(args.base),
            "recovery": str(args.recovery.resolve()),
            "recovery_sha256": sha256_file(args.recovery),
            "output": str(args.output.resolve()),
        }
    )
    if not report["valid"]:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.summary, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    write_jsonl(temporary, merged_rows)
    written_rows = list(read_jsonl(temporary))
    written_ids = [str(row.get("id")) for row in written_rows]
    manifest_ids = [str(row.get("id")) for row in manifest_rows]
    if (
        len(written_rows) != args.expected_rows
        or written_ids != manifest_ids
        or any(row.get("status") != "ok" for row in written_rows)
    ):
        raise RuntimeError("Atomic merged-output post-write validation failed")
    os.replace(temporary, args.output)
    report["output_sha256"] = sha256_file(args.output)
    report["strict_contract"] = {
        "rows": len(written_rows),
        "unique_ids": len(set(written_ids)),
        "status_ok": sum(row.get("status") == "ok" for row in written_rows),
        "duplicates": len(written_ids) - len(set(written_ids)),
        "missing": 0,
        "unexpected": 0,
        "errors": 0,
        "manifest_sha_unchanged": True,
    }
    write_json(args.summary, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
