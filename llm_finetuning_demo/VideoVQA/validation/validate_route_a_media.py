#!/usr/bin/env python3
"""Fail-closed validation for all official Route A frame references."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--frame-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-rows", type=int)
    parser.add_argument("--expected-frames", type=int)
    args = parser.parse_args()
    if (args.expected_rows is None) != (args.expected_frames is None):
        raise ValueError("expected-rows and expected-frames must be supplied together")

    rows = []
    with Path(args.annotations).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    requested = sorted(
        {
            str(PurePosixPath(p))
            for row in rows
            for p in row.get("core_frames_paths", row.get("keyframes_path", []))
        }
    )
    root = Path(args.frame_root)
    missing, decode_errors = [], []
    total_bytes = 0
    digest = hashlib.sha256()
    for relative in requested:
        path = root.joinpath(*PurePosixPath(relative).parts)
        if not path.is_file():
            missing.append(relative)
            continue
        total_bytes += path.stat().st_size
        try:
            with Image.open(path) as image:
                image.load()
                if image.width <= 0 or image.height <= 0:
                    raise ValueError(f"invalid dimensions {image.size}")
                fingerprint = f"{relative}\0{path.stat().st_size}\0{image.format}\0{image.width}x{image.height}\n"
                digest.update(fingerprint.encode("utf-8"))
        except Exception as exc:
            decode_errors.append({"path": relative, "error": repr(exc)})
    observed_contract = (len(rows), len(requested))
    expected_contract = (
        (args.expected_rows, args.expected_frames)
        if args.expected_rows is not None and args.expected_frames is not None
        else None
    )
    contract_matches = expected_contract is None or expected_contract == observed_contract
    content_nonempty = bool(rows) and bool(requested)
    result = {
        "status": "passed" if contract_matches and content_nonempty and not missing and not decode_errors else "failed",
        "expected_contract": expected_contract,
        "rows": len(rows),
        "unique_frames": len(requested),
        "total_bytes": total_bytes,
        "media_fingerprint_sha256": digest.hexdigest(),
        "missing_count": len(missing),
        "missing_head": missing[:20],
        "decode_error_count": len(decode_errors),
        "decode_errors_head": decode_errors[:20],
    }
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
