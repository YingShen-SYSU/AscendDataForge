from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Expose the decoder exception hidden by torchvision's removed av.AVError handler."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--nframes", type=int, default=16)
    parser.add_argument("--image-patch-size", type=int, default=14)
    parser.add_argument("--min-pixels", type=int, default=100352)
    parser.add_argument("--max-pixels", type=int, default=151200)
    return parser.parse_args()


def exception_record(exc: BaseException) -> dict[str, Any]:
    chain: list[dict[str, str]] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(
            {
                "module": type(current).__module__,
                "type": type(current).__name__,
                "message": str(current),
                "repr": repr(current),
            }
        )
        current = current.__cause__ or current.__context__
    return {"exception_chain": chain}


def main() -> int:
    args = parse_args()
    if not args.video.is_file():
        raise FileNotFoundError(args.video)

    import av
    import torchvision

    original_av_error = getattr(av, "AVError", None)

    class DiagnosticNeverCatch(Exception):
        """Intentionally does not match PyAV exceptions; diagnostics only."""

    av.AVError = DiagnosticNeverCatch
    started = time.perf_counter()
    try:
        from qwen_vl_utils import fetch_video

        video, sample_fps = fetch_video(
            {
                "type": "video",
                "video": str(args.video.resolve()),
                "nframes": args.nframes,
                "min_pixels": args.min_pixels,
                "max_pixels": args.max_pixels,
            },
            image_patch_size=args.image_patch_size,
            return_video_sample_fps=True,
            return_video_metadata=False,
        )
        result = {
            "status": "unexpected_success",
            "video": str(args.video.resolve()),
            "video_shape": list(video.shape),
            "sample_fps": sample_fps,
            "runtime_sec": time.perf_counter() - started,
            "av_version": av.__version__,
            "torchvision_version": torchvision.__version__,
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except BaseException as exc:  # diagnostic must preserve the real exception type and chain
        result = {
            "status": "reproduced",
            "video": str(args.video.resolve()),
            "runtime_sec": time.perf_counter() - started,
            "av_version": av.__version__,
            "torchvision_version": torchvision.__version__,
            **exception_record(exc),
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        traceback.print_exc(file=sys.stderr)
        return 2
    finally:
        if original_av_error is None:
            delattr(av, "AVError")
        else:
            av.AVError = original_av_error


if __name__ == "__main__":
    raise SystemExit(main())
