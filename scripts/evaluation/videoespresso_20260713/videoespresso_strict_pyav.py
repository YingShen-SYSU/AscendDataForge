from __future__ import annotations

import time
from pathlib import Path
from typing import Any


BACKEND_NAME = "videoespresso_strict_pyav_v1"
_PREVIOUS_ERROR_KEY = "_videoespresso_strict_pyav_previous_error"


class StrictPyAVDecodeError(RuntimeError):
    """A video could not supply every requested frame; the underlying exception is preserved."""


def uniform_frame_indices(start_frame: int, end_frame: int, nframes: int) -> list[int]:
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError(f"Invalid frame interval: [{start_frame}, {end_frame}]")
    available = end_frame - start_frame + 1
    if nframes < 2 or nframes > available:
        raise ValueError(f"nframes={nframes} is invalid for {available} available frames")
    if nframes == 1:
        return [start_frame]
    step = (end_frame - start_frame) / (nframes - 1)
    return [round(start_frame + index * step) for index in range(nframes)]


def _total_frames(stream: Any, container: Any, fps: float) -> tuple[int, str]:
    declared = int(stream.frames or 0)
    if declared > 0:
        return declared, "stream.frames"
    if stream.duration is not None and stream.time_base is not None:
        inferred = int(round(float(stream.duration * stream.time_base) * fps))
        if inferred > 0:
            return inferred, "stream.duration_x_fps"
    if container.duration is not None:
        import av

        inferred = int(round(float(container.duration) / float(av.time_base) * fps))
        if inferred > 0:
            return inferred, "container.duration_x_fps"
    raise StrictPyAVDecodeError("PyAV exposed no usable frame-count or duration metadata")


def read_video_strict_pyav(ele: dict[str, Any], vision_process: Any) -> tuple[Any, dict[str, Any], float]:
    previous = ele.pop(_PREVIOUS_ERROR_KEY, None)
    if previous is not None:
        raise previous

    import av
    import numpy as np
    import torch

    video_value = str(ele["video"])
    video_path = video_value[7:] if video_value.startswith("file://") else video_value
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    started = time.perf_counter()
    try:
        with av.open(str(path), metadata_errors="ignore") as container:
            if not container.streams.video:
                raise StrictPyAVDecodeError(f"No video stream: {path}")
            stream = container.streams.video[0]
            if stream.average_rate is None:
                raise StrictPyAVDecodeError(f"Missing average frame rate: {path}")
            fps = float(stream.average_rate)
            total_frames, frame_count_source = _total_frames(stream, container, fps)
            start_frame, end_frame, segment_frames = vision_process.calculate_video_frame_range(
                ele,
                total_frames,
                fps,
            )
            nframes = vision_process.smart_nframes(
                ele,
                total_frames=segment_frames,
                video_fps=fps,
            )
            target_indices = uniform_frame_indices(start_frame, end_frame, nframes)

            # Avoid the resource blow-up observed when torchvision stores and RGB-converts all 11,250 frames.
            stream.codec_context.thread_count = 1
            selected: list[Any] = []
            target_offset = 0
            last_target = target_indices[-1]
            decoded_frames = 0
            for decoded_index, frame in enumerate(container.decode(stream)):
                decoded_frames = decoded_index + 1
                if target_offset < len(target_indices) and decoded_index == target_indices[target_offset]:
                    array = frame.to_ndarray(format="rgb24")
                    if array.ndim != 3 or array.shape[2] != 3:
                        raise StrictPyAVDecodeError(
                            f"Unexpected RGB frame shape at index {decoded_index}: {array.shape}"
                        )
                    selected.append(torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1))
                    target_offset += 1
                if decoded_index >= last_target:
                    break

            if target_offset != len(target_indices):
                missing = target_indices[target_offset:]
                raise StrictPyAVDecodeError(
                    f"Decoded {decoded_frames} frames but missed requested indices {missing} for {path}"
                )
            video = torch.stack(selected)
    except StrictPyAVDecodeError as exc:
        ele[_PREVIOUS_ERROR_KEY] = exc
        raise
    except Exception as exc:
        wrapped = StrictPyAVDecodeError(
            f"Strict PyAV decode failed for {path}: {type(exc).__module__}.{type(exc).__name__}: {exc}"
        )
        ele[_PREVIOUS_ERROR_KEY] = wrapped
        raise wrapped from exc

    sample_fps = nframes / max(segment_frames, 1) * fps
    metadata = {
        "fps": fps,
        "frames_indices": target_indices,
        # Match qwen-vl-utils' torchcodec contract exactly so Transformers can
        # construct VideoMetadata for Qwen3-VL without accepting private fields.
        "total_num_frames": segment_frames,
        "video_backend": BACKEND_NAME,
    }
    return video, metadata, sample_fps


def install_strict_pyav_backend() -> dict[str, Any]:
    import av
    import qwen_vl_utils.vision_process as vision_process

    def backend(ele: dict[str, Any]) -> tuple[Any, dict[str, Any], float]:
        return read_video_strict_pyav(ele, vision_process)

    # qwen-vl-utils catches a primary backend exception and calls the torchvision slot.
    # Point both slots at the strict implementation so a retry re-raises the preserved real error.
    vision_process.VIDEO_READER_BACKENDS[BACKEND_NAME] = backend
    vision_process.VIDEO_READER_BACKENDS["torchvision"] = backend
    vision_process.FORCE_QWENVL_VIDEO_READER = BACKEND_NAME
    vision_process.get_video_reader_backend.cache_clear()
    return {
        "video_backend": BACKEND_NAME,
        "av_version": av.__version__,
        "av_error_type": "av.error.FFmpegError",
        "decoder_thread_count": 1,
        "empty_exception_handlers": False,
    }
