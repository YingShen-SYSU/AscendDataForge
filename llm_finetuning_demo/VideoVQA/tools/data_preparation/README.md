# VideoVQA 数据准备工具说明

`data_preparation/` 保存服务器本地的数据获取、选择性解压、帧物化与审计工具。此目录中的 Python 脚本依赖具体数据位置、远端归档格式或服务器运行环境，因此不提交到远程仓库；Git 仅维护本说明，记录可复用的设计与核心代码。

## 处理链路

```text
冻结 Xet 目录
  → 解析 split ZIP 中央目录
  → 根据标注选择最小归档集合
  → 下载或流式读取所需字节范围
  → 安全解压目标帧
  → 必要时从视频物化核心帧
  → 冻结可评估子集并生成完整性审计
```

## 工具职责

| 本地脚本 | 职责 | 核心约束 |
|---|---|---|
| `build_xet_archive_catalog.py` | 固定 Hugging Face Xet split archive 元数据 | 固定 revision，并验证归档对象数量 |
| `plan_selective_split_zip.py` | 解析 ZIP64 中央目录并选择所需分卷 | 不以文件名猜测偏移 |
| `build_selective_xet_manifest.py` | 将选择计划与固定 Xet 元数据连接 | 选中对象必须存在于固定 catalog |
| `remote_xet_download.py` | 下载选中 Xet 对象 | 校验 size 与 SHA-256，使用原子替换 |
| `extract_selective_xet_zip.py` | 按物理字节范围流式解压 | 支持跨分卷、CRC 和长度校验 |
| `extract_selective_image_zip.py` | 从本地 split ZIP 选择性解压标注帧 | ZIP64 解析、路径防穿越、原子写入 |
| `materialize_bench_hard_core_frames.py` | 从源视频重建缺失核心帧 | 显式记录请求位置、实际位置和哈希 |
| `freeze_bench_hard_evaluable_subset.py` | 冻结可评估子集 | 排除坏帧及训练视频重叠 |
| `audit_bench_hard_media.py` | 审计视频与帧是否唯一可解析 | 缺失视频即 fail-closed |

## 核心代码

### 1. 固定并筛选 Xet 对象

```python
files = []
for item in list_repo_tree(
    REPO_ID, repo_type="dataset", revision=REVISION,
    recursive=True, expand=True,
):
    name = getattr(item, "path", "")
    if name.startswith("VideoEspresso_train_video.z") or name == "VideoEspresso_train_video.zip":
        files.append({
            "name": name,
            "size": int(item.size),
            "sha256": item.lfs.sha256,
            "xet_hash": item.xet_hash,
        })
files.sort(key=lambda value: value["name"])
if len(files) != 48:
    raise RuntimeError(f"expected 48 archive objects, got {len(files)}")
```

```python
by_name = {item["name"]: item for item in catalog["files"]}
selected = []
for name in plan["selected_disk_names"]:
    if name not in by_name:
        raise RuntimeError(f"selected disk absent from pinned catalog: {name}")
    value = dict(by_name[name])
    value["destination"] = str(archive_dir / name)
    selected.append(value)
```

### 2. 解析 ZIP64 元数据

```python
def parse_zip64_extra(extra, compressed_size, uncompressed_size,
                      local_offset, disk_start):
    cursor = 0
    while cursor + 4 <= len(extra):
        header_id, size = struct.unpack_from("<HH", extra, cursor)
        value = extra[cursor + 4:cursor + 4 + size]
        cursor += 4 + size
        if header_id != ZIP64_EXTRA:
            continue
        pos = 0
        if uncompressed_size == 0xFFFFFFFF:
            uncompressed_size = struct.unpack_from("<Q", value, pos)[0]
            pos += 8
        if compressed_size == 0xFFFFFFFF:
            compressed_size = struct.unpack_from("<Q", value, pos)[0]
            pos += 8
        if local_offset == 0xFFFFFFFF:
            local_offset = struct.unpack_from("<Q", value, pos)[0]
            pos += 8
        if disk_start == 0xFFFF:
            disk_start = struct.unpack_from("<I", value, pos)[0]
        break
    return compressed_size, uncompressed_size, local_offset, disk_start
```

中央目录中的 `disk_start`、`local_offset`、压缩长度和 CRC 是后续选择性读取的唯一依据。

### 3. 跨分卷流式读取

```python
def iter_physical_range(catalog, archive_dir, endpoint, token_url,
                        start_disk, start_offset, length):
    disk, offset, remaining = start_disk, start_offset, length
    group = get_group(endpoint, token_url)
    while remaining:
        item = catalog[disk]
        size = int(item["size"])
        take = min(remaining, size - offset)
        local = archive_dir / item["name"]
        if local.is_file() and local.stat().st_size == size:
            with local.open("rb") as handle:
                handle.seek(offset)
                observed = 0
                while observed < take:
                    chunk = handle.read(min(BUFFER_SIZE, take - observed))
                    if not chunk:
                        break
                    observed += len(chunk)
                    yield chunk
        else:
            info = XetFileInfo(item["xet_hash"], size)
            yield from group.download_stream(info, start=offset, end=offset + take)
        remaining -= take
        disk += 1
        offset = 0
```

实际实现还会累计已读长度，并在短读、越界或 CRC/解压长度不一致时立即失败。

### 4. 下载完整性与原子落盘

```python
partial = destination.with_suffix(destination.suffix + ".partial")
group.start_download_file(
    XetFileInfo(item["xet_hash"], expected_size), str(partial)
)
if partial.stat().st_size != expected_size:
    raise RuntimeError("size mismatch")
actual_sha = sha256(partial)
if actual_sha != expected_sha:
    raise RuntimeError("sha256 mismatch")
os.replace(partial, destination)
```

### 5. 安全目标路径

```python
def safe_destination(root: Path, member: str) -> Path:
    relative = PurePosixPath(member)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe archive member: {member}")
    target = (root / Path(*relative.parts)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"archive member escapes output root: {member}")
    return target
```

选择性解压不得接受绝对路径、`..` 或任何逃逸输出目录的成员名。

### 6. 核心帧请求解析与物化

```python
def frame_request(path: str):
    stem = Path(path).stem
    if stem.isdigit():
        return "frame_index", int(stem)
    match = STORYSTREAM_RE.search(stem)
    if match:
        value = match.groupdict()
        seconds = (
            int(value["h"]) * 3600
            + int(value["m"]) * 60
            + int(value["s"])
            + int(value["ms"]) / 1000
        )
        return "timestamp_seconds", seconds
    raise ValueError(f"Unsupported core-frame name: {path}")
```

```python
if mode == "frame_index":
    capture.set(cv2.CAP_PROP_POS_FRAMES, float(requested))
else:
    capture.set(cv2.CAP_PROP_POS_MSEC, float(requested) * 1000)
ok, image = capture.read()
if not ok or image is None:
    raise RuntimeError(f"Decode failed: video={source} frame={frame_path}")
partial = target.with_suffix(target.suffix + ".partial.jpg")
cv2.imwrite(str(partial), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
os.replace(partial, target)
```

物化账本记录源视频、请求模式、请求位置、实际位置、分辨率、SHA-256 和创建/复用状态。

### 7. 冻结无泄漏评估子集

```python
training_videos = {
    normalize_video(row["video_path"]) for row in training_rows
}
kept, excluded = [], []
for row in rows:
    invalid = [p for p in row["core_frames_paths"] if frame_status[p]]
    overlap = normalize_video(row["video_path"]) in training_videos
    if invalid or overlap:
        excluded.append({
            "video_path": row["video_path"],
            "missing_or_invalid_frames": invalid,
            "training_video_overlap": overlap,
        })
    else:
        kept.append(row)
```

冻结结果同时保存 manifest 哈希、逐帧哈希账本、排除原因和训练视频重叠计数。

### 8. 媒体可用性审计

```python
video_matches = {
    path: [str(root / path) for root in video_roots if (root / path).is_file()]
    for path in videos
}
frame_matches = {
    path: [str(root / path) for root in frame_roots if (root / path).is_file()]
    for path in frames
}
report = {
    "status": "passed" if all(video_matches.values()) else "failed",
    "videos_missing": [p for p, matches in video_matches.items() if not matches],
    "videos_ambiguous": {p: m for p, m in video_matches.items() if len(m) > 1},
    "frames_missing": [p for p, matches in frame_matches.items() if not matches],
    "frames_ambiguous": {p: m for p, m in frame_matches.items() if len(m) > 1},
}
```

## 维护边界

- 本文记录稳定算法和安全约束，不记录服务器凭据、临时路径或运行结果。
- 本地脚本不属于公开 API，也不应被 `run_pipeline.py` 或 backend 隐式调用。
- 如果某段数据准备逻辑成为正式 Pipeline 依赖，应迁入可测试模块并建立显式接口，而不是解除本目录的忽略规则。
