#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
公共函数模块

为 examples/single_ops/ 路径下的所有算子示例提供公共功能：
1. Ray 初始化
2. 图像结果展示
"""

import os
import sys
import time
import re
from typing import Optional, List, Tuple


def init_ray(num_cpus: int = 2, object_store_memory: int = 512 * 1024 * 1024) -> bool:
    """初始化 Ray 环境
    
    所有算子示例的初始步骤，统一配置 Ray 环境。
    
    Args:
        num_cpus: 使用的 CPU 核心数，默认 2
        object_store_memory: 对象存储内存大小（字节），默认 512MB
        
    Returns:
        是否成功初始化 Ray
    """
    print("正在配置Ray环境...")
    os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
    os.environ['RAY_ENABLE_MAC_LARGE_OBJECT_STORE'] = '1'

    print("正在初始化Ray...")
    try:
        import ray

        if ray.is_initialized():
            print("Ray已初始化，关闭重新配置...")
            ray.shutdown()
            time.sleep(1)

        start_time = time.time()
        ray.init(
            ignore_reinit_error=True,
            num_cpus=num_cpus,
            object_store_memory=object_store_memory,
            include_dashboard=False,
            log_to_driver=False
        )
        init_time = time.time() - start_time
        print(f"Ray初始化成功 (耗时: {init_time:.2f}s)")
        return True

    except Exception as e:
        print(f"Ray初始化失败: {e}")
        print("尝试本地模式...")
        try:
            import ray
            ray.init(
                local_mode=True,
                ignore_reinit_error=True,
                include_dashboard=False,
                log_to_driver=False
            )
            print("Ray本地模式初始化成功")
            return True
        except Exception as e2:
            print(f"Ray本地模式也失败: {e2}")
            print("Ray初始化失败，但继续尝试运行...")
            return False


def shutdown_ray():
    """关闭 Ray 环境"""
    try:
        import ray
        if ray.is_initialized():
            ray.shutdown()
            print("Ray shutdown successfully")
    except Exception:
        pass


def display_image_results(
    output_path: str,
    image_field_name: str = 'canny_image_data',
    max_files: int = 5,
    save_images: bool = True,
    images_output_dir: Optional[str] = None,
    image_format: str = 'png',
    colormap: str = 'grayscale'
) -> None:
    """显示图像算子处理后的结果信息，并将图像数据保存为图像文件
    
    读取 Parquet 文件，显示图像数据的 shape 信息，并将图像保存为图片文件。
    
    Args:
        output_path: 输出目录路径（Parquet 文件所在目录）
        image_field_name: 图像字段名，默认为 'canny_image_data'
        max_files: 最多处理的文件数，默认 5
        save_images: 是否保存为图像文件，默认 True
        images_output_dir: 图像输出目录，默认为 output_path 下的 images 子目录
        image_format: 图像格式，'png' 或 'jpg'，默认 'png'
        colormap: 颜色映射，'grayscale' 或 'jet'，默认 'grayscale'
    """
    print(f"\n输出文件信息:")
    if not os.path.exists(output_path):
        print(f"  文件存在: False")
        return
    
    file_size = os.path.getsize(output_path)
    print(f"  文件大小: {file_size} bytes")
    print(f"  文件存在: True")
    print(f"  输出路径: {output_path}")
    
    # 设置图像输出目录
    if images_output_dir is None:
        images_output_dir = os.path.join(output_path, 'images')
    
    if save_images:
        os.makedirs(images_output_dir, exist_ok=True)
        print(f"\n图像输出目录: {images_output_dir}")
    
    # 读取并显示输出文件的 shape 信息
    print(f"\n输出数据 shape 信息:")
    try:
        import pyarrow.parquet as pq
        import numpy as np
        from PIL import Image
        
        parquet_files = [f for f in os.listdir(output_path) if f.endswith('.parquet')]
        saved_count = 0
        
        for i, pf in enumerate(parquet_files[:max_files]):
            pf_path = os.path.join(output_path, pf)
            table = pq.read_table(pf_path)
            schema = table.schema
            
            # 查找图像字段
            image_found = False
            for field_idx in range(len(schema)):
                field = schema.field(field_idx)
                if field.name == image_field_name:
                    field_type = str(field.type)
                    
                    # 情况1: Arrow Tensor Extension 类型 (有 shape= 信息)
                    if 'shape=' in field_type:
                        # Fix: shape uses parentheses not brackets
                        shape_match = re.search(r'shape=\(([^)]+)\)', field_type)
                        if shape_match:
                            shape_str = shape_match.group(1)
                            print(f"\n  文件 {i+1}: {pf}")
                            print(f"    图像 shape: ({shape_str})")
                            print(f"    数据类型: uint8")
                            image_found = True
                    
                        # 读取图像数据
                        if save_images and image_found:
                            try:
                                canny_column = table.column(field_idx)
                                # LargeListScalar 需要通过 as_py() 获取数据
                                list_scalar = canny_column[0]  # 获取第一行
                                
                                # 使用 as_py() 获取 Python 对象再转换为 numpy
                                py_val = list_scalar.as_py()
                                
                                # 将列表转换为 numpy 数组
                                image_data = np.array(py_val, dtype=np.uint8)
                                
                                # 确保数据范围在 0-255
                                if image_data.dtype != np.uint8:
                                    image_data = image_data.astype(np.uint8)
                                
                                # 生成输出文件名
                                base_name = os.path.splitext(pf)[0]
                                output_filename = f"{image_field_name}_{i+1:03d}.{image_format}"
                                
                                output_image_path = os.path.join(images_output_dir, output_filename)
                                
                                # 根据颜色映射保存图像
                                if len(image_data.shape) == 2:
                                    # 灰度图像
                                    if colormap == 'grayscale':
                                        image = Image.fromarray(image_data, mode='L')
                                    else:
                                        image = Image.fromarray(image_data, mode='L')
                                elif len(image_data.shape) == 3 and image_data.shape[2] == 3:
                                    # RGB彩色图像
                                    image = Image.fromarray(image_data, mode='RGB')
                                elif len(image_data.shape) == 3 and image_data.shape[2] == 4:
                                    # RGBA图像
                                    image = Image.fromarray(image_data, mode='RGBA')
                                else:
                                    # 其他格式，尝试直接转换
                                    image = Image.fromarray(image_data)
                                
                                image.save(output_image_path)
                                print(f"    图像已保存: {output_filename}")
                                saved_count += 1

                            except Exception as img_e:
                                print(f"    保存图像时出错: {img_e}")
                                import traceback
                                traceback.print_exc()
                    
                    # 情况2: large_binary 或 ray pickled object 类型 (列表数据被 pickle 序列化)
                    elif 'large_binary' in field_type or 'binary' in field_type or 'arrow_pickled_object' in field_type:
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    字段类型: 二进制或pickled对象数据")
                        image_found = True

                        if save_images and image_found:
                            try:
                                import pickle
                                
                                # 读取二进制列
                                binary_column = table.column(field_idx)
                                binary_data = binary_column[0].as_py()
                                
                                # arrow_pickled_object 已被Ray自动反序列化，可能是bytes、list或PIL Image
                                if isinstance(binary_data, bytes):
                                    image_list = pickle.loads(binary_data)
                                elif isinstance(binary_data, list):
                                    image_list = binary_data
                                elif hasattr(binary_data, 'save'):
                                    pil_image = binary_data
                                    output_filename = f"{image_field_name}_{i+1:03d}.{image_format}"
                                    output_image_path = os.path.join(images_output_dir, output_filename)
                                    pil_image.save(output_image_path)
                                    print(f"    PIL图像已保存: {output_filename}")
                                    saved_count += 1
                                    continue
                                else:
                                    print(f"    未知数据类型: {type(binary_data)}")
                                    continue
                                
                                print(f"    列表中包含 {len(image_list)} 个裁剪图像")
                                
                                # 保存列表中的每个图像
                                for img_idx, image_data in enumerate(image_list):
                                    if not isinstance(image_data, np.ndarray):
                                        continue
                                    
                                    print(f"    图像 {img_idx+1} shape: {image_data.shape}")
                                    
                                    # 确保数据范围在 0-255
                                    if image_data.dtype != np.uint8:
                                        image_data = image_data.astype(np.uint8)
                                    
                                    # 生成输出文件名
                                    output_filename = f"{image_field_name}_{i+1:03d}_crop{img_idx+1}.{image_format}"
                                    output_image_path = os.path.join(images_output_dir, output_filename)
                                    
                                    # 根据通道数保存图像
                                    if len(image_data.shape) == 2:
                                        image = Image.fromarray(image_data, mode='L')
                                    elif len(image_data.shape) == 3 and image_data.shape[2] == 3:
                                        image_data = image_data[:, :, ::-1]
                                        image = Image.fromarray(image_data, mode='RGB')
                                    elif len(image_data.shape) == 3 and image_data.shape[2] == 4:
                                        image = Image.fromarray(image_data, mode='RGBA')
                                    else:
                                        image = Image.fromarray(image_data)
                                    
                                    image.save(output_image_path)
                                    print(f"      图像已保存: {output_filename}")
                                    saved_count += 1
                                    
                            except Exception as img_e:
                                print(f"    保存图像时出错: {img_e}")
                                import traceback
                                traceback.print_exc()
                    
                    # 情况3: large_list 类型 (如 large_list<element: uint8>)
                    elif 'list' in field_type.lower() or 'large_list' in field_type:
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    DEBUG: field_type = {field_type}")
                        print(f"    字段类型: 列表数据 (large_list)")
                        image_found = True

                        if save_images and image_found:
                            try:
                                # 读取列表列
                                list_column = table.column(field_idx)
                                list_data = list_column[0].as_py()  # 获取第一行的列表数据

                                if isinstance(list_data, list):
                                    # 将列表转换为 numpy 数组
                                    image_data = np.array(list_data, dtype=np.uint8)
                                    
                                    # 尝试推断形状 - 需要从原始图像获取
                                    print(f"    数据长度: {len(list_data)}")

                                    # 尝试找到图像的原始尺寸
                                    # 从文件名推断或使用默认形状
                                    # 假设是灰度图像，尝试常见的图像尺寸
                                    possible_shapes = [
                                        (256, 256),
                                        (512, 512),
                                        (480, 480),
                                        (640, 480),
                                        (800, 600),
                                        (1024, 768),
                                    ]
                                    
                                    best_shape = None
                                    for shape in possible_shapes:
                                        if shape[0] * shape[1] == len(list_data):
                                            best_shape = shape
                                            break
                                    
                                    if best_shape:
                                        image_data = image_data.reshape(best_shape)
                                        print(f"    推断 shape: {best_shape}")
                                    else:
                                        # 无法推断形状，保存为原始数据
                                        print(f"    无法推断形状，保存为原始数据")
                                        image_data = image_data.reshape(-1, 1)
                                    
                                    # 生成输出文件名
                                    base_name = os.path.splitext(pf)[0]
                                    output_filename = f"{image_field_name}_{i+1:03d}.{image_format}"
                                    output_image_path = os.path.join(images_output_dir, output_filename)
                                    
                                    # 根据形状保存图像
                                    if len(image_data.shape) == 2:
                                        image = Image.fromarray(image_data, mode='L')
                                        image.save(output_image_path)
                                        print(f"    图像已保存: {output_filename}")
                                        saved_count += 1
                                    else:
                                        print(f"    无法识别图像形状: {image_data.shape}")
                                else:
                                    print(f"    数据不是列表类型: {type(list_data)}")
                                    
                            except Exception as img_e:
                                print(f"    保存图像时出错: {img_e}")
                                import traceback
                                traceback.print_exc()
                    
                    break
            
            if not image_found:
                print(f"\n  文件 {i+1}: {pf}")
                print(f"    未找到图像字段: {image_field_name}")
        
        if save_images:
            print(f"\n共保存 {saved_count} 个图像文件到: {images_output_dir}")
            
    except Exception as e:
        print(f"  读取 shape 信息时出错: {e}")
        import traceback
        traceback.print_exc()


def display_video_results(
    output_path: str,
    video_field_name: str = 'video_path',
    max_files: int = 5,
    save_videos: bool = True,
    videos_output_dir: Optional[str] = None,
    video_format: str = 'mp4'
) -> None:
    """显示视频算子处理后的结果信息，并保存视频文件
    
    读取 Parquet 文件，显示视频元数据信息，并将视频文件复制到指定目录。
    
    Args:
        output_path: 输出目录路径（Parquet 文件所在目录）
        video_field_name: 视频字段名，默认为 'video_path'
        max_files: 最多处理的文件数，默认 5
        save_videos: 是否保存视频文件，默认 True
        videos_output_dir: 视频输出目录，默认为 output_path 下的 videos 子目录
        video_format: 视频格式，'mp4' / 'avi' / 'mov' 等，默认 'mp4'
    """
    print(f"\n输出文件信息:")
    if not os.path.exists(output_path):
        print(f"  文件存在: False")
        return
    
    file_size = os.path.getsize(output_path)
    print(f"  文件大小: {file_size} bytes")
    print(f"  文件存在: True")
    print(f"  输出路径: {output_path}")
    
    # 设置视频输出目录
    if videos_output_dir is None:
        videos_output_dir = os.path.join(output_path, 'videos')
    
    if save_videos:
        os.makedirs(videos_output_dir, exist_ok=True)
        print(f"\n视频输出目录: {videos_output_dir}")
    
    # 读取并显示输出文件的视频信息
    print(f"\n输出视频信息:")
    try:
        import pyarrow.parquet as pq
        import shutil

        parquet_files = [f for f in os.listdir(output_path) if f.endswith('.parquet')]
        saved_count = 0

        for i, pf in enumerate(parquet_files[:max_files]):
            pf_path = os.path.join(output_path, pf)

            # 如果是目录（Ray Data输出的parquet格式），获取其中的parquet文件
            if os.path.isdir(pf_path):
                inner_files = [f for f in os.listdir(pf_path) if f.endswith('.parquet')]
                if inner_files:
                    pf_path = os.path.join(pf_path, inner_files[0])
                else:
                    continue

            try:
                table = pq.read_table(pf_path)
            except Exception as read_err:
                print(f"\n  文件 {i+1}: {pf}")
                print(f"    读取parquet文件时出错: {read_err}")
                continue

            schema = table.schema
            
            # 查找视频字段
            video_found = False
            for field_idx in range(len(schema)):
                field = schema.field(field_idx)
                if field.name == video_field_name:
                    video_found = True
                    
                    # 读取视频路径
                    try:
                        video_column = table.column(field_idx)
                        video_path = str(video_column[0])  # 获取第一行的视频路径
                        
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    视频路径: {video_path}")
                        
                        # 获取视频元数据
                        if os.path.exists(video_path):
                            video_size = os.path.getsize(video_path)
                            print(f"    视频大小: {video_size / (1024*1024):.2f} MB")
                            
                            # 使用 OpenCV 获取视频元数据
                            try:
                                import cv2
                                cap = cv2.VideoCapture(video_path)
                                if cap.isOpened():
                                    fps = cap.get(cv2.CAP_PROP_FPS)
                                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                    duration = frame_count / fps if fps > 0 else 0
                                    
                                    print(f"    分辨率: {width}x{height}")
                                    print(f"    FPS: {fps:.2f}")
                                    print(f"    帧数: {frame_count}")
                                    print(f"    时长: {duration:.2f} 秒")
                                    cap.release()
                            except Exception as cv_e:
                                print(f"    无法读取视频元数据: {cv_e}")
                        else:
                            print(f"    警告: 视频文件不存在")
                        
                        # 复制视频文件
                        if save_videos and os.path.exists(video_path):
                            try:
                                # 生成输出文件名
                                output_filename = f"{video_field_name}_{i+1:03d}.{video_format}"
                                output_video_path = os.path.join(videos_output_dir, output_filename)
                                
                                shutil.copy2(video_path, output_video_path)
                                print(f"    视频已保存: {output_filename}")
                                saved_count += 1
                            except Exception as copy_e:
                                print(f"    保存视频时出错: {copy_e}")
                        
                    except Exception as e:
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    读取视频信息时出错: {e}")
                    break
            
            if not video_found:
                print(f"\n  文件 {i+1}: {pf}")
                print(f"    未找到视频字段: {video_field_name}")
        
        if save_videos:
            print(f"\n共保存 {saved_count} 个视频文件到: {videos_output_dir}")
            
    except Exception as e:
        print(f"  读取视频信息时出错: {e}")
        import traceback
        traceback.print_exc()


def display_audio_results(
    output_path: str,
    audio_field_name: str = 'audio',
    max_files: int = 5,
    save_audio: bool = True,
    audio_output_dir: Optional[str] = None,
    audio_format: str = 'mp3'
) -> None:
    """显示音频算子处理后的结果信息，并保存音频文件
    
    读取 Parquet 文件，显示音频元数据信息，并将音频文件复制到指定目录。
    
    Args:
        output_path: 输出目录路径（Parquet 文件所在目录）
        audio_field_name: 音频字段名，默认为 'audio'
        max_files: 最多处理的文件数，默认 5
        save_audio: 是否保存音频文件，默认 True
        audio_output_dir: 音频输出目录，默认为 output_path 下的 audio 子目录
        audio_format: 音频格式，'mp3' / 'wav' / 'aac' 等，默认 'mp3'
    """
    print(f"\n输出文件信息:")
    if not os.path.exists(output_path):
        print(f"  文件存在: False")
        return
    
    file_size = os.path.getsize(output_path)
    print(f"  文件大小: {file_size} bytes")
    print(f"  文件存在: True")
    print(f"  输出路径: {output_path}")
    
    # 设置音频输出目录
    if audio_output_dir is None:
        audio_output_dir = os.path.join(output_path, 'audio')
    
    if save_audio:
        os.makedirs(audio_output_dir, exist_ok=True)
        print(f"\n音频输出目录: {audio_output_dir}")
    
    # 读取并显示输出文件的音频信息
    print(f"\n输出音频信息:")
    try:
        import pyarrow.parquet as pq
        import shutil
        
        parquet_files = [f for f in os.listdir(output_path) if f.endswith('.parquet')]
        saved_count = 0
        
        for i, pf in enumerate(parquet_files[:max_files]):
            pf_path = os.path.join(output_path, pf)
            table = pq.read_table(pf_path)
            schema = table.schema
            
            # 查找音频字段
            audio_found = False
            for field_idx in range(len(schema)):
                field = schema.field(field_idx)
                if field.name == audio_field_name:
                    audio_found = True
                    
                    # 读取音频路径
                    try:
                        audio_column = table.column(field_idx)
                        audio_path = str(audio_column[0])
                        
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    音频路径: {audio_path}")
                        
                        # 获取音频元数据
                        if os.path.exists(audio_path):
                            audio_size = os.path.getsize(audio_path)
                            print(f"    音频大小: {audio_size / (1024*1024):.2f} MB")
                            
                            # 使用 mutagen 获取音频元数据
                            try:
                                from mutagen import File as MutagenFile
                                audio_info = MutagenFile(audio_path)
                                if audio_info is not None:
                                    print(f"    时长: {audio_info.info.length:.2f} 秒")
                                    if hasattr(audio_info.info, 'bitrate'):
                                        print(f"    比特率: {audio_info.info.bitrate / 1000:.0f} kbps")
                                    if hasattr(audio_info.info, 'sample_rate'):
                                        print(f"    采样率: {audio_info.info.sample_rate} Hz")
                            except ImportError:
                                print(f"    (mutagen 未安装，无法获取详细元数据)")
                            except Exception as mu_e:
                                print(f"    无法读取音频元数据: {mu_e}")
                        else:
                            print(f"    警告: 音频文件不存在")
                        
                        # 复制音频文件
                        if save_audio and os.path.exists(audio_path):
                            try:
                                output_filename = f"{audio_field_name}_{i+1:03d}.{audio_format}"
                                output_audio_path = os.path.join(audio_output_dir, output_filename)
                                shutil.copy2(audio_path, output_audio_path)
                                print(f"    音频已保存: {output_filename}")
                                saved_count += 1
                            except Exception as copy_e:
                                print(f"    保存音频时出错: {copy_e}")
                        
                    except Exception as e:
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    读取音频信息时出错: {e}")
                    break
            
            if not audio_found:
                print(f"\n  文件 {i+1}: {pf}")
                print(f"    未找到音频字段: {audio_field_name}")
        
        if save_audio:
            print(f"\n共保存 {saved_count} 个音频文件到: {audio_output_dir}")
            
    except Exception as e:
        print(f"  读取音频信息时出错: {e}")
        import traceback
        traceback.print_exc()


def display_text_results(
    output_path: str,
    text_field_name: str = 'text',
    max_files: int = 5,
    save_text: bool = True,
    text_output_dir: Optional[str] = None,
    text_format: str = 'txt',
    max_text_length: int = 200
) -> None:
    """显示文本算子处理后的结果信息，并保存文本文件
    
    读取 Parquet 文件，显示文本内容摘要信息，并将文本保存为文件。
    
    Args:
        output_path: 输出目录路径（Parquet 文件所在目录）
        text_field_name: 文本字段名，默认为 'text'
        max_files: 最多处理的文件数，默认 5
        save_text: 是否保存文本文件，默认 True
        text_output_dir: 文本输出目录，默认为 output_path 下的 texts 子目录
        text_format: 文本格式，'txt' / 'json' 等，默认 'txt'
        max_text_length: 单条文本最大显示长度，默认 200
    """
    print(f"\n输出文件信息:")
    if not os.path.exists(output_path):
        print(f"  文件存在: False")
        return
    
    file_size = os.path.getsize(output_path)
    print(f"  文件大小: {file_size} bytes")
    print(f"  文件存在: True")
    print(f"  输出路径: {output_path}")
    
    # 设置文本输出目录
    if text_output_dir is None:
        text_output_dir = os.path.join(output_path, 'texts')
    
    if save_text:
        os.makedirs(text_output_dir, exist_ok=True)
        print(f"\n文本输出目录: {text_output_dir}")
    
    # 读取并显示输出文件的文本信息
    print(f"\n输出文本信息:")
    try:
        import pyarrow.parquet as pq
        
        parquet_files = [f for f in os.listdir(output_path) if f.endswith('.parquet')]
        total_records = 0
        saved_count = 0
        
        for i, pf in enumerate(parquet_files[:max_files]):
            pf_path = os.path.join(output_path, pf)
            table = pq.read_table(pf_path)
            schema = table.schema
            
            # 查找文本字段
            text_found = False
            for field_idx in range(len(schema)):
                field = schema.field(field_idx)
                if field.name == text_field_name:
                    text_found = True
                    
                    try:
                        text_column = table.column(field_idx)
                        num_rows = table.num_rows
                        total_records += num_rows
                        
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    记录数: {num_rows}")
                        
                        # 显示前几条文本内容
                        for row_idx in range(min(3, num_rows)):
                            text_value = text_column[row_idx].as_py()
                            if text_value:
                                text_str = str(text_value)
                                if len(text_str) > max_text_length:
                                    text_str = text_str[:max_text_length] + "..."
                                print(f"    文本 {row_idx+1}: {text_str}")
                        
                        # 保存文本文件
                        if save_text:
                            try:
                                all_text = []
                                for row_idx in range(num_rows):
                                    text_value = text_column[row_idx].as_py()
                                    if text_value:
                                        all_text.append(str(text_value))
                                
                                if all_text:
                                    output_filename = f"{text_field_name}_{i+1:03d}.{text_format}"
                                    output_text_path = os.path.join(text_output_dir, output_filename)
                                    
                                    with open(output_text_path, 'w', encoding='utf-8') as f:
                                        f.write('\n'.join(all_text))
                                    
                                    print(f"    文本已保存: {output_filename}")
                                    saved_count += 1
                            
                            except Exception as save_e:
                                print(f"    保存文本时出错: {save_e}")
                    
                    except Exception as e:
                        print(f"\n  文件 {i+1}: {pf}")
                        print(f"    读取文本信息时出错: {e}")
                    break
            
            if not text_found:
                print(f"\n  文件 {i+1}: {pf}")
                print(f"    未找到文本字段: {text_field_name}")
        
        print(f"\n共 {total_records} 条文本记录")
        if save_text:
            print(f"共保存 {saved_count} 个文本文件到: {text_output_dir}")
            
    except Exception as e:
        print(f"  读取文本信息时出错: {e}")
        import traceback
        traceback.print_exc()


def get_project_root() -> str:
    """获取项目根目录
    
    Returns:
        项目根目录路径
    """
    # 从当前文件位置推断
    current_file = os.path.abspath(__file__)
    examples_dir = os.path.dirname(current_file)
    project_root = os.path.dirname(examples_dir)
    return project_root


def setup_path():
    """设置 Python 路径，将项目根目录添加到 sys.path"""
    project_root = get_project_root()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    os.environ['PYTHONPATH'] = project_root + os.pathsep + os.environ.get('PYTHONPATH', '')
    return project_root
