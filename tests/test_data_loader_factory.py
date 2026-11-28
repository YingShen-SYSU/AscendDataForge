"""
测试模块 - DataLoaderFactory类测试
"""
import pytest
import os
import json
import tempfile

# 尝试导入ray
try:
    import ray
    HAS_RAY = True
except ImportError:
    ray = None
    HAS_RAY = False
    pytestmark = pytest.mark.skipif(not HAS_RAY, reason="Ray is not installed")

from multimodal_data_processor.utils.io.data_loader_factory import DataLoaderFactory


class TestDataLoaderFactoryDetectModality:
    """测试detect_modality方法"""

    def test_detect_image_modality(self):
        """测试检测图像模态"""
        assert DataLoaderFactory.detect_modality("image.jpg") == "image"
        assert DataLoaderFactory.detect_modality("photo.png") == "image"
        assert DataLoaderFactory.detect_modality("picture.jpeg") == "image"
        assert DataLoaderFactory.detect_modality("photo.webp") == "image"
        assert DataLoaderFactory.detect_modality("image.bmp") == "image"
        assert DataLoaderFactory.detect_modality("photo.tif") == "image"

    def test_detect_audio_modality(self):
        """测试检测音频模态"""
        assert DataLoaderFactory.detect_modality("sound.mp3") == "audio"
        assert DataLoaderFactory.detect_modality("music.wav") == "audio"
        assert DataLoaderFactory.detect_modality("audio.flac") == "audio"
        assert DataLoaderFactory.detect_modality("sound.aac") == "audio"

    def test_detect_video_modality(self):
        """测试检测视频模态"""
        assert DataLoaderFactory.detect_modality("video.mp4") == "video"
        assert DataLoaderFactory.detect_modality("movie.avi") == "video"
        assert DataLoaderFactory.detect_modality("clip.mov") == "video"
        assert DataLoaderFactory.detect_modality("film.mkv") == "video"
        assert DataLoaderFactory.detect_modality("video.webm") == "video"

    def test_detect_text_modality(self):
        """测试检测文本模态"""
        assert DataLoaderFactory.detect_modality("document.txt") == "text"
        assert DataLoaderFactory.detect_modality("data.json") == "text"
        assert DataLoaderFactory.detect_modality("records.jsonl") == "text"
        assert DataLoaderFactory.detect_modality("file.csv") == "text"
        assert DataLoaderFactory.detect_modality("data.tsv") == "text"
        assert DataLoaderFactory.detect_modality("doc.xml") == "text"
        assert DataLoaderFactory.detect_modality("readme.md") == "text"

    def test_detect_unknown_modality(self):
        """测试检测未知模态"""
        assert DataLoaderFactory.detect_modality("file.xyz") == "unknown"
        assert DataLoaderFactory.detect_modality("data") == "unknown"
        assert DataLoaderFactory.detect_modality(".hidden") == "unknown"

    def test_detect_case_insensitive(self):
        """测试大小写不敏感"""
        assert DataLoaderFactory.detect_modality("IMAGE.JPG") == "image"
        assert DataLoaderFactory.detect_modality("Audio.MP3") == "audio"
        assert DataLoaderFactory.detect_modality("Video.MP4") == "video"


class TestDataLoaderFactoryGetReaderForModality:
    """测试get_reader_for_modality方法"""

    def test_get_reader_for_image(self):
        """测试获取图像读取器"""
        reader = DataLoaderFactory.get_reader_for_modality("image")
        assert reader is not None
        assert callable(reader)

    def test_get_reader_for_audio(self):
        """测试获取音频读取器"""
        reader = DataLoaderFactory.get_reader_for_modality("audio")
        assert reader is not None
        assert callable(reader)

    def test_get_reader_for_video(self):
        """测试获取视频读取器"""
        reader = DataLoaderFactory.get_reader_for_modality("video")
        assert reader is not None
        assert callable(reader)

    def test_get_reader_for_text(self):
        """测试获取文本读取器"""
        reader = DataLoaderFactory.get_reader_for_modality("text")
        assert reader is not None
        assert callable(reader)

    def test_get_reader_for_unsupported_modality_raises_error(self):
        """测试不支持的模态会抛出异常"""
        with pytest.raises(ValueError, match="Unsupported"):
            DataLoaderFactory.get_reader_for_modality("unknown_modality")


class TestDataLoaderFactoryLoadDataset:
    """测试load_dataset方法"""

    def test_load_single_json_file(self, sample_json_path):
        """测试加载单个JSON文件"""
        dataset = DataLoaderFactory.load_dataset(sample_json_path)
        assert dataset is not None
        assert dataset.count() == 3

    def test_load_jsonl_file(self, sample_jsonl_path):
        """测试加载JSONL文件"""
        dataset = DataLoaderFactory.load_dataset(sample_jsonl_path)
        assert dataset is not None
        assert dataset.count() == 3

    def test_load_csv_file(self, sample_csv_path):
        """测试加载CSV文件"""
        dataset = DataLoaderFactory.load_dataset(sample_csv_path)
        assert dataset is not None
        assert dataset.count() == 3

    def test_load_multiple_paths_as_list(self, sample_json_path, sample_csv_path):
        """测试加载多个路径"""
        dataset = DataLoaderFactory.load_dataset([sample_json_path, sample_csv_path])
        assert dataset is not None

    def test_load_empty_paths_raises_error(self):
        """测试空路径会抛出异常"""
        with pytest.raises(Exception):
            DataLoaderFactory.load_dataset([])

    def test_load_no_valid_paths_raises_error(self):
        """测试没有有效路径会抛出异常"""
        with pytest.raises(ValueError, match="No valid"):
            DataLoaderFactory.load_dataset(["/nonexistent/file.xyz"])


class TestDataLoaderFactoryCreateMultimodalLoader:
    """测试create_multimodal_loader方法"""

    def test_create_multimodal_loader(self, sample_json_path):
        """测试创建多模态加载器"""
        config = {"data_paths": [sample_json_path]}
        loader = DataLoaderFactory.create_multimodal_loader(config)
        
        assert callable(loader)
        dataset = loader()
        assert dataset is not None


class TestDataLoaderFactoryStaticMethods:
    """测试静态方法"""

    def test_read_json(self, sample_json_path):
        """测试读取JSON文件"""
        dataset = DataLoaderFactory._read_text_or_structured(sample_json_path)
        assert dataset is not None

    def test_read_text_or_structured_jsonl(self, sample_jsonl_path):
        """测试读取JSONL文件"""
        dataset = DataLoaderFactory._read_text_or_structured(sample_jsonl_path)
        assert dataset is not None

    def test_read_text_or_structured_csv(self, sample_csv_path):
        """测试读取CSV文件"""
        dataset = DataLoaderFactory._read_text_or_structured(sample_csv_path)
        assert dataset is not None

    def test_fallback_reader(self):
        """测试回退读取器"""
        # 创建一个临时文本文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("test content")
            temp_path = f.name
        
        try:
            dataset = DataLoaderFactory._fallback_reader(temp_path)
            assert dataset is not None
        finally:
            os.unlink(temp_path)
