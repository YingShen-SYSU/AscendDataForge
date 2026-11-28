# DataProcessDemo 用户手册 (v1.0)

## 1. 项目概述

`DataProcessDemo` 是一个模块化的数据处理与增强工具库。本项目 (v1.0) 的核心目标是提供一系列功能丰富、即插即用的**数据处理算子**，涵盖文本、图像和视频等多种模态。

当前版本主要聚焦于**每个算子自身逻辑的实现与验证**，旨在为后续的数据处理流水线（Pipeline）提供坚实的功能基础。

## 2. 主要特性

*   **易于扩展**：基于统一的 `Filter` 和 `Modifier` 基类，开发者可以轻松创建新的算子，只需专注于核心处理逻辑。
*   **模块化设计**：每个算子都是一个独立的Python类，职责清晰，便于维护、测试和复用。
*   **多模态支持**：内置丰富的算子，覆盖文本清洗、图像增强、视频处理等多种常见场景。
*   **无缝集成**：基于 Hugging Face 的 `datasets` 库构建，能够高效处理大规模数据集，并能方便地加载和使用 `transformers` 模型。

## 3. （DEMO）环境依赖与安装

为了保证代码的顺利运行，请先安装所有必要的依赖。

1.  **创建虚拟环境 (推荐)**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```

2.  **安装依赖**
    项目依赖已整理在 `requirements.txt` 文件中。请在项目根目录下创建此文件并填入包括但不限于以下内容：

    **`requirements.txt`**:
    ```text
    datasets
    torch
    transformers
    nltk
    Pillow
    opencv-python
    symspellpy
    scikit-learn
    ...
    ```

    然后通过pip进行安装：
    ```bash
    pip install -r requirements.txt
    ```

3.  **下载NLTK数据 (部分算子需要)**
    部分文本算子依赖NLTK的数据包。可以运行以下Python代码进行下载：
    ```python
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('wordnet')
    ```

## 4. 框架设计与运行方式 (v1.0)

### 4.1. 框架设计

本项目的核心是 `Operator`（算子）概念，它被分为两类：

*   **`Filter` (过滤器)**：用于筛选数据。算子的 `process` 函数返回 `True` 则保留该条数据，返回 `False` 则丢弃。
*   **`Modifier` (修改器)**：用于修改或增强数据。算子的 `process` 函数对数据进行处理，并返回修改后的数据。

当前v1.0版本代码结构如下：
*   `ops/`: 存放所有具体的算子实现。
*   `utils/`: 存放框架的基类 (`op_util.py`)、数据加载 (`dataset_util.py`) 和模型管理 (`model_util.py`) 等核心工具。
*   `tests/`: 存放每个算子的使用示例和测试脚本。
*   `../multimodal_data_processor/operations/`: AscendDataForge 主工程中的工程化视频算子实现。

### 4.2. 如何运行算子

当前版本没有统一的执行入口，每个算子都可以通过Python脚本独立调用。以下是一个使用 `bleu_sample_filter` 的示例：

```python
# 1. 导入所需模块
from utils.dataset_util import load_data_from_list
from ops.bleu_sample_filter import Bleu_Sample_Filter

# 2. 准备输入数据（字典列表）
test_input = [
    {
        "reference": "The quick brown fox jumps over the lazy dog.",
        "text": "The quick brown fox jumps over the lazy dog.",
    },
    {
        "reference": "The quick brown fox jumps over the lazy dog.",
        "text": "A cat sat on the mat.",
    }
]

# 3. 实例化算子，并配置参数
op = Bleu_Sample_Filter(
    reference_key="reference",
    text_key="text",
    threshold=0.9,
)

# 4. 加载数据为Dataset对象
dataset = load_data_from_list(test_input)
print(f"原始数据量: {len(dataset)}")

# 5. 执行算子并获取结果
filtered_dataset = op.run(dataset)
print(f"过滤后数据量: {len(filtered_dataset)}")

# 打印结果
print(filtered_dataset.to_list())
```

## 5. 算子概览

目前共提供 **31** 个算子。

| 算子类别 | 算子名称 | 功能简介 | 实现文件 | 测试文件 (示例/DEMO) |
| :--- | :--- | :--- | :--- | :--- |
| **文本-Filter** | `bleu_sample_filter` | 基于BLEU分数过滤低相似度文本。 | [`算子文件`](./ops/bleu_sample_filter.py) | [`测试文件`](./tests/test_bleu_sample_filter.py) |
| | `blocklist_filter` | 过滤包含黑名单词汇的文本。 | [`算子文件`](./ops/blocklist_filter.py) | [`测试文件`](./tests/test_blocklist_filter.py) |
| | `cider_sample_filter`| 基于CIDEr分数过滤低相似度文本。| [`算子文件`](./ops/cider_sample_filter.py)| [`测试文件`](./tests/test_cider_sample_filter.py)|
| | `mean_word_length_filter`| 过滤平均词长异常的文本。 | [`算子文件`](./ops/mean_word_length_filter.py)| [`测试文件`](./tests/test_mean_word_length_filter.py)|
| | `ngram_sample_filter` | 基于n-gram重复率过滤高冗余文本。| [`算子文件`](./ops/ngram_sample_filter.py) | [`测试文件`](./tests/test_ngram_sample_filter.py) |
| | `special_char_filter` | 过滤包含指定特殊字符的文本。 | [`算子文件`](./ops/special_char_filter.py)| [`测试文件`](./tests/test_special_char_filter.py)|
| **文本-Modifier** | `random_noun_modifier` | 随机替换文本中的名词。 | [`算子文件`](./ops/random_noun_modifier.py)| [`测试文件`](./tests/test_random_noun_modifier.py)|
| | `remove_repetitions_punctuation_modifier`| 移除文本中重复的标点。 | [`算子文件`](./ops/remove_repetitions_punctuation_modifier.py)| [`测试文件`](./tests/test_remove_repetitions_punctuation_modifier.py)|
| | `remove_stopwords_modifier`| 移除文本中的停用词。 | [`算子文件`](./ops/remove_stopwords_modifier.py)| [`测试文件`](./tests/test_remove_stopwords_modifier.py)|
| | `spelling_correction_modifier`| 对文本进行拼写纠错。 | [`算子文件`](./ops/spelling_correction_modifier.py)| [`测试文件`](./tests/test_spelling_correction_modifier.py)|
| | `stemming_lemmatization_modifier`| 进行词干提取或词形还原。 | [`算子文件`](./ops/stemming_lemmatization_modifier.py)| [`测试文件`](./tests/test_stemming_lemmatization_modifier.py)|
| | `text_normalization_modifier`| 标准化日期和货币格式。 | [`算子文件`](./ops/text_normalization_modifier.py)| [`测试文件`](./tests/test_text_normalization_modifier.py)|
| **图像-Filter** | `image_aspect_ratio_filter` | 过滤宽高比异常的图像。 | [`算子文件`](./ops/image_aspect_ratio_filter.py)| [`测试文件`](./tests/test_image_aspect_ratio_filter.py)|
| | `image_nsfw_filter` | 过滤NSFW图像。 | [`算子文件`](./ops/image_nsfw_filter.py)| [`测试文件`](./tests/test_image_nsfw_filter.py)|
| | `image_size_filter` | 过滤文件大小异常的图像。 | [`算子文件`](./ops/image_size_filter.py)| [`测试文件`](./tests/test_image_size_filter.py)|
| **图像-Modifier**| `image_canny_modifier` | 进行Canny边缘检测。 | [`算子文件`](./ops/image_canny_modifier.py)| [`测试文件`](./tests/test_image_canny_modifier.py)|
| | `image_captioning_modifier`| 为图像生成描述。 | [`算子文件`](./ops/image_captioning_modifier.py)| [`测试文件`](./tests/test_image_captioning_modifier.py)|
| | `image_random_crop_modifier`| 对图像进行随机裁剪。 | [`算子文件`](./ops/image_random_crop_modifier.py)| [`测试文件`](./tests/test_image_random_crop_modifier.py)|
| | `image_random_flip_modifier`| 对图像进行随机翻转/旋转。 | [`算子文件`](./ops/image_random_flip_modifier.py)| [`测试文件`](./tests/test_image_random_flip_modifier.py)|
| **视频-Modifier**| `video_resize_aspect_ratio_modifier` | 调整视频宽高比（加黑边）。 | [`算子文件`](./ops/video_resize_aspect_ratio_modifier.py)| [`测试文件`](./tests/test_video_resize_aspect_ratio_modifier.py)|
|  | `video_partition` | 将视频切分为 `segments`，支持固定时长、语义切分和镜头切分。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_partition_operation.py) | [`测试文件`](./tests/test_video_partition_operation.py) |
|  | `video_context_orchestration` | 对 `segments` 做 stitch、上下文窗口挂接和清洗提示。 | [`算子文件`](../multimodal_data_processor/operations/filtering/video_context_orchestration_operation.py) | [`测试文件`](./tests/test_video_context_orchestration_operation.py) |
|  | `video_sampling` | 从 `segments` 采样代表帧，支持保存采样帧图像。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_sampling_operation.py) | [`测试文件`](./tests/test_video_sampling_operation.py) |
|  | `video_multigranularity_description` | 生成帧级、事件级或片段级 `description_units`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_multigranularity_description_operation.py) | [`测试文件`](./tests/test_video_multigranularity_description_operation.py) |
|  | `video_temporal_structure` | 从片段和采样结果中构建 `temporal_structures`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_temporal_structure_operation.py) | [`测试文件`](./tests/test_video_temporal_structure_operation.py) |
|  | `video_text_evidence` | 从 OCR、字幕或 ASR 中抽取 `text_signals`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_text_evidence_operation.py) | [`测试文件`](./tests/test_video_text_evidence_operation.py) |
|  | `video_scaffold_construction` | 融合描述、时序结构和文本信号构建 `scaffold_units`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_scaffold_construction_operation.py) | [`测试文件`](./tests/test_video_scaffold_construction_operation.py) |
|  | `video_qae_materialization` | 将 scaffold、QA 草稿和证据字段物化为 `qae_triplets`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_qae_materialization_operation.py) | [`测试文件`](./tests/test_video_qae_materialization_operation.py) |
|  | `video_consistency_revision` | 生成字段修订建议并输出 `revisions`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_consistency_revision_operation.py) | [`测试文件`](./tests/test_video_consistency_revision_operation.py) |
|  | `video_quality_screening` | 应用 `revisions` 后对 triplet 打分并筛选保留结果。 | [`算子文件`](../multimodal_data_processor/operations/filtering/video_quality_screening_operation.py) | [`测试文件`](./tests/test_video_quality_screening_operation.py) |
|  | `video_resize_aspect_ratio` | 工程化视频宽高比调整算子，输出 `output_video_path`。 | [`算子文件`](../multimodal_data_processor/operations/augmentation/video_resize_aspect_ratio_operation.py) | [`测试文件`](./tests/test_video_resize_aspect_ratio_operation.py) |

补充说明：`scripts/tests/` 中的 `test_video_*_operation.py` 现在直接承载脚本层的工程化视频算子测试，不再依赖根目录 `tests/migrated_ops/`。


## 6. 算子详解

点击下方列表查看每个算子的详细用法。

<details>
<summary><strong>1. 文本-Filter (点击展开)</strong></summary>
<br>

### （1）bleu_sample_filter

- 功能：用于评估文本质量的算子。它通过计算源文本与参考文本之间的BLEU（Bilingual Evaluation Understudy）分数来衡量二者的相似度，来评估翻译或文本生成的准确性和流畅性。设置阈值，当相似度低于阈值时，过滤样本。
- 算子初始化参数：① threshold：阈值。
- 输入（每个样本）：① op.reference_key：参考文本；② op.text_key：源文本。
- 输出：过滤后的样本。



### （2）blocklist_filter

- 功能：使用特定语言的阻止列表（blocklist）来筛选文本数据。它可以根据文本中包含的阻止列表关键词数量来决定是否保留该条数据，并支持使用分词器进行更精确的单词匹配。
- 算子初始化参数：① blocklist：阻止列表；② max_hits：关键词数量阈值；③ match_mode：可选substring层级的匹配或token层级的匹配；④ tokenizer：若选择token层级的匹配，则需要提供tokenizer；⑤ case_insensitive：若True，则不区分大小写。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：过滤后的样本。



### （3）cider_sample_filter

- 功能：使用 CIDEr (Consensus-based Image Description Evaluation) 指标来衡量生成文本与参考文本之间的相似度。该算子主要基于 TF-IDF 加权的 n-gram 重叠度来计算得分，常用于图像描述生成等任务的评估。设置阈值，当相似度低于阈值时，过滤样本。
- 算子初始化参数：① threshold：阈值；② idf_path：用于TF-IDF计算的IDF词频统计文件。
- 输入（每个样本）：① op.reference_key：参考文本；② op.text_key：源文本。
- 输出：过滤后的样本。



### （4）mean_word_length_filter

- 功能：用于根据文本中单词的平均长度来筛选数据。它通过计算文本中字符总数与单词数量的比值，并检查该平均值是否落在用户指定的最小和最大长度范围内。
- 算子初始化参数：① min_len：最小长度；② max_len：最大长度；③ lang：支持英文"en"和中文"zh"。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：过滤后的样本。



### （5）ngram_sample_filter

- 功能：用于评估文本冗余度的算子。它通过计算文本中 n-gram 的重复比例，来衡量文本的原创性和多样性。支持 英文（按词分词） 和 中文（按字切分） 两种模式。设置阈值，当相似度低于阈值时，过滤样本。
- 算子初始化参数：① n_gram：n_gram值；② threshold：阈值；③lang：支持英文"en"和中文"zh"。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：过滤后的样本。



### （6）special_char_filter

- 功能：过滤存在特殊字符的句子，如“<”、">"、“`”、"/"等。

- 算子初始化参数：① special_chars：特殊字符列表。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：过滤后的样本。



</details>

<details>
<summary><strong>2. 文本-Modifier (点击展开)</strong></summary>
<br>

### （1）random_noun_modifier

- 功能：利用nltk库，实现句子中名词的随机替换。

- 算子初始化参数：① replacement_prob：每个名词被随机替换的概率。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① output_text：名词替换后的样本。



### （2）remove_repetitions_punctuation_modifier

- 功能：用于移除文本中重复的标点符号，例如将"!!!"变为"!"，",,"变为","。它通过正则表达式匹配连续重复的标点符号，并将其替换为单个符号。

- 算子初始化参数：① keep_repeat_char：重复字符的最少保存个数。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① op.text_key：移除重复后的样本。



### （3）remove_stopwords_modifier

- 功能：用于移除输入文本中的英语停用词（如 "the", "is", "in" 等无实际意义的高频词汇）。该算子利用 NLTK 库的停用词语料库，对指定字段的文本进行过滤，旨在提高文本的特征密度，为后续的自然语言处理任务做准备。

- 算子初始化参数：① custom_stopwords：除了常规停用词外，可以自定义停用词。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① output_text：移除停用词后的样本。



### （4）spelling_correction_modifier

- 功能：使用 SymSpell 算法对文本中的拼写错误进行纠正。它支持自定义最大编辑距离和词典路径，如果本地词典不存在，则会自动下载。该算子通过高效的近似字符串匹配技术，实现对大规模文本数据的快速拼写纠错。

- 算子初始化参数：① dictionary_path：SymSpell字典路径，不存在则自动下载。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① op.text_key：纠正拼写错误后的样本。



### （5）stemming_lemmatization_modifier

- 功能：用于对文本进行词干提取（Stemming）或词形还原（Lemmatization）处理，将文本中的词语转换为其基本或词根形式。这有助于文本标准化，减少词汇的变体，从而提高后续处理任务的性能。

- 算子初始化参数：① mode：可选"stem"，即PorterStemmer；或者"lemma"，即WordNetLemmatizer + POS tagging（严格词形还原）。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① op.text_key：词形还原后的样本。



### （6）text_normalization_modifier

- 功能：用于统一文本数据中的日期和货币格式。该算子将多种常见的日期表示形式（如 `MM/DD/YYYY`、`Month DD, YYYY`）转换为标准的 `YYYY-MM-DD` 格式，并将美元货币表示（如 `$50`）转换为 `50 USD` 格式，从而提高数据的规整性和一致性。

- 算子初始化参数：无。
- 输入（每个样本）：① op.text_key：源文本。
- 输出：① op.text_key：统一格式后的样本。

</details>

<details>
<summary><strong>3. 图像-Filter (点击展开)</strong></summary>
<br>

### （1）image_aspect_ratio_filter

- 功能：保持样本的图像纵横比在特定范围内。

- 算子初始化参数：① min_ratio：允许的最小宽高比；② max_ratio：允许的最大宽高比 ；③ any_or_all：多图样本的保留策略，'any' 表示任一满足即保留，'all' 表示全部满足才保留。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：过滤后的样本。



### （2）image_nsfw_filter

- 功能：使用huggingface模型nsfw_image_detection，保留图像的nsfw分数在指定范围内的样本。

- 算子初始化参数：① model_path：模型路径；② threshold：阈值。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：过滤后的样本。



### （3）image_size_filter

- 功能：保留图像大小 (以字节/KB/MB/... 为单位) 在特定范围内的数据样本。

- 算子初始化参数：① min_size：允许的最小文件大小；② max_size：允许的最大文件大小；③ size_unit：大小单位 (Bytes, KB, MB, GB...)；④ any_or_all：多图样本的保留策略，'any' 表示任一满足即保留，'all' 表示全部满足才保留。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：过滤后的样本。

</details>

<details>
<summary><strong>4. 图像-Modifier (点击展开)</strong></summary>
<br>

### （1）image_canny_modifier

- 功能：图像边缘检测（Canny算法）。

- 算子初始化参数：① low_threshold：Canny低阈值；② high_threshold：Canny高阈值；③ output_folder：图像输出文件夹路径。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：① output_image_path：图像输出路径。



### （2）image_captioning_modifier

- 功能：使用huggingface模型生成图像描述。

- 算子初始化参数：① model_path：模型路径。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：① caption：图像描述。





### （3）image_random_crop_modifier

- 功能：图像的随机裁剪。

- 算子初始化参数：① min_scale：裁剪区域的最小缩放比；② max_scale：裁剪区域的最大缩放比；③ aspect_ratio_range：子图的宽高比范围；④ num_crops：每个样本输出的裁剪子图数；⑤ output_folder：图像输出文件夹路径。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：① output_crop_images_list：图像输出路径列表。



### （4） image_random_flip_modifier

- 功能：图像的随机旋转、翻转。

- 算子初始化参数：① flip_horizontal_prob：水平翻转概率；② flip_vertical_prob：垂直翻转概率；③ rotation_prob：旋转概率；④ num_crops：每个样本输出的裁剪子图数；⑤ output_folder：图像输出文件夹路径。
- 输入（每个样本）：① op.image_key：源图像。
- 输出：① output_flip_images_list：图像输出路径列表。

</details>

<details>
<summary><strong>5. 视频-Modifier (点击展开)</strong></summary>
<br>

### （1）video_resize_aspect_ratio_modifier

- 功能：调整视频大小以适应指定的宽高比范围。

- 算子初始化参数：① target_aspect_ratio_range：指定宽高比范围；② output_folder：视频输出文件夹路径。
- 输入（每个样本）：① op.video_key：源视频。
- 输出：① output_video_path：视频输出路径。

### （2）工程化视频算子主链（A1-A10）

- 功能：围绕 grounded QA / post-training 视频数据构造，按 `video_partition -> video_context_orchestration -> video_sampling -> video_multigranularity_description -> video_temporal_structure -> video_text_evidence -> video_scaffold_construction -> video_qae_materialization -> video_consistency_revision -> video_quality_screening` 的字段链路逐步写回中间结果。
- 代码口径：以 `../multimodal_data_processor/operations/` 为准，不复用 `scripts/ops/` 的 `Modifier` 基类。
- 测试入口：从 `scripts/tests/test_video_*_operation.py` 启动，脚本层测试以 `scripts/tests/` 为准。

| 编号 | 注册名 | 简要说明 |
| --- | --- | --- |
| A1 | `video_partition` | 将原始视频按固定窗口、语义变化或镜头边界切成 `segments`。 |
| A2 | `video_context_orchestration` | 对 `segments` 做合并编排、上下文挂接或清洗标记，便于后续理解。 |
| A3 | `video_sampling` | 从每个 segment 抽取代表帧，生成 `samples`，也可顺带把帧图保存出来。 |
| A4 | `video_multigranularity_description` | 基于采样帧生成帧级、片段级、事件级或上下文级描述。 |
| A5 | `video_temporal_structure` | 根据片段和采样结果抽取事件窗口或事件链，形成 `temporal_structures`。 |
| A6 | `video_text_evidence` | 从 OCR、字幕或 ASR 中抽取文本辅证，写出 `text_signals`。 |
| A7 | `video_scaffold_construction` | 汇总描述、时序结构和文本信号，构建后续问答生成所需的 `scaffold_units`。 |
| A8 | `video_qae_materialization` | 把 scaffold 和证据字段物化成 `qae_triplets`，生成问答证据三元组。 |
| A9 | `video_consistency_revision` | 对已有 triplet 生成字段对齐、证据补丁等修订建议，输出 `revisions`。 |
| A10 | `video_quality_screening` | 综合 triplet 与 revision 做质量打分、保留/丢弃判断和数据层级分配。 |

</details>

## 7. Roadmap (改进点及接入华为方框架)

为了将本项目从一个算子集合库演进为一个生产级的数据处理框架，我们规划了改进的方向，其核心目标是提升框架的易用性、健壮性和可维护性。同时 2.0 版本会基于华为方提供的框架进行算子设计和开发。

### 7.1 核心升级需求

*   **分布式设计**: 利用 `Ray` 实现分布式设计、算子组排等进阶操作，并在 NPU 上进行测试。

*   **流水线驱动 (Pipeline-driven)**: 引入统一的执行入口 (`run.py`)，允许用户通过简单的 **YAML 配置文件**来定义和执行一个完整的数据处理流水线（Pipeline），实现算子的灵活编排和复用。

*   **标准化项目结构**: 采用更规范的 `src-layout` 结构，将所有核心源码（算子、工具类等）统一放入 `dataprocess` 目录，使其可以作为一个标准的Python包进行安装和分发。

*   **模块化算子管理**: 在 `ops` 目录下，按照 `image`, `text`, `video` 等模态对算子进行归类，使算子库的管理和扩展更加清晰有序。

*   **统一配置中心**: 将所有可配置项（如算子参数、输入输出键名、文件路径等）集中到 `configs` 目录下的YAML文件中管理，实现代码与配置的分离。

### 7.2 目标项目结构抽象

改进结构如下所示：

```
DataProcessDemo_V2/
├── configs/                          # 存放所有处理流程的YAML配置文件
│   └── process_image_nsfw.yaml       # YAML配置示例：定义一个图像NSFW过滤流程
├── dataprocess/                      # 核心源代码根目录 (可作为标准包安装)
│   ├── core/
│   │   ├── __init__.py
│   │   └── operator.py               # 新的算子基类，整合通用逻辑
│   ├── ops/                          # 按模态组织的算子库
│   │   ├── image/
│   │   │   └── image_nsfw_filter.py
│   │   ├── text/
│   │   └── video/
│   ├── utils/                        # 框架辅助工具
│   │   ├── data_loader.py
│   │   └── model_loader.py
│   ├── __init__.py
│   └── pipeline.py                   # 负责解析YAML配置，构建并执行算子流水线
├── files/                            # 存放用于测试的原始数据文件
├── tests/                            # 存放各模块的单元测试
├── .gitignore
├── README.md
├── requirements.txt
└── run.py                            # 框架的统一执行入口，调用pipeline模块
```
