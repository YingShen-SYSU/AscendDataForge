import logging

logger = logging.getLogger(__name__)

"""
文本 Token 统计映射算子

对数据集中的文本字段进行 token 数量统计，支持以下分词方式：
  - whitespace: 按空白字符分割（默认，无额外依赖）
  - char:       按字符计数
  - tiktoken:   OpenAI tiktoken 编码（需安装 tiktoken）
  - huggingface: HuggingFace tokenizers（需安装 transformers）
"""

from typing import Any, Dict, List, Optional

from .mapping_operator import MappingOperation
from ...core.dataset import MultimodalDataset


def _build_row_processor(
    tokenizer_type: str,
    model_name: str,
    text_field: str,
    token_count_field: str,
    char_count_field: Optional[str],
):
    """
    构建行处理函数。

    将分词逻辑封装为普通函数，避免将大型对象（如 Tokenizer 实例）
    序列化到 Ray worker，从而减少内存占用和序列化开销。
    所有依赖在 worker 内部按需导入。
    """



    def process_row(row: Dict[str, Any]) -> Dict[str, Any]:
        text = row.get(text_field) or ""
        text = str(text)

        if tokenizer_type == "tiktoken":
            try:
                import tiktoken
                try:
                    enc = tiktoken.encoding_for_model(model_name)
                except KeyError:
                    enc = tiktoken.get_encoding(model_name)
                count = len(enc.encode(text))
            except ImportError:
                # tiktoken 未安装，回退到空白字符分词
                count = len(text.split())

        elif tokenizer_type == "huggingface":
            try:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                count = len(tokenizer.encode(text, add_special_tokens=False))
            except ImportError:
                # transformers 未安装，回退到空白字符分词
                count = len(text.split())

        elif tokenizer_type == "char":
            count = len(text)

        else:
            # whitespace（默认）
            count = len(text.split())

        row[token_count_field] = count
        if char_count_field:
            row[char_count_field] = len(text)
        return row

    return process_row


class TokenCountMappingOperation(MappingOperation):
    """
    文本 Token 统计映射操作。

    为数据集中每条记录的指定文本字段计算 token 数量，
    并将结果写入新字段。

    Parameters (通过 params 传入):
        text_field (str):
            待统计的文本字段名，默认 "text"。
        token_count_field (str):
            token 数量写入的目标字段名，默认 "token_count"。
        char_count_field (str | None):
            字符数写入的目标字段名；为 None 时不写入，默认 None。
        tokenizer (str):
            分词方式，可选 "whitespace"（默认）/ "char" /
            "tiktoken" / "huggingface"。
        model_name (str):
            当 tokenizer 为 "tiktoken" 时，指定编码名称（如
            "cl100k_base"、"gpt-4"）；
            当 tokenizer 为 "huggingface" 时，指定模型名称（如
            "bert-base-chinese"）。
            默认 "cl100k_base"。
        print_stats (bool):
            是否在执行后打印聚合统计信息，默认 True。

    Example::

        op = TokenCountMappingOperation({
            "text_field": "content",
            "token_count_field": "content_tokens",
            "char_count_field": "content_chars",
            "tokenizer": "whitespace",
            "print_stats": True,
        })
        result_dataset = op.execute(dataset)
    """


    PARAMS_SCHEMA = {
        "category":    "mapping",
        "description": "统计文本字段的 token 数量，结果写入新字段。支持 whitespace / char / tiktoken / huggingface 四种分词方式",
        "params": {
            "text_field": {
                "type":        "string",
                "required":    False,
                "default":     "text",
                "description": "待统计的文本字段名",
            },
            "token_count_field": {
                "type":        "string",
                "required":    False,
                "default":     "token_count",
                "description": "token 数量写入的目标字段名",
            },
            "char_count_field": {
                "type":        ["string", "null"],
                "required":    False,
                "default":     None,
                "description": "字符数写入的目标字段名；为 null 时不写入字符数",
            },
            "tokenizer": {
                "type":        "string",
                "required":    False,
                "enum":        ["whitespace", "char", "tiktoken", "huggingface"],
                "default":     "whitespace",
                "description": "分词方式：whitespace（按空白字符分割）/ char（按字符计数，适合中文）/ tiktoken（OpenAI BPE）/ huggingface（HF tokenizer）",
            },
            "model_name": {
                "type":        "string",
                "required":    False,
                "default":     "cl100k_base",
                "description": "tokenizer=tiktoken 时指定编码名称（如 cl100k_base）；tokenizer=huggingface 时指定模型名称",
            },
            "print_stats": {
                "type":        "boolean",
                "required":    False,
                "default":     True,
                "description": "是否在执行后打印 token / 字符数聚合统计信息",
            },
        },
        "example": {
            "text_field":        "content",
            "token_count_field": "token_count",
            "char_count_field":  "char_count",
            "tokenizer":         "whitespace",
            "print_stats":       True,
        },
    }
    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """对数据集执行 token 统计并返回扩展后的数据集。"""
        text_field = self.params.get("text_field", "text")
        token_count_field = self.params.get("token_count_field", "token_count")
        char_count_field = self.params.get("char_count_field", None)
        tokenizer_type = self.params.get("tokenizer", "whitespace")
        model_name = self.params.get("model_name", "cl100k_base")
        print_stats = self.params.get("print_stats", True)

        row_fn = _build_row_processor(
            tokenizer_type=tokenizer_type,
            model_name=model_name,
            text_field=text_field,
            token_count_field=token_count_field,
            char_count_field=char_count_field,
        )

        new_ray_dataset = dataset.dataset.map(row_fn)

        result = MultimodalDataset(
            dataset=new_ray_dataset,
            modalities=dataset.modalities,
        )

        if print_stats:
            self._print_stats(result, token_count_field, char_count_field)

        return result

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _print_stats(
        self,
        dataset: MultimodalDataset,
        token_count_field: str,
        char_count_field: Optional[str],
    ) -> None:
        """收集并打印 token / 字符数统计信息。"""
        try:
            rows = dataset.dataset.take_all()
            total = len(rows)
            if total == 0:
                logger.info("[TokenCountMappingOperation] 数据集为空，无统计信息。")
                return

            token_counts: List[int] = [
                r.get(token_count_field, 0) for r in rows
            ]
            total_tokens = sum(token_counts)
            avg_tokens = total_tokens / total
            min_tokens = min(token_counts)
            max_tokens = max(token_counts)

            logger.info(
                "\n[TokenCountMappingOperation] Token 统计摘要\n"
                "  分词方式    : %s\n"
                "  文本字段    : %s\n"
                "  记录总数    : %s\n"
                "  Token 总数  : %s\n"
                "  平均 Token  : %.2f\n"
                "  最小 Token  : %s\n"
                "  最大 Token  : %s",
                self.params.get('tokenizer', 'whitespace'),
                self.params.get('text_field', 'text'),
                total,
                total_tokens,
                avg_tokens,
                min_tokens,
                max_tokens
            )

            if char_count_field:
                char_counts: List[int] = [
                    r.get(char_count_field, 0) for r in rows
                ]
                total_chars = sum(char_counts)
                logger.info(
                    "  字符总数    : %s\n"
                    "  平均字符数  : %.2f",
                    total_chars,
                    total_chars / total
                )

            logger.debug("")
        except Exception as exc:
            logger.error("[TokenCountMappingOperation] 统计信息收集失败: %s", exc)
