from __future__ import annotations

import re
from typing import List, Optional, Tuple, cast

from pydantic import BaseModel, Field

from ..base import BaseMetricAssessor, InvalidMetricInputError
from ..context import EvaluationContext
from ..results import MetricResult
from .common import round_score


# 孤立标点：清洗删除词或短语后遗留、语法上不成立的标点残渣
DEFAULT_ISOLATED_PUNCTUATION_RULES = (
    # 句末终止符后紧跟次要标点，如 "。，"：中间的词被删除后留下的空标点
    r"[。！？；][，、]",
    # 行首出现次要标点：行首短语被删除后标点落到了开头
    r"(?m)^[ \t]*[，,、；;：:]",
)

# 畸形标签：形似标签但结构残缺的片段。正常标签不会在左尖括号后直接出现空白，
# 也不会缺少标签名就带属性赋值；出现这两种形态说明标签名被逐词删除破坏了。
DEFAULT_MALFORMED_TAG_RULES = (
    r"<\s+[^<>]{0,60}=",
    r"<\s*=",
)


class TextArtifactRegressionConfig(BaseModel):
    reference_text_key: Optional[str] = None
    after_text_key: Optional[str] = None
    isolated_punctuation_rules: List[str] = Field(default_factory=list)
    malformed_tag_rules: List[str] = Field(default_factory=list)
    use_default_rules: bool = True
    char_loss_threshold: float = 0.05


class TextArtifactRegressionAssessor(BaseMetricAssessor):
    """结构瑕疵回归：检查清洗是否引入了参考语料中不存在的文本残渣。

    清洗规则删除词、短语或标签时，可能留下语法上不成立的碎片——例如句末标点后
    紧跟一个空逗号，或标签名被删掉后剩下的属性赋值残片。这类瑕疵不会明显拉低
    整体相似度，但会以固定形态大量出现在训练数据里。

    本指标以参考语料为基线做对照，这一点是必需的：参考语料本身也可能含有少量
    同形态片段，若不减去基线就会把语料固有现象误判为清洗引入的问题。

    孤立标点与畸形标签用「每千字符密度差」而非倍数表示，因为参考语料中这两类
    片段可能为零，倍数会无从定义；换行与字符总量的基线不会为零，因此用比值。

    输出分数：
    - isolated_punctuation_per_kchar         处理后每千字符的孤立标点数
    - isolated_punctuation_excess_per_kchar  相对参考语料每千字符多出的孤立标点数
    - malformed_tag_per_kchar                处理后每千字符的畸形标签数
    - malformed_tag_excess_per_kchar         相对参考语料每千字符多出的畸形标签数
    - newline_count_ratio                    换行总量与参考语料的比值
    - char_count_ratio                       字符总量与参考语料的比值
    - char_loss_sample_rate                  字符缺失超过阈值的样本占比

    excess 类分数大于 0 表示清洗引入了参考语料中没有的残渣；换行比值明显大于 1
    说明注入的多余换行未被清理；字符比值明显小于 1 或缺失样本占比偏高，说明存在
    内容被过度删除的风险。
    """

    metric_name = "text_artifact_regression"
    output_scores = (
        "isolated_punctuation_per_kchar",
        "isolated_punctuation_excess_per_kchar",
        "malformed_tag_per_kchar",
        "malformed_tag_excess_per_kchar",
        "newline_count_ratio",
        "char_count_ratio",
        "char_loss_sample_rate",
    )
    config_model = TextArtifactRegressionConfig

    def _assess(self, context: EvaluationContext) -> MetricResult:
        metric_config = cast(
            TextArtifactRegressionConfig,
            self.resolve_metric_config(context) or TextArtifactRegressionConfig(),
        )

        reference_field = self._resolve_field(
            context,
            metric_config.reference_text_key,
            ("reference_text", "origin_text", "ground_truth_text", "reference"),
            "reference",
        )
        after_field = self._resolve_field(
            context,
            metric_config.after_text_key,
            ("after_text", "text", "output_text", "cleaned_text"),
            "after",
        )

        punctuation_rules = self._build_rules(
            metric_config.isolated_punctuation_rules,
            DEFAULT_ISOLATED_PUNCTUATION_RULES,
            metric_config.use_default_rules,
        )
        tag_rules = self._build_rules(
            metric_config.malformed_tag_rules,
            DEFAULT_MALFORMED_TAG_RULES,
            metric_config.use_default_rules,
        )
        if not punctuation_rules and not tag_rules:
            raise InvalidMetricInputError("artifact rules are not configured")

        references = self._texts(context, reference_field)
        afters = self._texts(context, after_field)
        if not references:
            raise InvalidMetricInputError("reference text field has no value")

        reference_chars = 0
        after_chars = 0
        reference_newlines = 0
        after_newlines = 0
        reference_punctuation = 0
        after_punctuation = 0
        reference_tags = 0
        after_tags = 0
        comparable_rows = 0
        char_loss_rows = 0
        threshold = max(0.0, float(metric_config.char_loss_threshold))

        for index, reference in enumerate(references):
            after = afters[index] if index < len(afters) else ""

            reference_chars += len(reference)
            after_chars += len(after)
            reference_newlines += reference.count("\n")
            after_newlines += after.count("\n")
            reference_punctuation += self._count_matches(reference, punctuation_rules)
            after_punctuation += self._count_matches(after, punctuation_rules)
            reference_tags += self._count_matches(reference, tag_rules)
            after_tags += self._count_matches(after, tag_rules)

            if not reference.strip():
                continue
            comparable_rows += 1
            loss = (len(reference) - len(after)) / len(reference)
            if loss > threshold:
                char_loss_rows += 1

        if reference_chars == 0:
            raise InvalidMetricInputError("reference text is empty in every row")

        after_punctuation_density = self._per_kchar(after_punctuation, after_chars)
        reference_punctuation_density = self._per_kchar(reference_punctuation, reference_chars)
        after_tag_density = self._per_kchar(after_tags, after_chars)
        reference_tag_density = self._per_kchar(reference_tags, reference_chars)

        scores = {
            "isolated_punctuation_per_kchar": round_score(after_punctuation_density),
            "isolated_punctuation_excess_per_kchar": round_score(
                after_punctuation_density - reference_punctuation_density
            ),
            "malformed_tag_per_kchar": round_score(after_tag_density),
            "malformed_tag_excess_per_kchar": round_score(
                after_tag_density - reference_tag_density
            ),
            "newline_count_ratio": round_score(
                self._ratio(after_newlines, reference_newlines)
            ),
            "char_count_ratio": round_score(self._ratio(after_chars, reference_chars)),
            "char_loss_sample_rate": round_score(
                char_loss_rows / comparable_rows if comparable_rows else 0.0
            ),
        }

        return MetricResult(
            metric_name=self.metric_name,
            status="passed",
            scores=scores,
            metadata={
                "reference_text_key": reference_field,
                "after_text_key": after_field,
                "evaluated_row_count": len(references),
                "comparable_row_count": comparable_rows,
                "char_loss_threshold": threshold,
                "isolated_punctuation_count": after_punctuation,
                "reference_isolated_punctuation_count": reference_punctuation,
                "malformed_tag_count": after_tags,
                "reference_malformed_tag_count": reference_tags,
                "newline_count": after_newlines,
                "reference_newline_count": reference_newlines,
                "char_count": after_chars,
                "reference_char_count": reference_chars,
                "isolated_punctuation_rule_count": len(punctuation_rules),
                "malformed_tag_rule_count": len(tag_rules),
            },
        )

    @staticmethod
    def _build_rules(
        configured: List[str],
        defaults: Tuple[str, ...],
        use_defaults: bool,
    ) -> List[re.Pattern]:
        patterns = [str(item) for item in configured if item]
        if use_defaults:
            patterns.extend(defaults)
        compiled = []
        for pattern in patterns:
            try:
                compiled.append(re.compile(pattern))
            except re.error as exc:
                raise InvalidMetricInputError(
                    f"invalid artifact rule regex: {pattern} ({exc})"
                ) from exc
        return compiled

    @staticmethod
    def _count_matches(text: str, rules: List[re.Pattern]) -> int:
        if not text:
            return 0
        return sum(len(rule.findall(text)) for rule in rules)

    @staticmethod
    def _per_kchar(count: int, char_count: int) -> float:
        """每千字符出现次数；用密度而非绝对数，避免样本量差异影响可比性。"""
        if char_count <= 0:
            return 0.0
        return count * 1000.0 / char_count

    @staticmethod
    def _ratio(current: int, baseline: int) -> float:
        if baseline <= 0:
            return 0.0
        return current / baseline

    @staticmethod
    def _texts(context: EvaluationContext, field_name: Optional[str]) -> List[str]:
        if not field_name:
            return []
        return ["" if value is None else str(value) for value in context.values(field_name)]

    @staticmethod
    def _resolve_field(
        context: EvaluationContext,
        configured: Optional[str],
        candidates: Tuple[str, ...],
        role: str,
    ) -> str:
        if configured:
            if context.has_field(str(configured)):
                return str(configured)
            raise InvalidMetricInputError(
                f"configured {role} text field is missing: {configured}"
            )
        for candidate in candidates:
            if context.has_field(candidate):
                return candidate
        raise InvalidMetricInputError(
            f"missing {role} text field; expected one of: " + ", ".join(candidates)
        )
