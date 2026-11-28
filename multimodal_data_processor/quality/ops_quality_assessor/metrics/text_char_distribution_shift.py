from __future__ import annotations

import math
from collections import Counter
from typing import List, Optional, Tuple, cast

from pydantic import BaseModel

from ..base import BaseMetricAssessor, InvalidMetricInputError, ScoreSpec
from ..context import EvaluationContext
from ..results import MetricResult
from .common import round_score


def _char_ngram_counts(texts: List[str], n: int, ignore_whitespace: bool) -> Counter:
    """统计语料级字符 n-gram 频次（跨样本累加，反映宏观分布）。"""
    counts: Counter = Counter()
    for text in texts:
        chars = [char for char in text if not (ignore_whitespace and char.isspace())]
        if n == 1:
            counts.update(chars)
            continue
        if len(chars) < n:
            continue
        counts.update(
            "".join(chars[index:index + n]) for index in range(len(chars) - n + 1)
        )
    return counts


def _js_divergence(left: Counter, right: Counter) -> float:
    """Jensen-Shannon 散度（以 2 为底），取值 [0, 1]。

    0 表示两个分布完全一致，1 表示完全不重叠。相比 KL 散度，JS 散度对称
    且在一侧概率为 0 时仍然有界，适合比较词表不完全重合的两份语料。
    """
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total == 0 or right_total == 0:
        return 0.0

    divergence = 0.0
    for key in set(left) | set(right):
        p = left.get(key, 0) / left_total
        q = right.get(key, 0) / right_total
        m = (p + q) / 2
        if p > 0:
            divergence += 0.5 * p * math.log2(p / m)
        if q > 0:
            divergence += 0.5 * q * math.log2(q / m)
    # 数值误差可能使结果略微越界，收敛到 [0, 1]
    return min(1.0, max(0.0, divergence))


class TextCharDistributionShiftConfig(BaseModel):
    reference_text_key: Optional[str] = None
    after_text_key: Optional[str] = None
    before_text_key: Optional[str] = None
    ignore_whitespace: bool = True


class TextCharDistributionShiftAssessor(BaseMetricAssessor):
    """字符分布偏移：用 JS 散度衡量处理后语料与参考语料的宏观分布差距。

    分别统计字符 unigram 与 bigram 的语料级频次分布，再计算与参考语料对应
    分布的 Jensen-Shannon 散度（以 2 为底，取值 [0, 1]，越小越接近参考）。

    该指标与逐条相似度互补：逐条相似度反映单样本还原程度，而字符分布反映
    模型训练时实际看到的宏观统计特征是否回到参考语料的水平。bigram 对字符
    搭配更敏感，通常比 unigram 更能暴露残留的异常字符组合。

    若配置了处理前字段，会同时给出处理前的基线散度与收敛倍数，用于量化
    「分布向参考语料靠近了多少」。

    输出分数：
    - unigram_js_divergence                  处理后 unigram 分布与参考的散度
    - bigram_js_divergence                   处理后 bigram 分布与参考的散度
    - baseline_unigram_js_divergence         处理前 unigram 散度（需配置处理前字段）
    - baseline_bigram_js_divergence          处理前 bigram 散度（需配置处理前字段）
    - unigram_js_divergence_reduction_ratio  unigram 散度收敛倍数（需配置处理前字段）
    - bigram_js_divergence_reduction_ratio   bigram 散度收敛倍数（需配置处理前字段）

    收敛倍数为「处理前散度 / 处理后散度」，大于 1 表示分布更接近参考语料；
    处理后散度为 0 时该项记为 0.0 并在 metadata 中标注，避免除零产生误导值。
    """

    metric_name = "text_char_distribution_shift"
    output_scores = (
        "unigram_js_divergence",
        "bigram_js_divergence",
        "baseline_unigram_js_divergence",
        "baseline_bigram_js_divergence",
        "unigram_js_divergence_reduction_ratio",
        "bigram_js_divergence_reduction_ratio",
    )
    score_specs = (
        ScoreSpec(name="unigram_js_divergence"),
        ScoreSpec(name="bigram_js_divergence"),
        ScoreSpec(
            name="baseline_unigram_js_divergence",
            required_config=("before_text_key",),
        ),
        ScoreSpec(
            name="baseline_bigram_js_divergence",
            required_config=("before_text_key",),
        ),
        ScoreSpec(
            name="unigram_js_divergence_reduction_ratio",
            required_config=("before_text_key",),
        ),
        ScoreSpec(
            name="bigram_js_divergence_reduction_ratio",
            required_config=("before_text_key",),
        ),
    )
    config_model = TextCharDistributionShiftConfig

    def _assess(self, context: EvaluationContext) -> MetricResult:
        metric_config = cast(
            TextCharDistributionShiftConfig,
            self.resolve_metric_config(context) or TextCharDistributionShiftConfig(),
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

        before_field: Optional[str] = None
        if metric_config.before_text_key:
            before_field = str(metric_config.before_text_key)
            if not context.has_field(before_field):
                raise InvalidMetricInputError(
                    f"configured before text field is missing: {before_field}"
                )

        ignore_whitespace = bool(metric_config.ignore_whitespace)
        reference_texts = self._texts(context, reference_field)
        after_texts = self._texts(context, after_field)

        reference_unigram = _char_ngram_counts(reference_texts, 1, ignore_whitespace)
        after_unigram = _char_ngram_counts(after_texts, 1, ignore_whitespace)
        if not reference_unigram:
            raise InvalidMetricInputError("reference corpus has no countable character")
        if not after_unigram:
            raise InvalidMetricInputError("target corpus has no countable character")

        reference_bigram = _char_ngram_counts(reference_texts, 2, ignore_whitespace)
        after_bigram = _char_ngram_counts(after_texts, 2, ignore_whitespace)

        unigram_divergence = _js_divergence(after_unigram, reference_unigram)
        bigram_divergence = _js_divergence(after_bigram, reference_bigram)

        baseline_unigram = 0.0
        baseline_bigram = 0.0
        if before_field is not None:
            before_texts = self._texts(context, before_field)
            baseline_unigram = _js_divergence(
                _char_ngram_counts(before_texts, 1, ignore_whitespace), reference_unigram
            )
            baseline_bigram = _js_divergence(
                _char_ngram_counts(before_texts, 2, ignore_whitespace), reference_bigram
            )

        scores, skipped_scores = self.compute_declared_scores(
            context,
            calculators={
                "unigram_js_divergence": lambda: round_score(unigram_divergence),
                "bigram_js_divergence": lambda: round_score(bigram_divergence),
                "baseline_unigram_js_divergence": lambda: round_score(baseline_unigram),
                "baseline_bigram_js_divergence": lambda: round_score(baseline_bigram),
                "unigram_js_divergence_reduction_ratio": lambda: self._reduction_ratio(
                    baseline_unigram, unigram_divergence
                ),
                "bigram_js_divergence_reduction_ratio": lambda: self._reduction_ratio(
                    baseline_bigram, bigram_divergence
                ),
            },
        )

        notices = []
        if "baseline_unigram_js_divergence" in skipped_scores:
            notices.append(
                "before_text_key was not configured; only the post-processing divergence "
                "against the reference corpus was computed, without baseline comparison"
            )

        if scores and skipped_scores:
            status = "warning"
        elif scores:
            status = "passed"
        else:
            status = "failed_precondition"

        return MetricResult(
            metric_name=self.metric_name,
            status=status,
            scores=scores,
            skipped_scores=skipped_scores,
            notices=notices,
            metadata={
                "reference_text_key": reference_field,
                "after_text_key": after_field,
                "before_text_key": before_field,
                "ignore_whitespace": ignore_whitespace,
                "reference_char_count": sum(reference_unigram.values()),
                "after_char_count": sum(after_unigram.values()),
                "reference_unigram_vocab": len(reference_unigram),
                "after_unigram_vocab": len(after_unigram),
                "divergence_log_base": 2,
                "reduction_ratio_undefined": unigram_divergence <= 0.0
                or bigram_divergence <= 0.0,
            },
        )

    @staticmethod
    def _reduction_ratio(baseline: float, current: float) -> float:
        """散度收敛倍数；处理后散度为 0 时无法定义倍数，返回 0.0。"""
        if current <= 0.0:
            return 0.0
        return round_score(baseline / current)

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
