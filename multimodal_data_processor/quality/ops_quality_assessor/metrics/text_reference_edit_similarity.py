from __future__ import annotations

from typing import List, Optional, Tuple, cast

from pydantic import BaseModel

from ..base import BaseMetricAssessor, InvalidMetricInputError, ScoreSpec
from ..context import EvaluationContext
from ..results import MetricResult
from .common import mean, round_score


_EPSILON = 1e-9


def _normalized_edit_similarity(left: str, right: str) -> float:
    """归一化 Levenshtein 相似度，取值 [0, 1]，1 表示完全一致。

    优先使用 rapidfuzz 的 C 实现；两串均为空时约定相似度为 1.0。
    """
    if not left and not right:
        return 1.0
    from rapidfuzz.distance import Levenshtein

    return float(Levenshtein.normalized_similarity(left, right))


class TextReferenceEditSimilarityConfig(BaseModel):
    reference_text_key: Optional[str] = None
    after_text_key: Optional[str] = None
    before_text_key: Optional[str] = None
    max_samples: int = 0
    improvement_epsilon: float = 1e-4


class TextReferenceEditSimilarityAssessor(BaseMetricAssessor):
    """字符级编辑相似度：衡量处理后文本对参考文本的还原程度。

    以参考文本（ground truth）为基准，计算处理后文本的归一化 Levenshtein
    相似度，取值 [0, 1]。相似度越高说明处理结果越接近参考文本。

    若同时配置了处理前字段，还会给出对照口径：处理前的基线相似度、相似度
    增益，以及逐条比较后「变得更接近参考」与「变得更偏离参考」的样本占比。
    这三项用于判断处理方向是否正确——仅看处理后的绝对相似度无法区分
    「本来就接近」与「确实被改好了」。

    输出分数：
    - edit_similarity_mean          处理后与参考的平均相似度
    - exact_restoration_rate        与参考完全一致的样本占比
    - baseline_edit_similarity_mean 处理前与参考的平均相似度（需配置处理前字段）
    - edit_similarity_gain          平均相似度增益（需配置处理前字段）
    - improved_rate                 更接近参考的样本占比（需配置处理前字段）
    - degraded_rate                 更偏离参考的样本占比（需配置处理前字段）

    依赖 rapidfuzz；未安装时本指标返回 failed_precondition，不影响其他指标。
    """

    metric_name = "text_reference_edit_similarity"
    output_scores = (
        "edit_similarity_mean",
        "exact_restoration_rate",
        "baseline_edit_similarity_mean",
        "edit_similarity_gain",
        "improved_rate",
        "degraded_rate",
    )
    score_specs = (
        ScoreSpec(name="edit_similarity_mean"),
        ScoreSpec(name="exact_restoration_rate"),
        ScoreSpec(
            name="baseline_edit_similarity_mean",
            required_config=("before_text_key",),
        ),
        ScoreSpec(name="edit_similarity_gain", required_config=("before_text_key",)),
        ScoreSpec(name="improved_rate", required_config=("before_text_key",)),
        ScoreSpec(name="degraded_rate", required_config=("before_text_key",)),
    )
    config_model = TextReferenceEditSimilarityConfig

    def _assess(self, context: EvaluationContext) -> MetricResult:
        metric_config = cast(
            TextReferenceEditSimilarityConfig,
            self.resolve_metric_config(context) or TextReferenceEditSimilarityConfig(),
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

        references = self._texts(context, reference_field)
        afters = self._texts(context, after_field)
        befores = self._texts(context, before_field) if before_field else None

        pairs = self._aligned_pairs(references, afters, befores)
        if not pairs:
            raise InvalidMetricInputError(
                "no comparable sample: reference text is empty in every row"
            )

        total_row_count = len(references)
        pairs = self._subsample(pairs, metric_config.max_samples)

        try:
            after_scores = [
                _normalized_edit_similarity(after, reference)
                for reference, after, _before in pairs
            ]
        except ImportError as exc:
            raise InvalidMetricInputError(
                "rapidfuzz is required by text_reference_edit_similarity; "
                "install it via `pip install rapidfuzz`"
            ) from exc

        exact_count = sum(1 for reference, after, _before in pairs if after == reference)
        exact_rate = exact_count / len(pairs)

        before_scores: List[float] = []
        if before_field is not None:
            before_scores = [
                _normalized_edit_similarity(before or "", reference)
                for reference, _after, before in pairs
            ]

        epsilon = max(float(metric_config.improvement_epsilon), _EPSILON)
        scores, skipped_scores = self.compute_declared_scores(
            context,
            calculators={
                "edit_similarity_mean": lambda: mean(after_scores),
                "exact_restoration_rate": lambda: round_score(exact_rate),
                "baseline_edit_similarity_mean": lambda: mean(before_scores),
                "edit_similarity_gain": lambda: round_score(
                    mean(after_scores) - mean(before_scores)
                ),
                "improved_rate": lambda: self._changed_rate(
                    after_scores, before_scores, epsilon, improved=True
                ),
                "degraded_rate": lambda: self._changed_rate(
                    after_scores, before_scores, epsilon, improved=False
                ),
            },
        )

        notices = []
        if "improved_rate" in skipped_scores:
            notices.append(
                "before_text_key was not configured; only post-processing similarity "
                "against the reference was computed, without the improved/degraded breakdown"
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
                "evaluated_pair_count": len(pairs),
                "comparable_row_count": len(
                    [item for item in zip(references, afters) if item[0].strip()]
                ),
                "total_row_count": total_row_count,
                "improvement_epsilon": epsilon,
            },
        )

    @staticmethod
    def _changed_rate(
        after_scores: List[float],
        before_scores: List[float],
        epsilon: float,
        improved: bool,
    ) -> float:
        if not before_scores:
            return 0.0
        if improved:
            changed = sum(
                1
                for after, before in zip(after_scores, before_scores)
                if after - before > epsilon
            )
        else:
            changed = sum(
                1
                for after, before in zip(after_scores, before_scores)
                if before - after > epsilon
            )
        return round_score(changed / len(after_scores))

    @staticmethod
    def _texts(context: EvaluationContext, field_name: Optional[str]) -> List[str]:
        if not field_name:
            return []
        return ["" if value is None else str(value) for value in context.values(field_name)]

    @staticmethod
    def _aligned_pairs(
        references: List[str],
        afters: List[str],
        befores: Optional[List[str]],
    ) -> List[Tuple[str, str, Optional[str]]]:
        """按行对齐三方文本，跳过参考文本为空的行（无法度量还原程度）。"""
        pairs: List[Tuple[str, str, Optional[str]]] = []
        for index, reference in enumerate(references):
            if not reference.strip():
                continue
            after = afters[index] if index < len(afters) else ""
            before = None
            if befores is not None:
                before = befores[index] if index < len(befores) else ""
            pairs.append((reference, after, before))
        return pairs

    @staticmethod
    def _subsample(
        pairs: List[Tuple[str, str, Optional[str]]], max_samples: int
    ) -> List[Tuple[str, str, Optional[str]]]:
        """等间隔抽样，结果可复现；max_samples <= 0 或不足时使用全量。"""
        limit = int(max_samples)
        if limit <= 0 or len(pairs) <= limit:
            return pairs
        stride = len(pairs) / limit
        return [pairs[int(index * stride)] for index in range(limit)]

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
