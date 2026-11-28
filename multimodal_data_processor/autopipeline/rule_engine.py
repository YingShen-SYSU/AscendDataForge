from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .data_probe import DataProbeResult


@dataclass
class OperationRecommendation:
    operation_name: str
    priority: int               # 1=必须  2=强烈推荐  3=可选
    params: Dict[str, Any]
    reason: str
    estimated_impact: str


@dataclass
class PipelineRecommendation:
    operations: List[OperationRecommendation]
    target_task: str
    estimated_quality_improvement: float
    warnings: List[str] = field(default_factory=list)
    alternatives: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _Rule:
    condition: Callable[[DataProbeResult, Optional[str]], bool]
    recommendations: List[OperationRecommendation]
    description: str


class RuleBasedRecommender:
    """基于规则的算子推荐引擎。

    默认规则集：
    ┌─────────────────────────────────┬──────────────────────────────────┬──────┐
    │ 触发条件                         │ 推荐算子                          │ 优先级│
    ├─────────────────────────────────┼──────────────────────────────────┼──────┤
    │ 任意字段 null_rate > 5%          │ invalid_data_removal             │ 必须  │
    │ duplicate_rate > 5%             │ exact_duplicate_removal          │ 必须  │
    │ 存在文本字段                     │ token_count_mapping              │ 推荐  │
    │ 文本最大长度 > 10000             │ quality_based_filter             │ 推荐  │
    │ 检测到多种模态                   │ schema_alignment                 │ 推荐  │
    │ 恒为 True（收尾）                │ text_saving                      │ 可选  │
    └─────────────────────────────────┴──────────────────────────────────┴──────┘
    """

    def __init__(self) -> None:
        self._rules: List[_Rule] = self._build_default_rules()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def recommend(
        self,
        probe_result: DataProbeResult,
        target_task: str = "general_preprocessing",
        text_field: Optional[str] = None,
    ) -> PipelineRecommendation:
        """根据探针结果推荐算子列表。

        只推荐状态为 implemented 的算子（通过 schema_extractor 过滤）。
        """
        implemented = self._get_implemented_ops()

        collected: List[OperationRecommendation] = []
        warnings: List[str] = []

        for rule in self._rules:
            try:
                if rule.condition(probe_result, text_field):
                    for rec in rule.recommendations:
                        if rec.operation_name in implemented:
                            collected.append(rec)
                        else:
                            warnings.append(
                                f"算子 '{rec.operation_name}' 尚未实现，已跳过"
                            )
            except Exception:
                pass

        # 去重（同名取第一个），保持优先级顺序
        seen = set()
        deduped: List[OperationRecommendation] = []
        for rec in sorted(collected, key=lambda r: r.priority):
            if rec.operation_name not in seen:
                seen.add(rec.operation_name)
                deduped.append(rec)

        # 按优先级排序
        deduped.sort(key=lambda r: r.priority)

        # 估算质量提升
        estimated_improvement = self._estimate_improvement(probe_result, deduped)

        return PipelineRecommendation(
            operations=deduped,
            target_task=target_task,
            estimated_quality_improvement=estimated_improvement,
            warnings=warnings,
        )

    def register_rule(
        self,
        condition: Callable[[DataProbeResult, Optional[str]], bool],
        recommendations: List[OperationRecommendation],
        description: str = "",
    ) -> None:
        """注册自定义规则，扩展规则库。"""
        self._rules.append(
            _Rule(condition=condition, recommendations=recommendations, description=description)
        )

    def to_pipeline_config(self, recommendation: PipelineRecommendation) -> Dict[str, Any]:
        """将推荐结果转换为 MultimodalPipeline(config=...) 可接受的格式。"""
        ops = [
            {"name": rec.operation_name, "params": rec.params}
            for rec in recommendation.operations
        ]
        return {
            "pipeline": {
                "operations": ops
            }
        }

    # ------------------------------------------------------------------
    # Default rules
    # ------------------------------------------------------------------

    def _build_default_rules(self) -> List[_Rule]:
        return [
            _Rule(
                condition=lambda p, _: any(r > 0.05 for r in p.null_rates.values()),
                recommendations=[
                    OperationRecommendation(
                        operation_name="invalid_data_removal",
                        priority=1,
                        params={},
                        reason="检测到字段空值率 > 5%",
                        estimated_impact="清除无效行，提升完整性得分",
                    )
                ],
                description="高空值率触发清理",
            ),
            _Rule(
                condition=lambda p, _: p.duplicate_rate > 0.05,
                recommendations=[
                    OperationRecommendation(
                        operation_name="exact_duplicate_removal",
                        priority=1,
                        params={},
                        reason=f"检测到重复率过高",
                        estimated_impact="去除重复记录，提升唯一性得分",
                    )
                ],
                description="高重复率触发去重",
            ),
            _Rule(
                condition=lambda p, tf: bool(p.text_fields),
                recommendations=[
                    OperationRecommendation(
                        operation_name="token_count_mapping",
                        priority=2,
                        params={"text_field": None},  # 会在推荐时替换
                        reason="存在文本字段，统计 token 数量有助于后续过滤",
                        estimated_impact="新增 token_count 字段，为下游过滤提供依据",
                    )
                ],
                description="文本字段触发 token 统计",
            ),
            _Rule(
                condition=lambda p, _: any(
                    s.get("max_length", 0) > 10000 for s in p.text_stats.values()
                ),
                recommendations=[
                    OperationRecommendation(
                        operation_name="quality_based_filter",
                        priority=2,
                        params={},
                        reason="存在超长文本（> 10000 字符），建议质量过滤",
                        estimated_impact="过滤异常长文本，提升文本质量得分",
                    )
                ],
                description="超长文本触发质量过滤",
            ),
            _Rule(
                condition=lambda p, _: len(p.detected_modalities) > 1,
                recommendations=[
                    OperationRecommendation(
                        operation_name="schema_alignment",
                        priority=2,
                        params={},
                        reason="检测到多模态数据，建议对齐 schema",
                        estimated_impact="统一多模态字段结构，提升一致性得分",
                    )
                ],
                description="多模态数据触发 schema 对齐",
            ),
            _Rule(
                condition=lambda p, _: True,
                recommendations=[
                    OperationRecommendation(
                        operation_name="text_saving",
                        priority=3,
                        params={},
                        reason="保存处理结果",
                        estimated_impact="将处理结果持久化到磁盘",
                    )
                ],
                description="默认：收尾保存",
            ),
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_implemented_ops() -> set:
        try:
            from ...skills.schema_extractor import get_implemented_operations  # type: ignore
            return set(get_implemented_operations())
        except Exception:
            pass
        try:
            from skills.schema_extractor import get_implemented_operations  # type: ignore
            return set(get_implemented_operations())
        except Exception:
            pass
        # Fallback：返回已知已实现算子
        return {
            "text_loading", "image_loading", "video_loading", "audio_loading",
            "multimodal_loading", "text_saving", "image_saving", "video_saving",
            "audio_saving", "multimodal_saving", "exact_duplicate_removal",
            "quality_based_filter", "token_count_mapping", "invalid_data_removal",
        }

    @staticmethod
    def _estimate_improvement(
        probe: DataProbeResult, recs: List[OperationRecommendation]
    ) -> float:
        """粗略估算质量提升幅度（0-1）。"""
        base = probe.quality_report.overall_score if probe.quality_report else 0.5
        # 每个 priority=1 的操作预计提升 0.05，priority=2 提升 0.02
        improvement = sum(0.05 if r.priority == 1 else 0.02 for r in recs)
        return round(min(base + improvement, 1.0) - base, 4)
