from __future__ import annotations

from typing import Any, Dict, Optional

import logging

logger = logging.getLogger(__name__)

from .data_probe import DataProbe, DataProbeResult
from .rule_engine import PipelineRecommendation, RuleBasedRecommender


class AutoPipeline:
    """AutoPipeline 智能构建入口。

    三步流程：
      1. analyze(dataset) → DataProbeResult
      2. recommend(...) → PipelineRecommendation
      3. build(recommendation) → MultimodalPipeline

    也提供一键接口：auto_build_and_run(dataset, ...)
    """

    def __init__(
        self,
        llm_advisor_enabled: bool = False,
        llm_client: Optional[Any] = None,  # anthropic.Anthropic 或兼容客户端
        sample_size: int = 500,
    ):
        self.llm_advisor_enabled = llm_advisor_enabled
        self.llm_client = llm_client
        self._probe = DataProbe(sample_size=sample_size)
        self._recommender = RuleBasedRecommender()
        self._last_probe: Optional[DataProbeResult] = None
        self._last_recommendation: Optional[PipelineRecommendation] = None

    # ------------------------------------------------------------------
    # Step 1
    # ------------------------------------------------------------------

    def analyze(self, dataset) -> DataProbeResult:
        """Step 1: 对数据集进行特征采集。"""
        self._last_probe = self._probe.probe(dataset)
        return self._last_probe

    # ------------------------------------------------------------------
    # Step 2
    # ------------------------------------------------------------------

    def recommend(
        self,
        target_task: str = "general_preprocessing",
        user_requirements: Optional[str] = None,
        text_field: Optional[str] = None,
        probe_result: Optional[DataProbeResult] = None,
    ) -> PipelineRecommendation:
        """Step 2: 推荐算子列表。

        Args:
            target_task: 目标任务描述（如 'general_preprocessing'、'text_quality_cleaning'）
            user_requirements: 用户自然语言需求（供 LLM 增强使用）
            text_field: 主文本字段（覆盖自动检测）
            probe_result: 探针结果，默认使用上一次 analyze() 的结果
        """
        probe = probe_result or self._last_probe
        if probe is None:
            raise ValueError("请先调用 analyze() 或传入 probe_result")

        recommendation = self._recommender.recommend(probe, target_task, text_field)

        # 用文本字段填充 token_count_mapping 的 text_field 参数
        actual_text_field = text_field or (probe.text_fields[0] if probe.text_fields else "text")
        for rec in recommendation.operations:
            if rec.operation_name == "token_count_mapping":
                rec.params["text_field"] = actual_text_field

        if self.llm_advisor_enabled and self.llm_client:
            try:
                recommendation = self._enhance_with_llm(
                    probe, recommendation, user_requirements
                )
            except Exception as e:
                logger.warning("[AutoPipeline] LLM 增强失败，回退到规则推荐：%s", e)

        self._last_recommendation = recommendation
        return recommendation

    # ------------------------------------------------------------------
    # Step 3
    # ------------------------------------------------------------------

    def build(
        self,
        recommendation: Optional[PipelineRecommendation] = None,
        auto_run: bool = False,
        dataset=None,
    ):
        """Step 3: 构建 MultimodalPipeline 实例。

        Args:
            recommendation: 推荐结果，默认使用上一次 recommend() 的结果
            auto_run: 是否立即执行
            dataset: auto_run=True 时传入的输入数据集

        Returns:
            MultimodalPipeline 实例（auto_run=False）或
            (MultimodalPipeline, MultimodalDataset)（auto_run=True）
        """
        rec = recommendation or self._last_recommendation
        if rec is None:
            raise ValueError("请先调用 recommend() 或传入 recommendation")

        from ..core.pipeline import MultimodalPipeline

        config = self._recommender.to_pipeline_config(rec)
        pipeline = MultimodalPipeline(config=config)

        if auto_run:
            if dataset is None:
                raise ValueError("auto_run=True 时必须提供 dataset")
            result = pipeline.run(dataset)
            return pipeline, result

        return pipeline

    # ------------------------------------------------------------------
    # One-shot interface
    # ------------------------------------------------------------------

    def auto_build_and_run(
        self,
        dataset,
        target_task: str = "general_preprocessing",
        user_requirements: Optional[str] = None,
        text_field: Optional[str] = None,
    ) -> Dict[str, Any]:
        """一键接口：探针 → 推荐 → 构建 → 执行。

        Returns:
            {
                "probe_result": DataProbeResult,
                "recommendation": PipelineRecommendation,
                "pipeline_config": dict,
                "output_dataset": MultimodalDataset,
                "tracking_report": TrackingMetadata,
            }
        """
        probe_result = self.analyze(dataset)
        recommendation = self.recommend(
            target_task=target_task,
            user_requirements=user_requirements,
            text_field=text_field,
            probe_result=probe_result,
        )
        pipeline_config = self._recommender.to_pipeline_config(recommendation)
        pipeline, output_dataset = self.build(
            recommendation=recommendation, auto_run=True, dataset=dataset
        )
        tracking_report = pipeline.get_tracking_report()

        return {
            "probe_result": probe_result,
            "recommendation": recommendation,
            "pipeline_config": pipeline_config,
            "output_dataset": output_dataset,
            "tracking_report": tracking_report,
        }

    # ------------------------------------------------------------------
    # Explain
    # ------------------------------------------------------------------

    def explain_recommendation(
        self, recommendation: Optional[PipelineRecommendation] = None
    ) -> str:
        """生成人类可读的推荐说明。"""
        rec = recommendation or self._last_recommendation
        if rec is None:
            return "尚无推荐结果，请先调用 recommend()。"

        priority_label = {1: "【必须】", 2: "【强烈推荐】", 3: "【可选】"}
        lines = [
            f"目标任务：{rec.target_task}",
            f"预计质量提升：{rec.estimated_quality_improvement:+.1%}",
            "",
            "推荐算子列表：",
        ]
        for op in rec.operations:
            prio = priority_label.get(op.priority, "")
            lines.append(f"  {prio} {op.operation_name}")
            lines.append(f"    原因：{op.reason}")
            lines.append(f"    预期影响：{op.estimated_impact}")
            if op.params:
                lines.append(f"    参数：{op.params}")

        if rec.warnings:
            lines.append("")
            lines.append("警告：")
            for w in rec.warnings:
                lines.append(f"  - {w}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # LLM enhancement
    # ------------------------------------------------------------------

    def _enhance_with_llm(
        self,
        probe: DataProbeResult,
        recommendation: PipelineRecommendation,
        user_requirements: Optional[str],
    ) -> PipelineRecommendation:
        """通过 LLM 增强推荐结果。

        将探针描述 + 当前推荐 + 用户需求发给 Claude，
        复用现有 skills/function_tools.py 的 FUNCTION_TOOLS。
        解析失败时降级返回规则推荐结果。
        """
        try:
            from skills.function_tools import FUNCTION_TOOLS  # type: ignore
        except ImportError:
            FUNCTION_TOOLS = []

        probe_desc = probe.to_description()
        current_ops = [r.operation_name for r in recommendation.operations]

        system_prompt = (
            "你是一名多模态数据处理专家。请根据数据特征和用户需求，"
            "优化或确认推荐的数据处理算子列表。"
            "只推荐可用的算子，并说明理由。"
        )
        user_msg = f"""数据特征：
{probe_desc}

当前规则推荐的算子：{', '.join(current_ops)}

用户需求：{user_requirements or '无特殊需求，按标准数据质量提升流程处理'}

请确认或调整算子推荐列表，返回 JSON 格式：
{{"operations": [{{"name": "算子名", "reason": "理由"}}]}}"""

        response = self.llm_client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_msg}],
            tools=FUNCTION_TOOLS or [],
        )

        # 解析 LLM 响应
        import json
        for block in response.content:
            if hasattr(block, "text"):
                text = block.text
                start = text.find("{")
                end = text.rfind("}") + 1
                if start >= 0 and end > start:
                    try:
                        data = json.loads(text[start:end])
                        ops_data = data.get("operations", [])
                        new_ops = []
                        for op in ops_data:
                            name = op.get("name", "")
                            reason = op.get("reason", "LLM 推荐")
                            new_ops.append(
                                __import__(
                                    "multimodal_data_processor.autopipeline.rule_engine",
                                    fromlist=["OperationRecommendation"],
                                ).OperationRecommendation(
                                    operation_name=name,
                                    priority=2,
                                    params={},
                                    reason=reason,
                                    estimated_impact="LLM 评估",
                                )
                            )
                        if new_ops:
                            recommendation.operations = new_ops
                        return recommendation
                    except Exception:
                        pass

        return recommendation
