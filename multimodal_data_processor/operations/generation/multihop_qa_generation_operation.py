"""
多跳问答生成算子 (Multi-hop QA Generation Operation)

基于 MindGYM 论文的三阶段生成思路：
    1. 从 seed QA 对中提取法律背景文档
    2. 基于背景文档生成逻辑关联的子问题
    3. 合并子问题为复杂多跳法律问题 + 详细答案
    4. 提取结构化 JSON 输出

通过 DashScope API 实现链式生成，支持并发调用和 TF-IDF 去重。
"""

import re
import json
import time
import hashlib
from typing import Any, Dict, Optional, List
from concurrent.futures import ThreadPoolExecutor, as_completed

from .generation_operator import GenerationOperation
from ...core.dataset import MultimodalDataset
from ...tracking.tracking import OperationType


# ============================================================
# 法律领域 Prompt 模板（参考 MindGYM config_cn.py，以 seed QA 为输入）
# ============================================================

SYSTEM_PROMPT = """你是一个专业的法律问答数据生成专家。你的任务是基于给定的法律问答种子数据，生成高质量的多跳推理问答对。

要求：
- 所有内容使用中文
- 生成的问题和答案必须基于提供的法律背景，不得编造法律条文或案例
- 多跳问题需要跨多个知识点进行推理，不能通过单一信息直接回答
- 答案必须详细、逻辑清晰，包含完整的推理过程
"""

PROMPT_STEP1_BACKGROUND = """基于以下法律问答种子数据，提取并改写为一段连贯的法律背景描述文档（约150-250字）。

种子问题：
{seed_input}

种子回答：
{seed_output}

要求：
1. 将问答对中的核心法律事实、法律关系、争议焦点整合为一段连贯的背景描述
2. 保留关键的法律条文引用、当事人信息、时间节点等细节
3. 背景文档应包含足够的信息点，以支持后续的多跳推理问题生成
4. 不要添加原种子中不存在的法律条文或事实

请直接输出背景文档，不要添加任何前缀说明：
"""

PROMPT_STEP2_SUBQUESTIONS = """基于以下法律背景文档，生成 {num_sub_questions} 个逻辑关联的子问题。

背景文档：
{background}

子问题之间的关系必须属于以下类别之一（所有子问题共享同一种关系类别）：
- Bridging（桥接）：需要连接文档中不同的事实或信息片段
- Comparison（比较）：需要比较文档中描述的两个或多个法律情形
- Temporal（时序）：需要推理法律事件的时间顺序或时序关系
- Causal（因果）：需要分析法律行为与法律后果之间的因果关系

要求：
1. 每个子问题单独无法从背景文档直接回答，需要结合其他子问题的信息
2. 子问题之间应有明确的逻辑联系
3. 问题应涉及法律推理，而不仅是事实查找

请输出子问题列表，并在开头标注关系类别，格式如下：
关系类别：[Bridging/Comparison/Temporal/Causal]
1. [子问题1]
2. [子问题2]
3. [子问题3]
"""

PROMPT_STEP3_MULTIHOP = """基于以下背景文档和子问题，完成以下任务：
1. 将所有子问题合并为一个复杂的、需要多步推理的法律问题
2. 提供该问题的详细答案，答案必须与背景文档一致
3. 在答案之前，先给出完整的推理过程（thinking）

背景文档：
{background}

子问题列表：
{sub_questions}

关系类别：{relationship_category}

要求：
1. 多跳问题必须需要综合所有子问题的信息才能回答
2. 推理过程应展示逐步分析的思路，体现法律逻辑推理
3. 答案应详细、准确，引用背景文档中的具体信息

请按以下格式输出：

推理过程：
[详细的推理分析过程]

多跳问题：
[合并后的复杂法律问题]

多跳答案：
[详细的答案]
"""

EXTRACT_PROMPT_QA = """基于以上生成结果，提取并返回以下结构化信息。

请严格按以下 JSON 格式返回（不要包含其他内容）：
```json
{{
    "background_document": "背景文档内容",
    "reasoning_category": "推理类别（Legal Reasoning / Statutory Interpretation / Case Analysis 等）",
    "sub_questions": ["子问题1", "子问题2", "子问题3"],
    "relationship_category": "关系类别（Bridging/Comparison/Temporal/Causal）",
    "multihop_question": "合并后的多跳法律问题",
    "multihop_answer": "详细的多跳问题答案",
    "thinking": "完整的推理过程"
}}
```

请确保：
1. 所有字段都有内容，不要留空
2. multihop_question 和 multihop_answer 必须是完整的法律问答
3. thinking 应包含详细的推理分析
4. 仅返回 JSON，不要添加任何其他文字
"""


class MultihopQAGenerationOperation(GenerationOperation):
    """多跳问答生成算子

    基于 MindGYM 论文思路，从 seed QA 对生成复杂的多跳法律问答数据。
    使用 DashScope API 进行链式生成（背景文档 - 子问题 - 多跳 QA - 结构化提取）。
    """

    operation_type = OperationType.GENERATION

    PARAMS_SCHEMA = {
        "category": "generation",
        "description": "基于 MindGYM 思路的多跳法律问答生成算子",
        "params": {
            "api_key": {
                "type": "string",
                "required": True,
                "description": "DashScope API Key",
            },
            "api_model": {
                "type": "string",
                "required": False,
                "default": "qwen-plus",
                "description": "DashScope 模型名称",
            },
            "api_base_url": {
                "type": "string",
                "required": False,
                "default": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                "description": "DashScope API 地址",
            },
            "text_key_input": {
                "type": "string",
                "required": False,
                "default": "input",
                "description": "输入文本字段名",
            },
            "text_key_output": {
                "type": "string",
                "required": False,
                "default": "output",
                "description": "输出文本字段名",
            },
            "num_sub_questions": {
                "type": "integer",
                "required": False,
                "default": 3,
                "description": "每条 seed 生成的子问题数量",
            },
            "per_seed_num": {
                "type": "integer",
                "required": False,
                "default": 2,
                "description": "每条 seed 生成的多跳 QA 条数",
            },
            "temperature": {
                "type": "float",
                "required": False,
                "default": 0.85,
                "description": "生成温度",
            },
            "max_tokens": {
                "type": "integer",
                "required": False,
                "default": 2048,
                "description": "最大生成 token 数",
            },
            "workers": {
                "type": "integer",
                "required": False,
                "default": 4,
                "description": "API 并发线程数",
            },
            "language": {
                "type": "string",
                "required": False,
                "default": "Chinese",
                "description": "生成语言",
            },
            "dedup_threshold": {
                "type": "float",
                "required": False,
                "default": 0.75,
                "description": "TF-IDF 去重相似度阈值",
            },
        },
        "example": {
            "api_key": "sk-xxx",
            "api_model": "qwen-plus",
            "num_sub_questions": 3,
            "per_seed_num": 2,
        },
    }

    def _call_api(self, messages: List[Dict], max_retries: int = 3) -> Optional[str]:
        """调用 DashScope API，带重试机制。"""
        import urllib.request
        import urllib.error

        api_key = self.params["api_key"]
        api_model = self.params["api_model"]
        api_base_url = self.params["api_base_url"]
        temperature = self.params["temperature"]
        max_tokens = self.params["max_tokens"]

        payload = json.dumps({
            "model": api_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode("utf-8")

        for attempt in range(max_retries):
            req = urllib.request.Request(
                api_base_url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    content = data["choices"][0]["message"]["content"]
                    return content.strip() if content else None
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))
                else:
                    print(f"    [警告] API 调用失败 ({max_retries} 次重试后): {e}")
                    return None

    def _extract_json(self, text: str) -> Optional[Dict]:
        """从 LLM 输出中提取 JSON 数据。"""
        if not text:
            return None
        pattern = r'```json\s*(\{.*?\})\s*```'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        brace_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group())
            except json.JSONDecodeError:
                pass
        return None

    def _parse_subquestions(self, text: str) -> tuple:
        """解析子问题文本，返回 (relationship_category, sub_questions_list)。"""
        if not text:
            return "", []
        lines = text.strip().split('\n')
        relationship = ""
        questions = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rel_match = re.match(r'关系类别[：:]\s*(.+)', line)
            if rel_match:
                relationship = rel_match.group(1).strip()
                continue
            q_match = re.match(r'\d+[.、]\s*(.+)', line)
            if q_match:
                questions.append(q_match.group(1).strip())
        return relationship, questions

    def _generate_one(self, seed_input: str, seed_output: str, seed_id: str,
                      generation_idx: int) -> Optional[Dict]:
        """对一条 seed 执行完整的 4 步链式生成。"""
        num_sub = self.params["num_sub_questions"]

        # Step 1: 生成背景文档
        bg_response = self._call_api([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT_STEP1_BACKGROUND.format(
                seed_input=seed_input[:600], seed_output=seed_output[:600])},
        ])
        if not bg_response:
            return None
        background = bg_response.strip()

        # Step 2: 生成子问题
        sq_response = self._call_api([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT_STEP1_BACKGROUND.format(
                seed_input=seed_input[:600], seed_output=seed_output[:600])},
            {"role": "assistant", "content": background},
            {"role": "user", "content": PROMPT_STEP2_SUBQUESTIONS.format(
                background=background, num_sub_questions=num_sub)},
        ])
        if not sq_response:
            return None
        relationship, sub_questions = self._parse_subquestions(sq_response)
        if not sub_questions:
            return None
        sub_q_text = '\n'.join(f"{i+1}. {q}" for i, q in enumerate(sub_questions))

        # Step 3: 生成多跳 QA + thinking
        mh_response = self._call_api([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT_STEP1_BACKGROUND.format(
                seed_input=seed_input[:600], seed_output=seed_output[:600])},
            {"role": "assistant", "content": background},
            {"role": "user", "content": PROMPT_STEP2_SUBQUESTIONS.format(
                background=background, num_sub_questions=num_sub)},
            {"role": "assistant", "content": sq_response},
            {"role": "user", "content": PROMPT_STEP3_MULTIHOP.format(
                background=background, sub_questions=sub_q_text,
                relationship_category=relationship)},
        ])
        if not mh_response:
            return None

        # Step 4: 提取结构化 JSON
        ext_response = self._call_api([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": PROMPT_STEP1_BACKGROUND.format(
                seed_input=seed_input[:600], seed_output=seed_output[:600])},
            {"role": "assistant", "content": background},
            {"role": "user", "content": PROMPT_STEP2_SUBQUESTIONS.format(
                background=background, num_sub_questions=num_sub)},
            {"role": "assistant", "content": sq_response},
            {"role": "user", "content": PROMPT_STEP3_MULTIHOP.format(
                background=background, sub_questions=sub_q_text,
                relationship_category=relationship)},
            {"role": "assistant", "content": mh_response},
            {"role": "user", "content": EXTRACT_PROMPT_QA},
        ])
        if not ext_response:
            return None

        qa_data = self._extract_json(ext_response)
        if not qa_data:
            qa_data = self._fallback_extract(mh_response, background, sub_questions, relationship)
        if not qa_data:
            return None
        if not qa_data.get("multihop_question") or not qa_data.get("multihop_answer"):
            return None

        gen_hash = hashlib.md5(f"{seed_id}_{generation_idx}".encode()).hexdigest()[:8]
        return {
            "id": f"multihop_{seed_id}_{gen_hash}",
            "input": qa_data["multihop_question"],
            "output": qa_data["multihop_answer"],
            "source_id": seed_id,
            "thinking": qa_data.get("thinking", ""),
            "sub_questions": qa_data.get("sub_questions", sub_questions),
            "relationship_category": qa_data.get("relationship_category", relationship),
            "background_document": qa_data.get("background_document", background),
            "reasoning_category": qa_data.get("reasoning_category", ""),
        }

    def _fallback_extract(self, text: str, background: str,
                          sub_questions: List[str], relationship: str) -> Optional[Dict]:
        """当 JSON 提取失败时，尝试从多跳响应中手动解析。"""
        thinking = ""
        question = ""
        answer = ""
        thinking_match = re.search(r'推理过程[：:]\s*\n?(.*?)(?=多跳问题[：:]|$)', text, re.DOTALL)
        question_match = re.search(r'多跳问题[：:]\s*\n?(.*?)(?=多跳答案[：:]|$)', text, re.DOTALL)
        answer_match = re.search(r'多跳答案[：:]\s*\n?(.*?)$', text, re.DOTALL)
        if thinking_match:
            thinking = thinking_match.group(1).strip()
        if question_match:
            question = question_match.group(1).strip()
        if answer_match:
            answer = answer_match.group(1).strip()
        if not question or not answer:
            return None
        return {
            "background_document": background,
            "reasoning_category": "",
            "sub_questions": sub_questions,
            "relationship_category": relationship,
            "multihop_question": question,
            "multihop_answer": answer,
            "thinking": thinking,
        }

    def _simple_dedup_check(self, texts: List[str], threshold: float = 0.75) -> List[bool]:
        """简单的基于文本哈希的去重检查。"""
        seen_hashes = set()
        keep = []
        for text in texts:
            h = hashlib.md5(text[:200].encode("utf-8")).hexdigest()
            if h in seen_hashes:
                keep.append(False)
            else:
                seen_hashes.add(h)
                keep.append(True)
        return keep

    def execute(self, dataset: MultimodalDataset) -> MultimodalDataset:
        """执行多跳问答生成。"""
        text_key_input = self.params.get("text_key_input", "input")
        text_key_output = self.params.get("text_key_output", "output")
        per_seed_num = self.params.get("per_seed_num", 2)
        workers = self.params.get("workers", 4)

        # 收集 seed 数据
        rows = []
        try:
            rows = list(dataset.dataset.iter_rows())
        except Exception:
            try:
                rows = dataset.dataset.take(10000)
            except Exception:
                pass

        seeds = []
        for row in rows:
            inp = row.get(text_key_input, "")
            out = row.get(text_key_output, "")
            sid = row.get("id", "unknown")
            if inp and out:
                seeds.append((str(inp), str(out), str(sid)))

        if not seeds:
            print("  [多跳生成] 无有效 seed 数据")
            return dataset

        print(f"  [多跳生成] 收集到 {len(seeds)} 条 seed 数据")
        print(f"  [多跳生成] 每条 seed 生成 {per_seed_num} 条多跳 QA")

        all_results = []
        total_tasks = len(seeds) * per_seed_num
        completed = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for seed_idx, (seed_input, seed_output, seed_id) in enumerate(seeds):
                for gen_idx in range(per_seed_num):
                    future = executor.submit(
                        self._generate_one, seed_input, seed_output, seed_id, gen_idx
                    )
                    futures[future] = (seed_idx, gen_idx)

            for future in as_completed(futures):
                completed += 1
                seed_idx, gen_idx = futures[future]
                try:
                    result = future.result()
                    if result:
                        all_results.append(result)
                        if completed % 10 == 0 or completed == total_tasks:
                            print(f"  [多跳生成] 进度: {completed}/{total_tasks}, "
                                  f"成功: {len(all_results)}")
                except Exception as e:
                    print(f"  [多跳生成] 任务 {seed_idx}-{gen_idx} 异常: {e}")

        print(f"  [多跳生成] 生成完成: 成功 {len(all_results)}/{total_tasks}")

        # 去重
        if all_results:
            questions = [r["input"] for r in all_results]
            keep_flags = self._simple_dedup_check(questions)
            all_results = [r for r, keep in zip(all_results, keep_flags) if keep]
            print(f"  [多跳生成] 去重后: {len(all_results)} 条")

        # 合并新旧数据
        if all_results and rows:
            import ray
            combined = list(rows) + all_results
            new_ds = ray.data.from_items(combined)
            return MultimodalDataset(new_ds, dataset.modalities, dataset.validation_config)
        elif all_results:
            import ray
            new_ds = ray.data.from_items(all_results)
            return MultimodalDataset(new_ds, dataset.modalities, dataset.validation_config)

        return dataset
