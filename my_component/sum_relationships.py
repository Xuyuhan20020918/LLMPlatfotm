import pandas as pd
import json
import asyncio
import numpy as np
import os
from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

# ================= 配置区域 =================
API_KEY = "sk-560a3bb382144489badeacae81e09c05"
BASE_URL = "https://api.deepseek.com"
MODEL_NAME = "deepseek-chat"

# 推荐使用支持中文技术术语的 BGE 模型
EMBEDDING_MODEL_PATH = "BAAI/bge-small-zh-v1.5"

SIMILARITY_THRESHOLD = 0.78  # 略微调低阈值以增强同义词合并效果
CONCURRENT_LIMIT = 15  # 并发限制
# ============================================

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
sem = asyncio.Semaphore(CONCURRENT_LIMIT)


class SemanticRegistry:
    def __init__(self, embedding_model):
        self.model = embedding_model
        self.terms: List[str] = []
        self.vectors = None
        self.counts = Counter()
        self.lock = asyncio.Lock()

    async def register(self, text: str):
        if not text: return "未分类"

        # 优化点 1: 先尝试快速锁定读取，看是否存在精确匹配
        if text in self.terms:
            return text

        # 优化点 2: 在锁外计算向量，避免阻塞
        new_vec = self.model.encode([text], convert_to_tensor=True)

        async with self.lock:
            if not self.terms:
                self.terms.append(text)
                self.vectors = new_vec
                return text

            import torch
            cos_sim = torch.nn.functional.cosine_similarity(new_vec, self.vectors)
            max_sim, max_idx = torch.max(cos_sim, dim=0)

            if max_sim.item() > SIMILARITY_THRESHOLD:
                best_term = self.terms[max_idx.item()]
                self.counts[best_term] += 1
                return best_term
            else:
                self.terms.append(text)
                self.vectors = torch.cat([self.vectors, new_vec], dim=0)
                return text


def get_summarize_with_rag_prompt(source, target, description, facts_text, candidates_str):
    return f"""
### 角色
你是一个知识图谱本体论专家与工业技术分析专家。
你的任务是将两个实体间的复杂描述压缩为一个“标准化的中文关系谓语”。

### 输入数据
- 实体 A (源): {source}
- 实体 B (尾): {target}
- 原始描述: {description}
- 支撑事实: 
{facts_text}

### 【RAG 记忆检索】系统已有的标准关系参考
为了保持图谱的一致性，请优先检查以下词汇。如果语义匹配（覆盖率 > 80%），**必须**直接使用：
{candidates_str if candidates_str else "（暂无相关词汇，请根据文本定义新词）"}

### 谓语生成准则
1. **极简主义**：输出必须是 1 个词，且**严禁超过 4 个汉字**。
2. **去冗余**：不要包含“关系是”、“表现为”等废话。仅输出该词。
3. **专业性**：
   - 物理连接：如“固定于”、“连接”、“通信”。
   - 失效逻辑：如“导致”、“诱发”、“表现为”。
   - 隶属关系：如“属于”、“构成”、“研发”。
4. **决策优先级**：
   - 优先从“标准关系参考”中选择。
   - 若参考词均不适用，则创造一个精准、抽象的工业术语。

### 你的回答 (仅输出选定的词):
"""


# ================= 核心处理逻辑 =================

async def call_llm(prompt: str) -> str:
    async with sem:
        try:
            response = await client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return "相关"


async def process_single_row(index, row, fact_map, registry: SemanticRegistry):
    source = row['source']
    target = row['target']

    # 1. 提取支撑事实上下文
    fids = [int(item['element']) if isinstance(item, dict) else int(item) for item in row.get('fact_ids', [])]
    facts_text = "\n".join([f"- {fact_map.get(fid, '')}" for fid in fids if fid in fact_map])
    desc = " ".join(row['description']) if isinstance(row['description'], list) else str(row['description'])

    # 2. 【RAG 检索】基于原始描述寻找最接近的已有谓语
    loop = asyncio.get_running_loop()
    # 使用描述的语义去搜寻库中已有的“谓语词”
    desc_vector = await loop.run_in_executor(None, registry.encode, desc)
    similar_candidates = await registry.search_similar(desc_vector, top_k=5, threshold=0.7)
    candidates_str = "\n".join([f"- '{c[0]}' (库中已出现 {c[2]} 次)" for c in similar_candidates])

    # 3. LLM 决策
    prompt = get_summarize_with_rag_prompt(source, target, desc, facts_text, candidates_str)
    final_word = await call_llm(prompt)

    # 清洗结果
    final_word = final_word.replace("。", "").replace("关系：", "").strip()[:4]
    if not final_word: final_word = "相关"

    # 4. 更新注册表 (RAG 闭环)
    # 如果 final_word 是全新的，计算其向量存入；如果是已有的，仅增加词频
    if final_word not in registry.counts:
        final_vector = await loop.run_in_executor(None, registry.encode, final_word)
        await registry.add_or_update(final_word, final_vector)
    else:
        await registry.add_or_update(final_word)

    if index % 50 == 0:
        print(f"进度 [{index}]: {source} --({final_word})--> {target}")

    return final_word


def add_tuple_id_column(entities_path, rels_path, output_path):
    """为 KGE 或下游分析生成数字 ID 映射"""
    df_ent = pd.read_parquet(entities_path)
    entity_to_id = {name: idx for idx, name in enumerate(df_ent['title'])}
    df_rel = pd.read_parquet(rels_path)

    df_rel['source_id'] = df_rel['source'].map(entity_to_id)
    df_rel['target_id'] = df_rel['target'].map(entity_to_id)
    df_rel['tuple_id'] = list(zip(df_rel.source_id, df_rel.target_id))

    df_rel.dropna(subset=['source_id', 'target_id']).to_parquet(output_path)
    print(f"🔗 ID 映射完成 -> {output_path}")


async def process_relationships_pipeline(parquet_path, fact_jsonl, output_path):
    print(f"🚀 开始优化处理关系汇总...")

    # 加载数据
    fact_map = {}
    with open(fact_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            fact_map[str(data['fact_ids'])] = data.get('fact_content', '')

    df = pd.read_parquet(parquet_path)
    embed_model = SentenceTransformer(EMBEDDING_MODEL_PATH)
    registry = SemanticRegistry(embed_model)

    # 优化点 3: 批量去重处理 (大幅提升速度的关键)
    # 我们不按行处理，而是按“事实ID+原始关系词”的组合去重
    unique_tasks_map = {}  # {(fact_id, raw_rel): future}

    async def get_summary(fid, raw_rel):
        context = fact_map.get(str(fid), "")
        prompt = f"背景信息：{context}\n请简化这个关系描述：'{raw_rel}'。要求：仅返回一个简短的名词或动词（如：属于、研发、位于），不要解释。"
        try:
            async with sem:
                response = await client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=10
                )
                summary = response.choices[0].message.content.strip()
                # 归一化处理
                return await registry.register(summary)
        except:
            return await registry.register(raw_rel)

    # 收集任务
    print(f"📦 正在分析 {len(df)} 条关系，已开启去重缓存...")
    tasks = []
    row_task_keys = []

    for _, row in df.iterrows():
        key = (row['fact_ids'], row['relationships'])  # 注意这里之前可能是 row['relationship']，请检查你df列名
        row_task_keys.append(key)
        if key not in unique_tasks_map:
            unique_tasks_map[key] = asyncio.create_task(get_summary(row['fact_ids'], row['relationships']))

    # 等待去重后的任务完成
    await asyncio.gather(*unique_tasks_map.values())

    # 回填结果
    # 统一命名为 relationships (复数)
    df['relationships'] = [unique_tasks_map[k].result() for k in row_task_keys]

    df.to_parquet(output_path, index=False)
    print(f"✨ 处理完成！结果保存至: {output_path}")



if __name__ == "__main__":
    asyncio.run(process_relationships_pipeline(parquet_path=r'D:\M_GraphRAG\my_rag\cache\long\final_relationships.parquet', fact_jsonl=r'D:\M_GraphRAG\my_rag\data\cache\[OCR]_201不锈钢带断裂失效分析_朱延闯_20260312_1849\fact_output.jsonl', output_path=r'D:\M_GraphRAG\my_rag\data\cache\[OCR]_201不锈钢带断裂失效分析_朱延闯_20260312_1849\tuple.parquet'))