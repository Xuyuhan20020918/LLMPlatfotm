import asyncio
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

# --- GraphRAG 配置 / typing / utils imports (与你现有代码保持一致) ---
from graphrag.graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.graphrag.config.models.extract_graph_config import ExtractGraphConfig
from graphrag.graphrag.config.models.language_model_config import LanguageModelConfig

from graphrag.graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.graphrag.index.typing.context import PipelineRunContext
from graphrag.graphrag.index.typing.state import PipelineState
from graphrag.graphrag.index.typing.stats import PipelineRunStats

# 注意：使用你已经能跑通的 utils 中的读写函数
from graphrag.graphrag.utils.storage import write_table_to_storage, load_table_from_storage

from graphrag.graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.graphrag.cache.pipeline_cache import PipelineCache

from graphrag.graphrag.config.enums import AuthType, ModelType

# GraphRAG 的两个 workflow（函数签名均为 run_workflow(config, context)）
from graphrag.graphrag.index.workflows.extract_graph import run_workflow as run_extract_workflow
from graphrag.graphrag.index.workflows.finalize_graph import run_workflow as run_finalize_workflow


# -----------------------------
# Step 0: 用户配置（调整路径与 prompt）
# -----------------------------




# =====================================================================
# MinimalPipelineStorage / Callback / Cache / Stats / State
# =====================================================================
class MinimalPipelineStorage:
    """简单字典存储，实现 PipelineStorage 的必要异步接口（与你之前的实现一致）。"""

    def __init__(self):
        self.store: dict[str, bytes | pd.DataFrame] = {}
        self.creation_time = datetime.now()

    async def get(self, key: str, as_bytes: bool = False, encoding: str | None = None):
        value = self.store.get(key, None)
        if value is None:
            return None
        # 当请求 bytes 时，如果存的是 DataFrame，返回 parquet bytes
        if as_bytes and isinstance(value, pd.DataFrame):
            return value.to_parquet()
        if as_bytes and isinstance(value, bytes):
            return value
        return value

    async def set(self, key: str, value, encoding: str | None = None):
        # value 期望为 bytes（parquet）或 DataFrame；我们保存 DataFrame 以便后续检视
        # 若外部直接传 bytes（例如 write_table_to_storage 传的是 table.to_parquet()），我们也保存 bytes
        self.store[key] = value

    async def delete(self, key: str):
        self.store.pop(key, None)

    async def has(self, key: str) -> bool:
        return key in self.store

    async def clear(self):
        self.store.clear()

    async def child(self, name: str):
        # 返回新实例以模拟子目录
        return MinimalPipelineStorage()

    async def find(self, key_prefix: str):
        return [k for k in self.store.keys() if k.startswith(key_prefix)]

    async def get_creation_date(self, key: str = None):
        return self.creation_time

    def keys(self):
        return list(self.store.keys())


class MinimalCallbacks(WorkflowCallbacks):
    """最小回调实现：你可以在这里扩展日志/监控功能。"""
    pass


class MinimalPipelineCache(PipelineCache):
    """内存缓存实现，用于测试 workflow"""

    def __init__(self):
        self.store = {}

    def child(self, name: str):
        return self

    async def clear(self):
        self.store.clear()

    async def delete(self, key: str):
        self.store.pop(key, None)

    async def get(self, key: str):
        return self.store.get(key, None)

    async def has(self, key: str):
        return key in self.store

    async def set(self, key: str, value):
        self.store[key] = value


# =====================================================================
# Step 1: 读取 jsonl -> 构建 text_units DataFrame
# =====================================================================
def load_text_units_from_jsonl(chunk_path:str,fact_path:str) -> pd.DataFrame:
    rows = []

    # with open(fact_path, "r", encoding="utf-8") as f:
    #     for line in f:
    #         if not line.strip():
    #             continue
    #         obj = json.loads(line)
    #         rows.append({"id": obj.get("fact_id"),"chunk_id": obj.get("chunk_id"), "text": obj.get("fact_content")})


    with open(chunk_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append({"id": obj.get("fact_id"),"chunk_id": obj.get("chunk_id"), "text": obj.get("chunk_content")})

    df = pd.DataFrame(rows)

    return df


# =====================================================================
# Step 2: 构建 GraphRagConfig（按需修改模型配置）
# =====================================================================
def build_graph_config(prompt_file_path: str) -> GraphRagConfig:
    # 这里使用你原来可用的 Ollama 配置为默认模型
    ollama_model_config = LanguageModelConfig(
        model_id="local_ollama",
        type=ModelType.Chat,
        model="qwen2.5:7b",
        model_provider="ollama",
        api_key="local",
        api_base="http://127.0.0.1:11434",
        auth_type=AuthType.APIKey,
        async_mode="asyncio",
        concurrent_requests=8,
        max_tokens=2048,
        temperature=0.0,
    )

    deepseek_model_config = LanguageModelConfig(
        type="chat",  # 对话类型
        model="deepseek-chat",  # Qwen 模型标识
        model_provider="openai",  # LiteLLM 提供商
        api_key="sk-560a3bb382144489badeacae81e09c05",  # 必填
        api_base="https://api.deepseek.com/v1",  # LiteLLM API 地址
        auth_type=AuthType.APIKey,  # 认证方式
        async_mode="asyncio",  # 异步执行
        concurrent_requests=64,  # 并发请求数
        max_tokens=8192,  # 可选
        temperature=0.0,  # 可选
    )

    graph_config = GraphRagConfig(
        root_dir=str(Path.cwd()),
        models={
            "default_chat_model": deepseek_model_config.model_dump(),
            "default_embedding_model": deepseek_model_config.model_dump(),
            "qwen": deepseek_model_config.model_dump(),
        },
    )

    # 最小 ExtractGraphConfig：使用你的 prompt 与实体类型约束
    graph_config.extract_graph = ExtractGraphConfig(
        prompt=str(prompt_file_path),
        entity_types=["人","组织","地点","事物","事件","属性","状态","行为","关系","数量"],
        max_gleanings=3,
        strategy=None,
    )

    # 默认 embed_graph / umap / snapshots 可以保持项目默认值（GraphRagConfig init 会有默认值）
    return graph_config


# =====================================================================
# 主流程：write text_units -> run extract_graph -> run finalize_graph -> dump parquet
# =====================================================================
async def run_full_pipeline(chunk_path:str,fact_path: str, prompt_path: str,output_dir: str):
    # load input and config
    out_dir = Path(output_dir)
    extract_entities_path = out_dir / "raw_entities.parquet"
    extract_relationships_path = out_dir / "raw_relationships.parquet"
    final_entities_file = out_dir / "final_entities.parquet"
    final_relationships_file = out_dir / "final_relationships.parquet"


    text_units = load_text_units_from_jsonl(chunk_path,fact_path)
    text_units["doc_index"] = list(range(len(text_units)))
    graph_config = build_graph_config(prompt_path)

    # prepare context (与你原来可执行的 PipelineRunContext 签名一致)
    input_storage = MinimalPipelineStorage()
    output_storage = MinimalPipelineStorage()
    previous_storage = MinimalPipelineStorage()

    cache = MinimalPipelineCache()
    callbacks = MinimalCallbacks()
    stats = PipelineRunStats()
    state = PipelineState()

    context = PipelineRunContext(
        stats=stats,
        input_storage=input_storage,
        output_storage=output_storage,
        previous_storage=previous_storage,
        cache=cache,
        callbacks=callbacks,
        state=state,
    )

    # 1) 把 text_units 写入 context.output_storage（非常关键）
    print("[1/4] Writing text_units -> output_storage")
    clean_text_units = text_units.reset_index(drop=True)
    await write_table_to_storage(clean_text_units, "text_units", context.output_storage)



    # 2) 调用 extract_graph workflow：签名为 run_workflow(config, context)
    print("[2/4] Running extract_graph workflow (LLM extraction + summarization)...")
    extract_result: WorkflowFunctionOutput = await run_extract_workflow(graph_config, context)
    extract_entities_df = await load_table_from_storage("entities", context.output_storage)
    extract_relationships_df = await load_table_from_storage("relationships", context.output_storage)
    # 保存成单独文件用于对比
    extract_entities_df.to_parquet(str(extract_entities_path), index=False)
    extract_relationships_df.to_parquet(str(extract_relationships_path), index=False)

    print(f"Raw entities saved to: {extract_entities_path}")
    print(f"Raw relationships saved to: {extract_relationships_path}")


    # 注意：extract_graph 会把 entities.parquet / relationships.parquet 写到 context.output_storage
    # 这里不做手工拷贝 storage.store（不要修改 storage 对象），因为 finalize_graph 会从 context.output_storage 读取 parquet 文件

    # 3) 可选：列出当前 output_storage keys（调试用）
    try:
        keys = context.output_storage.keys()
        print(f"[debug] output_storage keys after extract: {keys}")
    except Exception:
        print("[debug] cannot list storage keys (storage may not expose keys())")

    # 4) 调用 finalize_graph workflow（会读取 output_storage 的 entities/relationships）
    print("[3/4] Running finalize_graph workflow (dedup/merge/embed/layout)...")
    finalize_result: WorkflowFunctionOutput = await run_finalize_workflow(graph_config, context)

    # finalize_graph 会把规范化后的 entities/relationships 写回到 context.output_storage (覆盖或替换)
    # 现在从 storage 中加载最终表并保存为本地 parquet 文件
    print("[4/4] Loading finalized tables from storage and writing to filesystem")
    final_entities_df = await load_table_from_storage("entities", context.output_storage)
    final_relationships_df = await load_table_from_storage("relationships", context.output_storage)


    # 保存为本地文件
    final_entities_df.to_parquet(final_entities_file, index=False)
    final_relationships_df.to_parquet(final_relationships_file, index=False)

    print("Pipeline complete.")
    print(f"Final entities saved to: {final_entities_file}")
    print(f"Final relationships saved to: {final_relationships_file}")
    return final_entities_df, final_relationships_df


if __name__ == "__main__":
    # 运行主流程
    asyncio.run(run_full_pipeline(chunk_path=r'D:\M_GraphRAG\my_rag\data\cache\[OCR]_201不锈钢带断裂失效分析_朱延闯_20260312_1849\chunk_output.jsonl',
                                  fact_path=r'D:\M_GraphRAG\my_rag\data\cache\[OCR]_201不锈钢带断裂失效分析_朱延闯_20260312_1849\chunk_output.jsonl',
                                  prompt_path=r'D:\M_GraphRAG\my_rag\prompts\extract_graph_prompt.txt',
                                  output_dir=r'D:\M_GraphRAG\my_rag\data\cache_test'))
