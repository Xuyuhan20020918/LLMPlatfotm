# models.py
import asyncio
import os
import shutil
from pathlib import Path

# 导入你现有的核心组件
from my_component.chunk import TextChunk
from my_component.extract_fact import ExtractFact
from my_component.finalize_graph import run_full_pipeline
from my_component.sum_relationships import process_relationships_pipeline, add_tuple_id_column
from my_component.norm_relationships import process_relationships_for_kge
from my_component.visualize_knowledge_graph import visualize_parquet_to_html

BASE_DIR = Path(__file__).resolve().parent
PROMPT_FILE = BASE_DIR / "prompts" / "extract_graph_prompt.txt"

# 【修改1】增加 progress_cb 参数
def run_actual_extraction(file_path: str, output_dir: str, config: dict, progress_cb=None) -> bool:
    """
    同步包装器，供 Flask 后端直接调用。
    """
    return asyncio.run(_async_pipeline(file_path, output_dir, config, progress_cb))

# 【修改2】增加 progress_cb 参数并封装状态更新方法
async def _async_pipeline(file_path: str, output_dir: str, config: dict, progress_cb=None) -> bool:
    file_path = Path(file_path)
    output_dir = Path(output_dir)
    file_name = file_path.stem

    # 定义一个内置的进度上报函数
    def report_step(step: int, message: str):
        print(f"[{step}/6] {message}")
        if progress_cb:
            progress_cb(step, 6, message)

    print(f"========== 启动核心抽取引擎: {file_name} ==========")

    try:
        chunk_size = int(config.get('chunkSize', 600))
        overlap = int(config.get('overlap', 100))
        sim_threshold = float(config.get('similarity', 0.95))

        chunk_output = output_dir / "chunk_output.jsonl"
        fact_output = output_dir / "fact_output.jsonl"
        final_ent_tmp = output_dir / "final_entities.parquet"
        final_rel_tmp = output_dir / "final_relationships.parquet"
        sum_rel_output = output_dir / "sum_relationships.parquet"
        final_parquet = output_dir / "final_kge_relationships.parquet"
        tuple_parquet = output_dir / "tuple.parquet"
        kge_data_dir = output_dir / "kge_data"
        html_output = output_dir / "knowledge_graph.html"

        # 【修改3】替换原有的 print，使用 report_step
        report_step(1, "执行文本清洗与切片...")
        chunker = TextChunk(text_url=[str(file_path)], chunk_size=chunk_size, overlap=overlap)
        chunker.main(save_path=str(chunk_output))

        report_step(2, "执行事实抽取 (LLM)...")
        extractor = ExtractFact()
        await extractor.main(str(chunk_output), save_path=str(fact_output))

        report_step(3, "构建图谱（本过程时间较长，请耐心等待）...")
        final_entities_df, final_relationships_df = await run_full_pipeline(
            str(chunk_output),
            str(fact_output),
            str(PROMPT_FILE),
            str(output_dir) # 之前修复的参数
        )
        final_entities_df.to_parquet(str(final_ent_tmp), index=False)
        final_relationships_df.to_parquet(str(final_rel_tmp), index=False)

        report_step(4, "关系谓语总结与归一化 (LLM + RAG)...")
        await process_relationships_pipeline(
            str(final_rel_tmp),
            str(fact_output),
            str(sum_rel_output)
        )

        report_step(5, f"语义聚类与 KGE 转换 (阈值: {sim_threshold})...")
        process_relationships_for_kge(
            input_parquet=str(sum_rel_output),
            output_parquet=str(final_parquet),
            output_dir=str(kge_data_dir),
            similarity_threshold=sim_threshold
        )
        add_tuple_id_column(str(final_ent_tmp), str(final_parquet), str(tuple_parquet))

        report_step(6, "生成图谱可视化界面...")
        visualize_parquet_to_html(str(tuple_parquet), str(html_output))

        shutil.copy(str(chunk_output), str(output_dir / "chunks.json"))
        shutil.copy(str(tuple_parquet), str(output_dir / "nodes.parquet"))

        print(f"========== {file_name} 抽取引擎执行完毕 ==========")
        return True

    except Exception as e:
        print(f"❌ 抽取失败 [{file_name}]: {str(e)}")
        import traceback
        traceback.print_exc()
        return False