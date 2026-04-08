import pandas as pd
import numpy as np
import os
import re
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from collections import Counter


def process_relationships_for_kge(
        input_parquet=r"D:\M_GraphRAG\my_rag\cache\final_sum_relationships.parquet",
        output_parquet=r"D:\M_GraphRAG\my_rag\cache\final_kge_relationships.parquet",
        output_dir=r"D:\M_GraphRAG\my_rag\cache\kge_data",
        similarity_threshold=0.95,  # 提高阈值，中文语义有时比较微妙
        min_cluster_size=1
):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"1. 读取数据: {input_parquet}")
    df = pd.read_parquet(input_parquet)

    # --- 修改点 A: 默认填充改为中文 ---
    # 确保关系列是字符串，处理可能的缺失值，默认为"相关"
    df['relationships'] = df['relationships'].fillna('相关').astype(str)

    # ---------------------------------------------------------
    # 阶段一：语义聚类 (解决同义词泛滥问题)
    # ---------------------------------------------------------

    # 提取唯一关系词
    unique_rels = df['relationships'].unique().tolist()
    print(f"   原始关系词去重后数量: {len(unique_rels)}")

    print("2. 加载中文 Embedding 模型 (BAAI/bge-small-zh-v1.5)...")

    # --- 修改点 B: 替换为中文专用模型 ---
    # BAAI/bge-small-zh-v1.5 是目前效果很好的中文轻量模型
    try:
        model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
    except Exception as e:
        print(f"   模型加载失败，尝试使用备用模型 text2vec-base-chinese: {e}")
        model = SentenceTransformer('shibing624/text2vec-base-chinese')

    print("3. 计算关系词向量并聚类...")
    # 添加指令前缀 (BGE模型推荐做法，虽然对短语聚类影响不大，但加上更好)
    instruction = "为这个关系词生成语义向量："
    unique_rels_with_instruct = [instruction + r for r in unique_rels]

    embeddings = model.encode(unique_rels_with_instruct, batch_size=128, show_progress_bar=True,
                              normalize_embeddings=True)

    # 使用层次聚类
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1 - similarity_threshold,
        metric='euclidean',
        linkage='average'
    )
    cluster_labels = clustering.fit_predict(embeddings)

    # ---------------------------------------------------------
    # 阶段二：关系归一化 (Canonicalization)
    # ---------------------------------------------------------

    print("4. 生成关系映射表...")
    global_counts = Counter(df['relationships'])

    cluster_to_words = {}
    for word, label in zip(unique_rels, cluster_labels):
        if label not in cluster_to_words:
            cluster_to_words[label] = []
        cluster_to_words[label].append(word)

    vocab_map = {}
    print("   部分聚类结果预览:")
    preview_count = 0

    for label, words in cluster_to_words.items():
        # 选择出现频率最高的词作为代表
        canonical_word = max(words, key=lambda w: global_counts[w])

        # --- 修改点 C: 中文长度判断与默认值修正 ---
        # 中文不按空格分词，直接判断字符串长度。如果关系词超过8个字，通常是抽取出的废话
        if len(canonical_word) > 8:
            canonical_word = "相关"

        # 强制修正：如果聚类出的词包含非中文字符（可选，根据需要开启）
        # if not re.match(r'^[\u4e00-\u9fa5]+$', canonical_word):
        #     canonical_word = "相关"

        for w in words:
            vocab_map[w] = canonical_word

        if len(words) > 1 and preview_count < 5:
            print(f"   Cluster {label}: {words} -> 映射为: '{canonical_word}'")
            preview_count += 1

    # 应用映射
    df['original_relationship'] = df['relationships']
    df['relationships'] = df['relationships'].map(vocab_map)

    # 再次清洗：去除空字符串或None
    df['relationships'] = df['relationships'].replace('', '相关').fillna('相关')

    final_rel_count = df['relationships'].nunique()
    print(f"   归一化完成。关系种类从 {len(unique_rels)} 降低到 {final_rel_count}。")

    # ---------------------------------------------------------
    # 阶段三：生成 KGE 训练所需文件 (ID 映射)
    # ---------------------------------------------------------
    print("5. 生成 ID 映射文件 (entity2id, relation2id)...")

    # A. 生成 relation2id
    sorted_rels = sorted(df['relationships'].unique().tolist())
    rel2id = {rel: idx for idx, rel in enumerate(sorted_rels)}

    with open(os.path.join(output_dir, 'relation2id.txt'), 'w', encoding='utf-8') as f:
        # 第一行通常写数量（SelectE/OpenKE 某些格式需要，不需要可删去）
        f.write(f"{len(rel2id)}\n")
        for rel, idx in rel2id.items():
            f.write(f"{rel}\t{idx}\n")

    # B. 生成 entity2id
    # 收集所有出现过的 source 和 target
    all_entities = set(df['source']).union(set(df['target']))
    sorted_ents = sorted(list(all_entities))
    ent2id = {ent: idx for idx, ent in enumerate(sorted_ents)}

    with open(os.path.join(output_dir, 'entity2id.txt'), 'w', encoding='utf-8') as f:
        f.write(f"{len(ent2id)}\n")
        for ent, idx in ent2id.items():
            f.write(f"{ent}\t{idx}\n")

    # ---------------------------------------------------------
    # 阶段四：生成 Train 文件 (索引三元组)
    # ---------------------------------------------------------
    print("6. 生成索引三元组 train.txt (head_id, tail_id, rel_id)...")

    # 先在 DataFrame 中映射好 ID
    df['source_id'] = df['source'].map(ent2id)
    df['target_id'] = df['target'].map(ent2id)
    df['rel_id'] = df['relationships'].map(rel2id)

    # 检查是否有 NaN (映射失败的情况)
    if df[['source_id', 'target_id', 'rel_id']].isnull().any().any():
        print("警告：存在无法映射 ID 的实体或关系，将丢弃这些行。")
        df = df.dropna(subset=['source_id', 'target_id', 'rel_id'])
        # 转换回整数类型
        df['source_id'] = df['source_id'].astype(int)
        df['target_id'] = df['target_id'].astype(int)
        df['rel_id'] = df['rel_id'].astype(int)

    # --- 修改点 D: 写入 ID 三元组 ---
    # 格式通常为: head_id  tail_id  relation_id
    # OpenKE/SelectE 常用格式：第一行是总数，后面是 h t r
    train_file_path = os.path.join(output_dir, 'train.txt')

    # 提取需要的列
    triples_df = df[['source_id', 'target_id', 'rel_id']]

    with open(train_file_path, 'w', encoding='utf-8') as f:
        # 写入总三元组数量
        f.write(f"{len(triples_df)}\n")
        # 批量写入，以制表符分隔
        # 格式: source_id \t target_id \t rel_id
        triples_df.to_csv(f, sep='\t', index=False, header=False)


    # ---------------------------------------------------------
    # 阶段五：保存最终 Parquet
    # ---------------------------------------------------------
    df.to_parquet(output_parquet)
    print(f"7. 结果已保存:\n   - 训练数据目录: {output_dir}\n   - 完整图数据: {output_parquet}")


# --- 运行配置 ---
if __name__ == "__main__":
    process_relationships_for_kge(
        input_parquet=r"D:\M_GraphRAG\my_rag\cache\final_sum_relationships.parquet",  # 请确保此路径正确
        output_parquet=r"D:\M_GraphRAG\my_rag\cache\final_kge_relationships.parquet",
        output_dir=r"D:\M_GraphRAG\my_rag\cache\kge_data",
        similarity_threshold=0.95
    )