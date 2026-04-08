import pandas as pd
from pyvis.network import Network


def visualize_parquet_to_html(parquet_path, output_html):
    # 1. 读取 Parquet 文件
    df = pd.read_parquet(parquet_path)

    # 2. 初始化 Pyvis 网络对象
    # height/width 设置画布大小，bgcolor 设置背景颜色（参考你的黑色简约审美可调为 #222222）
    # font_color 为文字颜色
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black", directed=True)

    # 3. 遍历数据并添加节点和边
    # 假设列名分别为: source, target, relationship
    for _, row in df.iterrows():
        src = str(row['source'])
        dst = str(row['target'])
        rel = str(row['relationship'])

        # 添加节点（Pyvis 会自动去重）
        net.add_node(src, label=src, title=src)
        net.add_node(dst, label=dst, title=dst)

        # 添加边，label 显示在连线上，title 是鼠标悬停时显示的文字
        net.add_edge(src, dst, label=rel, title=rel)

    # 4. 配置物理引擎（让节点自动散开，不重叠）
    # 你可以开启设置面板来手动调节最满意效果：net.show_buttons(filter_=['physics'])
    net.set_options("""
    var options = {
      "physics": {
        "forceAtlas2Based": {
          "gravitationalConstant": -50,
          "centralGravity": 0.01,
          "springLength": 100,
          "springConstant": 0.08
        },
        "maxVelocity": 50,
        "solver": "forceAtlas2Based",
        "timestep": 0.35,
        "stabilization": { "iterations": 150 }
      }
    }
    """)

    # 5. 生成 HTML 并自动在浏览器打开
    net.save_graph(output_html)
    print(f"✅ 可视化图谱已生成: {output_html}")


if __name__ == "__main__":
    # 使用你上传的文件名
    visualize_parquet_to_html(r"D:\M_GraphRAG\my_rag\data\cache\[OCR]_201不锈钢带断裂失效分析_朱延闯_20260312_1849\tuple.parquet", "knowledge_graph_new.html")