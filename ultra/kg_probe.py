import numpy as np
import networkx as nx
from collections import Counter
import time
import argparse
import os


def calculate_gini(array):
    """严谨计算基尼系数 (Gini Coefficient)"""
    array = np.array(array, dtype=np.float64)
    if np.amin(array) < 0:
        array -= np.amin(array)  # 防止负度数异常
    array = np.sort(array)
    index = np.arange(1, array.shape[0] + 1)
    n = array.shape[0]
    return ((np.sum((2 * index - n - 1) * array)) / (n * np.sum(array)))


def analyze_kg_topology(file_path):
    print(f"================================================================================")
    print(f"[系统日志] 正在解析知识图谱文件: {file_path}")

    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return

    start_time = time.time()

    # 1. 读取图谱数据
    edges = []
    relations = []
    nodes = set()

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                h, r, t = parts[0], parts[1], parts[2]
                edges.append((h, t))
                relations.append(r)
                nodes.add(h)
                nodes.add(t)

    num_nodes = len(nodes)
    num_edges = len(edges)
    num_relations = len(set(relations))

    print(f"  [-] 图谱基础规模: {num_nodes} 节点, {num_edges} 条边, {num_relations} 种关系")
    print("-" * 60)

    if num_edges == 0:
        print("空图谱，无法分析。")
        return

    # 2. 构建 NetworkX 图 (用于拓扑分析)
    # 使用无向图计算拓扑连通性和模块度更符合信息流动的本质
    G = nx.Graph()
    G.add_edges_from(edges)

    # --- [指标 1 & 2] 节点度数分析 ---
    degrees = [d for n, d in G.degree()]
    avg_degree = np.mean(degrees)
    gini_coeff = calculate_gini(degrees)

    # --- [指标 3] 归一化关系熵 (Normalized Relational Entropy) ---
    rel_counts = list(Counter(relations).values())
    rel_probs = np.array(rel_counts) / num_edges
    entropy = -np.sum(rel_probs * np.log2(rel_probs))
    # 归一化: H / log2(|R|)，映射到 0~1 区间
    norm_entropy = entropy / np.log2(num_relations) if num_relations > 1 else 0.0

    # --- [指标 4] 关系多重度 / 密度 (Relational Multiplicity) ---
    rho_R = num_edges / num_relations

    # --- [指标 5] 关系图模块度 (Modularity Q) ---
    print("  [.] 正在进行社区发现与模块度 Q 计算 (大图谱可能需要 1-3 分钟)...")
    try:
        # 使用 Louvain 算法进行社区发现 (NetworkX >= 2.7 自带)
        communities = nx.community.louvain_communities(G)
        modularity = nx.community.modularity(G, communities)
    except Exception as e:
        print(f"  [警告] 模块度计算失败，可能是图太大或版本不兼容: {e}")
        modularity = -1.0

    # 3. 输出严谨物理指标
    print(f"  [1] 归一化关系熵 (H_norm)    : {norm_entropy:.4f}  (>0.75 意味着长尾噪声严重)")
    print(f"  [2] 关系图模块度 (Q)         : {modularity:.4f}  (>0.35 意味着关系处于正交孤岛)")
    print(f"  [3] 平均节点度数 (<k>)       : {avg_degree:.4f}  (<3.0 意味着节点极度脆弱)")
    print(f"  [4] 节点度数基尼系数 (Gini): {gini_coeff:.4f}  (>0.6 意味着贫富极其分化)")
    print(f"  [5] 关系多重度/密度 (rho_R)  : {rho_R:.4f}  (反映关系叠加拥挤度)")
    print("-" * 60)

    elapsed_time = time.time() - start_time
    print(f"[诊断完成 - 耗时: {elapsed_time:.3f}s]")
    print(f"================================================================================\n")


if __name__ == "__main__":
    # 使用 argparse 方便你在命令行传入不同的数据集路径
    parser = argparse.ArgumentParser(description="KG Topology Probe")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to the knowledge graph triplets file (e.g., train.txt)")
    args = parser.parse_args()

    analyze_kg_topology(args.data)