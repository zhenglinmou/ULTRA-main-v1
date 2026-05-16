import torch
from torch import nn

from . import tasks, layers
from ultra.base_nbfnet import BaseNBFNet


class Ultra(nn.Module):

    def __init__(self, rel_model_cfg, entity_model_cfg):
        # kept that because super Ultra sounds cool
        super(Ultra, self).__init__()

        # adding a bit more flexibility to initializing proper rel/ent classes from the configs
        self.relation_model = globals()[rel_model_cfg.pop('class')](**rel_model_cfg)
        self.entity_model = globals()[entity_model_cfg.pop('class')](**entity_model_cfg)

    def forward(self, data, batch):
        query_rels = batch[:, 0, 2]

        # =========================================================================
        # [0-Shot 拓扑复杂度五维探针 (5-Dimensional Topological Probe)]
        if not hasattr(data, 'complexity_analyzed'):
            try:
                import networkx as nx
                import networkx.algorithms.community as nx_comm
                from scipy.stats import entropy
                import numpy as np
                import time

                print("\n" + "=" * 80)
                print("[系统日志] 正在进行 0-Shot 图谱拓扑复杂度诊断 (严谨物理指标分析)...")
                start_t = time.time()

                # 基础数据提取
                edge_index = data.edge_index.cpu().numpy()
                edge_type = data.edge_type.cpu().numpy()
                num_edges = edge_type.shape[0]
                num_nodes = data.num_nodes
                num_relations = data.num_relations

                # 【指标 1】归一化关系熵 (H_norm)
                relation_counts = np.bincount(edge_type, minlength=num_relations)
                valid_counts = relation_counts[relation_counts > 0]
                p_r = valid_counts / num_edges
                rel_entropy = entropy(p_r)
                norm_entropy = rel_entropy / np.log(len(valid_counts)) if len(valid_counts) > 1 else 0.0

                # 【指标 2】关系图模块度 (Q)
                rel_edge_index = data.relation_graph.edge_index.cpu().numpy()
                G_rel = nx.Graph()
                G_rel.add_edges_from(zip(rel_edge_index[0], rel_edge_index[1]))
                G_rel.remove_edges_from(nx.selfloop_edges(G_rel))
                if G_rel.number_of_edges() > 0:
                    communities = nx_comm.louvain_communities(G_rel, seed=42)
                    modularity = nx_comm.modularity(G_rel, communities)
                else:
                    modularity = 0.0

                # 【指标 3】实体图平均节点度 (<k>)
                avg_degree = num_edges / num_nodes if num_nodes > 0 else 0.0

                # 【指标 4】节点度数基尼系数 (Gini)
                # 快速计算 Gini
                node_degrees = np.bincount(edge_index[0], minlength=num_nodes)
                sorted_degrees = np.sort(node_degrees)
                index = np.arange(1, sorted_degrees.shape[0] + 1)
                n = sorted_degrees.shape[0]
                if np.sum(sorted_degrees) == 0:
                    gini_coeff = 0.0
                else:
                    gini_coeff = ((np.sum((2 * index - n - 1) * sorted_degrees)) / (n * np.sum(sorted_degrees)))

                # 【指标 5】关系多重度 / 边-关系比 (rho_R)
                actual_rel_types = len(valid_counts)
                rho_R = num_edges / actual_rel_types if actual_rel_types > 0 else 0.0

                print(f"  [-] 图谱基础规模: {num_nodes} 节点, {num_edges} 条边, {actual_rel_types} 种关系")
                print("-" * 60)
                print(f"  [1] 归一化关系熵 (H_norm)    : {norm_entropy:.4f}  (>0.75 意味着长尾噪声严重)")
                print(
                    f"  [2] 关系图模块度 (Q)         : {modularity:.4f}  (>0.3 意味着关系处于正交孤岛，必定发生维度塌陷)")
                print(f"  [3] 平均节点度数 (<k>)       : {avg_degree:.4f}  (<3.0 意味着节点极度脆弱，无法抵抗全局噪声)")
                print(
                    f"  [4] 节点度数基尼系数 (Gini): {gini_coeff:.4f}  (>0.6 意味着贫富极其分化，全局一刀切必定抹杀穷人节点)")
                print(f"  [5] 关系多重度/密度 (rho_R)  : {rho_R:.4f}  (反映关系叠加拥挤度，越低则越发散)")
                print("-" * 60)

                # 综合研判 Phase 1 的存活概率
                if modularity >= 0.35 and avg_degree < 3.0:
                    print("  >>> 🔴 [致命预警 - WK-100 特型] 孤岛且脆弱！Phase 1 将发生维度塌陷，且摧毁节点特征。")
                elif gini_coeff >= 0.55 and avg_degree > 10.0:
                    print(
                        "  >>> 🔴 [致命预警 - YAGO 特型] 极端极化且过平滑！宏观指令被超级关系绑架，全局偏置将导致特征丧失区分度。")
                elif norm_entropy > 0.8 and rho_R > 10.0 and avg_degree > 3.0:
                    print("  >>> 🟢 [安全通过 - FB15k 特型] 虽然熵高，但关系高度拥挤且节点抗干扰极强！Phase 1 完美运行。")
                elif avg_degree < 10.0 and gini_coeff < 0.55 and modularity < 0.35:
                    print("  >>> 🟢 [安全通过 - 常规稀疏图] 指标温和，Phase 1 的全局兜底将发挥完美的救援作用。")
                else:
                    print("  >>> 🟡 [未知区域] 处于边界地带，具体需观察 Phase 1 效果。")
                print(f"[诊断完成 - 耗时: {time.time() - start_t:.3f}s]")
                print("=" * 80 + "\n")

                data.complexity_analyzed = True
            except Exception as e:
                print(f"\n[探针警告] 复杂度计算失败: {e}\n")
                data.complexity_analyzed = True
        # =========================================================================

        # ================= Phase 1 原始推导逻辑 =================
        relation_representations = self.relation_model(data.relation_graph, query=query_rels)

        # 彻底退回 Phase 1 的 Mean Pooling
        domain_prompt = relation_representations.mean(dim=1, keepdim=True)

        score = self.entity_model(data, relation_representations, batch, domain_prompt=domain_prompt)

        return score

# NBFNet to work on the graph of relations with 4 fundamental interactions
# Doesn't have the final projection MLP from hidden dim -> 1, returns all node representations
# of shape [bs, num_rel, hidden]
class RelNBFNet(BaseNBFNet):

    def __init__(self, input_dim, hidden_dims, num_relation=4, **kwargs):
        super().__init__(input_dim, hidden_dims, num_relation, **kwargs)

        self.layers = nn.ModuleList()
        for i in range(len(self.dims) - 1):
            self.layers.append(
                layers.GeneralizedRelationalConv(
                    self.dims[i], self.dims[i + 1], num_relation,
                    self.dims[0], self.message_func, self.aggregate_func, self.layer_norm,
                    self.activation, dependent=False)
            )

        if self.concat_hidden:
            feature_dim = sum(hidden_dims) + input_dim
            self.mlp = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, input_dim)
            )

    def bellmanford(self, data, h_index, separate_grad=False):
        batch_size = len(h_index)

        # initialize initial nodes (relations of interest in the batcj) with all ones
        query = torch.ones(h_index.shape[0], self.dims[0], device=h_index.device, dtype=torch.float)
        index = h_index.unsqueeze(-1).expand_as(query)

        # initial (boundary) condition - initialize all node states as zeros
        boundary = torch.zeros(batch_size, data.num_nodes, self.dims[0], device=h_index.device)
        # boundary = torch.zeros(data.num_nodes, *query.shape, device=h_index.device)
        # Indicator function: by the scatter operation we put ones as init features of source (index) nodes
        boundary.scatter_add_(1, index.unsqueeze(1), query.unsqueeze(1))
        size = (data.num_nodes, data.num_nodes)
        edge_weight = torch.ones(data.num_edges, device=h_index.device)

        hiddens = []
        edge_weights = []
        layer_input = boundary

        for layer in self.layers:
            # Bellman-Ford iteration, we send the original boundary condition in addition to the updated node states
            hidden = layer(layer_input, query, boundary, data.edge_index, data.edge_type, size, edge_weight)
            if self.short_cut and hidden.shape == layer_input.shape:
                # residual connection here
                hidden = hidden + layer_input
            hiddens.append(hidden)
            edge_weights.append(edge_weight)
            layer_input = hidden

        # original query (relation type) embeddings
        node_query = query.unsqueeze(1).expand(-1, data.num_nodes, -1)  # (batch_size, num_nodes, input_dim)
        if self.concat_hidden:
            output = torch.cat(hiddens + [node_query], dim=-1)
            output = self.mlp(output)
        else:
            output = hiddens[-1]

        return {
            "node_feature": output,
            "edge_weights": edge_weights,
        }

    def forward(self, rel_graph, query):

        # message passing and updated node representations (that are in fact relations)
        output = self.bellmanford(rel_graph, h_index=query)["node_feature"]  # (batch_size, num_nodes, hidden_dim）

        return output


class EntityNBFNet(BaseNBFNet):

    def __init__(self, input_dim, hidden_dims, num_relation=1, **kwargs):

        # dummy num_relation = 1 as we won't use it in the NBFNet layer
        super().__init__(input_dim, hidden_dims, num_relation, **kwargs)

        self.layers = nn.ModuleList()
        for i in range(len(self.dims) - 1):
            self.layers.append(
                layers.GeneralizedRelationalConv(
                    self.dims[i], self.dims[i + 1], num_relation,
                    self.dims[0], self.message_func, self.aggregate_func, self.layer_norm,
                    self.activation, dependent=False, project_relations=True)
            )

        feature_dim = (sum(hidden_dims) if self.concat_hidden else hidden_dims[-1]) + input_dim
        self.mlp = nn.Sequential()
        mlp = []
        for i in range(self.num_mlp_layers - 1):
            mlp.append(nn.Linear(feature_dim, feature_dim))
            mlp.append(nn.ReLU())
        mlp.append(nn.Linear(feature_dim, 1))
        self.mlp = nn.Sequential(*mlp)



    def bellmanford(self, data, h_index, r_index, separate_grad=False, domain_prompt=None):

        # ========== Phase 2: 接收 domain_prompt ==========
        # =================================================



        batch_size = len(r_index)

        # initialize queries (relation types of the given triples)
        query = self.query[torch.arange(batch_size, device=r_index.device), r_index]
        index = h_index.unsqueeze(-1).expand_as(query)

        # initial (boundary) condition - initialize all node states as zeros
        boundary = torch.zeros(batch_size, data.num_nodes, self.dims[0], device=h_index.device)
        # by the scatter operation we put query (relation) embeddings as init features of source (index) nodes
        boundary.scatter_add_(1, index.unsqueeze(1), query.unsqueeze(1))

        size = (data.num_nodes, data.num_nodes)
        edge_weight = torch.ones(data.num_edges, device=h_index.device)

        hiddens = []
        edge_weights = []
        layer_input = boundary



        for i, layer in enumerate(self.layers):

            # ========== Phase 2: 使用 enumerate 获取层索引 i ==========
            # ==========================================================



            # for visualization
            if separate_grad:
                edge_weight = edge_weight.clone().requires_grad_()

            # Bellman-Ford iteration, we send the original boundary condition in addition to the updated node states
            hidden = layer(layer_input, query, boundary, data.edge_index, data.edge_type, size, edge_weight)



            # ========== Phase 2: 逐层特征域调制 (Domain Prompt Injection) ==========
            # 如果传入了 domain_prompt，则对当前层的输出进行 FiLM 空间映射
            if domain_prompt is not None:
                hidden = self.film_layers[i](hidden, domain_prompt)
            # =========================================================================



            if self.short_cut and hidden.shape == layer_input.shape:
                # residual connection here
                hidden = hidden + layer_input
            hiddens.append(hidden)
            edge_weights.append(edge_weight)
            layer_input = hidden

        # original query (relation type) embeddings
        node_query = query.unsqueeze(1).expand(-1, data.num_nodes, -1)  # (batch_size, num_nodes, input_dim)
        if self.concat_hidden:
            output = torch.cat(hiddens + [node_query], dim=-1)
        else:
            output = torch.cat([hiddens[-1], node_query], dim=-1)

        return {
            "node_feature": output,
            "edge_weights": edge_weights,
        }



    def forward(self, data, relation_representations, batch, domain_prompt=None):

        # ========== Phase 2: 接收 domain_prompt ==========
        # =================================================



        h_index, t_index, r_index = batch.unbind(-1)

        # initial query representations are those from the relation graph
        self.query = relation_representations

        # initialize relations in each NBFNet layer (with uinque projection internally)
        for layer in self.layers:
            layer.relation = relation_representations

        if self.training:
            # Edge dropout in the training mode
            # here we want to remove immediate edges (head, relation, tail) from the edge_index and edge_types
            # to make NBFNet iteration learn non-trivial paths
            data = self.remove_easy_edges(data, h_index, t_index, r_index)

        shape = h_index.shape
        # turn all triples in a batch into a tail prediction mode
        h_index, t_index, r_index = self.negative_sample_to_tail(h_index, t_index, r_index,
                                                                 num_direct_rel=data.num_relations // 2)
        assert (h_index[:, [0]] == h_index).all()
        assert (r_index[:, [0]] == r_index).all()

        # message passing and updated node representations



        output = self.bellmanford(data, h_index[:, 0], r_index[:, 0],
                                  domain_prompt=domain_prompt)  # (num_nodes, batch_size, feature_dim）

        # ========== Phase 2: 传递给 bellmanford ==========
        # =================================================



        feature = output["node_feature"]
        index = t_index.unsqueeze(-1).expand(-1, -1, feature.shape[-1])
        # extract representations of tail entities from the updated node states
        feature = feature.gather(1, index)  # (batch_size, num_negative + 1, feature_dim)

        # probability logit for each tail node in the batch
        # (batch_size, num_negative + 1, dim) -> (batch_size, num_negative + 1)
        score = self.mlp(feature).squeeze(-1)
        return score.view(shape)


class QueryNBFNet(EntityNBFNet):
    """
    The entity-level reasoner for UltraQuery-like complex query answering pipelines
    Almost the same as EntityNBFNet except that
    (1) we already get the initial node features at the forward pass time
    and don't have to read the triples batch
    (2) we get `query` from the outer loop
    (3) we return a distribution over all nodes (assuming t_index = all nodes)
    """



    def bellmanford(self, data, node_features, query, separate_grad=False, domain_prompt=None):

        # ========== Phase 2: 接收 domain_prompt ==========
        # =================================================



        size = (data.num_nodes, data.num_nodes)
        edge_weight = torch.ones(data.num_edges, device=query.device)

        hiddens = []
        edge_weights = []
        layer_input = node_features



        for i, layer in enumerate(self.layers):

            # ========== Phase 2: 使用 enumerate 获取层索引 i ==========
            # ==========================================================



            # for visualization
            if separate_grad:
                edge_weight = edge_weight.clone().requires_grad_()

            # Bellman-Ford iteration, we send the original boundary condition in addition to the updated node states
            hidden = layer(layer_input, query, node_features, data.edge_index, data.edge_type, size, edge_weight)



            # ========== Phase 2: 逐层特征域调制 (Domain Prompt Injection) ==========
            if domain_prompt is not None:
                hidden = self.film_layers[i](hidden, domain_prompt)
            # =========================================================================



            if self.short_cut and hidden.shape == layer_input.shape:
                # residual connection here
                hidden = hidden + layer_input
            hiddens.append(hidden)
            edge_weights.append(edge_weight)
            layer_input = hidden

        # original query (relation type) embeddings
        node_query = query.unsqueeze(1).expand(-1, data.num_nodes, -1)  # (batch_size, num_nodes, input_dim)
        if self.concat_hidden:
            output = torch.cat(hiddens + [node_query], dim=-1)
        else:
            output = torch.cat([hiddens[-1], node_query], dim=-1)

        return {
            "node_feature": output,
            "edge_weights": edge_weights,
        }



    def forward(self, data, node_features, relation_representations, query, domain_prompt=None):

        # ========== Phase 2: 接收 domain_prompt ==========
        # =================================================



        # initialize relations in each NBFNet layer (with uinque projection internally)
        for layer in self.layers:
            layer.relation = relation_representations

        # we already did traversal_dropout in the outer loop of UltraQuery
        # if self.training:
        #     # Edge dropout in the training mode
        #     # here we want to remove immediate edges (head, relation, tail) from the edge_index and edge_types
        #     # to make NBFNet iteration learn non-trivial paths
        #     data = self.remove_easy_edges(data, h_index, t_index, r_index)

        # node features arrive in shape (bs, num_nodes, dim)
        # NBFNet needs batch size on the first place



        output = self.bellmanford(data, node_features, query,
                                  domain_prompt=domain_prompt)  # (num_nodes, batch_size, feature_dim）

        # ========== Phase 2: 传递给 bellmanford ==========
        # =================================================



        score = self.mlp(output["node_feature"]).squeeze(-1)  # (bs, num_nodes)
        return score