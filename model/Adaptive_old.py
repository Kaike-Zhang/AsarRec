import torch
import torch.nn as nn
from model.Transformer_Block.position_emb import PositionEmb
from model.Transformer_Block.transformer_block import TransformerBlock
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class AdaptiveSSL(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.transformer_layers = nn.ModuleList([TransformerBlock(config["hidden_units"], config["heads"], config["ffd_hidden"], config["dropout_rate"])
                                          for _ in range(config.get("block_num", 1))])

        self.position_ecd = PositionEmb(config["hidden_units"], config.get("max_len", 50) + self.config["candidate_num"])

        self.linear_layers_1 = nn.ModuleList([nn.Linear(config["hidden_units"], config["hidden_units"]) for _ in range(2)])
        self.linear_layers_2 = nn.ModuleList([nn.Linear(config["hidden_units"], config["hidden_units"]) for _ in range(2)])
        
        # self.ffn = nn.Linear(config.get("max_interactions", 50) + self.config["candidate_num"] + 1, config.get("max_interactions", 50) + self.config["candidate_num"] + 1)

        self._init_layers()

    def _init_layers(self):
        for layer in self.linear_layers_1:
            nn.init.xavier_uniform_(layer.weight)
        for layer in self.linear_layers_2:
            nn.init.xavier_uniform_(layer.weight)
        # nn.init.xavier_uniform_(self.ffn.weight)

    def forward(self, seq, mask, hard=False):
        seq = seq + self.position_ecd(seq)
        mask = mask.unsqueeze(-1).expand_as(seq).to(seq.device)

        for layer in self.transformer_layers:
            seq *= mask
            seq = layer(seq)

        Q_1 = F.relu(self.linear_layers_1[0](seq))
        K_1 = F.relu(self.linear_layers_1[1](seq))
        # A_1 = F.relu(self.ffn(Q_1 @ K_1.transpose(-1, -2)))
        A_1 = Q_1 @ K_1.transpose(-1, -2)

        Q_2 = F.relu(self.linear_layers_2[0](seq))
        K_2 = F.relu(self.linear_layers_2[1](seq))
        # A_2 = F.relu(self.ffn(Q_2 @ K_2.transpose(-1, -2)))
        A_2 = Q_2 @ K_2.transpose(-1, -2)

        eps = 1e-6
        log_A_1 = (A_1 + eps).log()
        log_A_2 = (A_2 + eps).log()

        M_1 = self.sinkhorn(log_A_1, hard=hard)
        M_2 = self.sinkhorn(log_A_2, hard=hard)

        return M_1, M_2
    
    # def forward(self, seq, mask, hard=False):    
    #     seq = seq + self.position_ecd(seq) # B x N x D
    #     mask = mask.unsqueeze(-1).expand_as(seq).to(seq.device)
    #     for layer in self.transformer_layers:
    #         seq *= mask
    #         seq = layer(seq)
    #     # 通过 self Attention 计算得分矩阵 A
    #     Q_1 = F.relu(self.linear_layers_1[0](seq))
    #     K_1 = F.relu(self.linear_layers_1[1](seq))

    #     A_1 = F.relu(self.ffn(Q_1 @ K_1.transpose(-1, -2)))  # B x N x N 得分矩阵
    #     row_prob_1 = F.softmax(A_1, dim=-1)
    #     col_prob_1 = F.softmax(A_1, dim=-2)

    #     # 将得分矩阵转化为双随机矩阵
    #     A_1 = (row_prob_1 + col_prob_1) / 2  # B x N x N 双随机矩阵

    #     # 通过 self Attention 计算得分矩阵 A
    #     Q_2 = F.relu(self.linear_layers_2[0](seq))
    #     K_2 = F.relu(self.linear_layers_2[1](seq))

    #     A_2 = F.relu(self.ffn(Q_2 @ K_2.transpose(-1, -2)))  # B x N x N 得分矩阵
    #     row_prob_2 = F.softmax(A_2, dim=-1)
    #     col_prob_2 = F.softmax(A_2, dim=-2)

    #     # 将得分矩阵转化为双随机矩阵
    #     A_2 = (row_prob_2 + col_prob_2) / 2  # B x N x N 双随机矩阵

    #     # 使用 Gumbel-Softmax 进行采样
    #     temperature = self.config.get('temperature', 0.05)
    #     M_1 = F.gumbel_softmax(A_1, tau=temperature, hard=hard)  # B x N x N 采样矩阵
    #     M_2 = F.gumbel_softmax(A_2, tau=temperature, hard=hard)  # B x N x N 采样矩阵

    #     return M_1, M_2
    
    def sinkhorn(self, log_alpha, n_iters=10, hard=False):
        """
        log_alpha: [B, N, N]
        hard: 是否需要将 soft matrix 变为 hard permutation（只用于推理或评估）
        """
        log_alpha = log_alpha.clone()  # 避免 inplace
        for _ in range(n_iters):
            log_alpha = log_alpha - log_alpha.logsumexp(dim=2, keepdim=True)
            log_alpha = log_alpha - log_alpha.logsumexp(dim=1, keepdim=True)
        
        soft_perm = log_alpha.exp()  # [B, N, N]

        if not hard:
            return soft_perm

        # === hard permutation: Hungarian Matching ===
        hard_perm_list = []
        for mat in soft_perm.detach().cpu():  # [N, N]
            row_ind, col_ind = linear_sum_assignment(-mat.numpy())  # 最大化权重
            perm = torch.zeros_like(mat)
            perm[row_ind, col_ind] = 1.0
            hard_perm_list.append(perm)

        hard_perm = torch.stack(hard_perm_list).to(soft_perm.device)  # [B, N, N]

        # stop gradient on hard path, use soft path for gradient
        return (hard_perm - soft_perm).detach() + soft_perm
    
    def get_loss(self, M_1, M_2, mask):
        
        regularization_loss = - torch.mean(torch.abs(M_1- M_2))  # 计算 M_1 和 M_2 的差异
        
        total_ndcg, total_perturbation = self.calculate_perturbation(M_1, M_2, mask)
        
        return regularization_loss, 1-total_ndcg, total_perturbation

    def calculate_perturbation(self, M_1, M_2, mask):
        # M_1, M_2: [B, N, N]
        # interaction_list: [B, N, D]
        # mask: [B, N]

        # 1. 计算 NDCG（内部完成扰动和打分）
        ndcg_score_1, perturbed_matrix_1 = self.compute_ndcg(M_1, mask)
        ndcg_score_2, perturbed_matrix_2 = self.compute_ndcg(M_2, mask)

        # 2. 计算扰动后的 i' 和最近整数的差值
        perturbation_1 = torch.abs(perturbed_matrix_1 - torch.round(perturbed_matrix_1))
        perturbation_2 = torch.abs(perturbed_matrix_2 - torch.round(perturbed_matrix_2))
        total_perturbation = (perturbation_1 + perturbation_2) / 2

        # 3. 最终 NDCG
        total_ndcg = (ndcg_score_1 + ndcg_score_2) / 2

        return total_ndcg, total_perturbation.mean()
    
    def compute_ndcg(self, M, mask):
        """
        输入:
            M: [B, N, N]，扰动矩阵
            mask: [B, N]，布尔或 0/1，表示哪些是有效位置
        输出:
            ndcg: [B] 的平均值
            perturbed_matrix: [B, N]，用于计算扰动距离
        """
        B, N, _ = M.shape
        ndcg_list = []
        perturbed_matrix = []

        for i in range(B):
            valid_len = mask[i].sum().item()
            if valid_len == 0:
                ndcg_list.append(torch.tensor(0.0, device=M.device))
                perturbed_matrix.append(torch.zeros(N, device=M.device))
                continue

            L = int(valid_len)
            # 构造 [1, 2, ..., L] -> [L, D]
            bnd = torch.arange(1, L + 1, device=M.device).unsqueeze(1).expand(L, M.shape[-1]).float()  # [L, D]

            # padded_i = torch.zeros(N, device=M.device)
            # padded_i = torch.full((N, N), fill_value=1e-6, device=M.device)  # 所有位置填入很小值
            # padded_i[-L:, :] = bnd

            # M_i = M[i, :, :]

            # perturbed_i = torch.matmul(M_i, padded_i).mean(dim=1)  # [L]

            # perturbed_matrix.append(perturbed_i)

            # perturbed_i = perturbed_i[-L:]
            
            
            # 扰动矩阵作用后得到 i' 值：M[i][:L, :L] @ bnd -> mean over dim=2
            M_i = M[i, -L:, -L:]  # [L, L]
            bnd_i = bnd  # [L, D]
            perturbed_i = torch.matmul(M_i, bnd_i).mean(dim=1)  # [L]

            # 补全回 [N] 长度（前面 padding）
            padded_i = torch.zeros(N, device=M.device)
            padded_i[-L:] = perturbed_i
            perturbed_matrix.append(padded_i)

            # 计算 NDCG（真实顺序 vs 理想顺序）
            pred_scores = torch.flip((perturbed_i) / (max(L, perturbed_i.max().item()) + 1e-6), dims=[0])
            # perturbed_i = (perturbed_i - perturbed_i.min()) / (perturbed_i.max() - perturbed_i.min() + 1e-6)
            # pred_scores = torch.flip(perturbed_i, dims=[0])
            dcg = torch.sum((2 ** pred_scores - 1) / torch.log2(torch.arange(2, L + 2, device=M.device).float()))

            # ideal_scores = torch.sort(perturbed_i, descending=True)[0]
            # ideal_scores = torch.flip(torch.arange(1, L + 1, device=M.device), dims=[0]).float()
            # ideal_scores = (ideal_scores / L + 1e-6)
            ideal_scores = torch.flip(torch.arange(1, L + 1, device=M.device), dims=[0]).float()
            ideal_scores = ideal_scores / (L + 1e-6)
            idcg = torch.sum((2 ** ideal_scores - 1) / torch.log2(torch.arange(2, L + 2, device=M.device).float()))
            ndcg = dcg / idcg if idcg > 0 else torch.tensor(0.0, device=M.device)
            ndcg_list.append(ndcg)

        ndcg_tensor = torch.stack(ndcg_list)  # [B]
        perturbed_matrix_tensor = torch.stack(perturbed_matrix)  # [B, N]
        
        return ndcg_tensor.mean(), perturbed_matrix_tensor


            #     # 扰动矩阵作用后得到 i' 值：M[i][:L, :L] @ bnd -> mean over dim=2
            # M_i = M[i, -L:, -L:]  # [L, L]
            # bnd_i = bnd  # [L, D]
            # perturbed_i = torch.matmul(M_i, bnd_i).mean(dim=1)  # [L]

            # # 补全回 [N] 长度（前面 padding）
            # padded_i = torch.zeros(N, device=M.device)
            # padded_i[-L:] = perturbed_i
            # perturbed_matrix.append(padded_i)

    
    
    # # TODO： 将 bnd_tensor 的生成挪到 compute_ndcg 函数中，生成的方式： for i in range(B): 内部，valid_scores 的长度生成 1, len(valid_scores) +1, (前面 padding 0),随后与 对应的 M 相乘，再提取 pred_scores 计算 ndcg
    # def calculate_perturbation(self, M_1, M_2, interaction_list, mask, N):
    #     # 1. 构造扰动矩阵
    #     # 构造 B x N x D 的 Tensor，其行每个元素是 [i] * D
    #     # B = len(interaction_list)
    #     # N = len(interaction_list[0])
    #     # D = self.config["hidden_units"]
        
    #     B, N2, D = interaction_list.shape
        
    #     bnd_tensor = torch.arange(1, N + 1).unsqueeze(1).expand(N, D).unsqueeze(0).expand(B, N2, D).float().to(M_1.device)
        
    #     # 通过 M_1 和 M_2 来作用于原始序列 - B x N
    #     perturbed_matrix_1 = torch.matmul(M_1, bnd_tensor).mean(dim=2)
    #     perturbed_matrix_2 = torch.matmul(M_2, bnd_tensor).mean(dim=2)
        
    #     # 1. 计算 NDCG
    #     ndcg_score_1 = self.compute_ndcg(perturbed_matrix_1, mask)
    #     ndcg_score_2 = self.compute_ndcg(perturbed_matrix_2, mask)
        

    #     # 2. 计算扰动后的 i' 和整数的差距：i' 和最近的整数差距
    #     perturbation_1 = torch.abs(perturbed_matrix_1 - torch.round(perturbed_matrix_1))
    #     perturbation_2 = torch.abs(perturbed_matrix_2 - torch.round(perturbed_matrix_2))
        
    #     total_perturbation = (perturbation_1 + perturbation_2) / 2


    #     # 3. 计算最终的扰动，返回 NDCG 的平均值
    #     total_ndcg = (ndcg_score_1 + ndcg_score_2) / 2

    #     return total_ndcg, total_perturbation.mean()
    
    # import torch

    # def compute_ndcg(self, mean_result, mask):
    #     """
    #     输入:
    #         mean_result: [B, N]，表示每个样本的推荐项得分
    #         mask: [B, N]，布尔类型或 0/1，表示该位置是否有效（1=有效，0=padding）
    #     输出:
    #         ndcg: [B]，每个样本的 NDCG 值
    #     """
    #     B, N = mean_result.shape
    #     ndcg_list = []

    #     for i in range(B):
    #         # 1. 取出有效部分
    #         valid_scores = mean_result[i][mask[i].bool()]  # [L_i]，L_i 为该样本有效长度

    #         if valid_scores.numel() == 0:
    #             ndcg_list.append(torch.tensor(0.0, device=mean_result.device))
    #             continue

    #         L = valid_scores.shape[0]

    #         # 2. 排序预测（降序排列 = 模拟排序结果）
    #         pred_scores = torch.flip(valid_scores, dims=[0])

    #         # 3. 实际 DCG
    #         dcg = torch.sum((2 ** pred_scores - 1) / torch.log2(torch.arange(2, L + 2, device=mean_result.device).float()))

    #         # 4. 理想 IDCG
    #         ideal_scores = torch.sort(valid_scores, descending=True)[0]
    #         idcg = torch.sum((2 ** ideal_scores - 1) / torch.log2(torch.arange(2, L + 2, device=mean_result.device).float()))

    #         # 5. NDCG
    #         ndcg = dcg / idcg if idcg > 0 else torch.tensor(0.0, device=mean_result.device)
    #         ndcg_list.append(ndcg)

    #     ndcg_tensor = torch.stack(ndcg_list)  # [B]
        
    #     return ndcg_tensor.mean()

    
    # def compute_ndcg(self, mean_result, mask):
    #     """
    #     输入: mean_result: [B, N]，表示每个样本的推荐项得分; mask: [B, N], 表示这个位置是否有元素（主要是为了识别 padding 元素，连续的 padding 在最前面）
    #     输出: ndcg: [B]，表示每个样本的 NDCG 值
    #     """
    #     B, N = mean_result.shape

    #     # TODO：修改以下代码：按每一行，首先截取 mask 为 1 的部分，然后再按以下逻辑进行计算
        
    #     # 1. 计算实际的 DCG
    #     # 预测分数是 `mean_result` 的逆序，即对每个样本按照相关性进行排序
    #     pred_scores = torch.flip(mean_result, dims=[1]) # [B, N]

    #     # 计算 DCG
    #     dcg = torch.sum((2 ** pred_scores - 1) / torch.log2(torch.arange(2, N + 2, dtype=torch.float32, device=mean_result.device)), dim=1)

    #     # 2. 计算理想的 DCG（IDCG），通过对每个样本的分数进行降序排序计算
    #     ideal_scores = torch.sort(mean_result, dim=1, descending=True)[0]  # [B, N]
        
    #     # 计算 IDCG
    #     idcg = torch.sum((2 ** ideal_scores - 1) / torch.log2(torch.arange(2, N + 2, dtype=torch.float32, device=mean_result.device)), dim=1)

    #     # 3. 计算 NDCG: 将 DCG 归一化到 [0, 1]
    #     ndcg = dcg / idcg

    #     # 返回平均 NDCG
    #     return ndcg.mean()

    # def compute_ndcg(self, mean_result):
    #     """
    #     输入: mean_result: [B, N]
    #     输出: ndcg: [B]
    #     """
    #     B, N = mean_result.shape

    #     # 1. 用 N - mean_result 得到预测分数
    #     pred_scores = N - mean_result  # [B, N]

    #     # 2. 用 round(mean_result) 得到理想 relevance
    #     ideal_relevance = torch.round(mean_result).int()  # [B, N]

    #     # 3. 对每行的 pred_scores 排序，获得排序索引
    #     sorted_indices = torch.argsort(pred_scores, dim=1, descending=True)  # [B, N]

    #     # 4. 根据排序后的索引重新排列 ideal relevance，得到排序后的实际 relevance
    #     batch_indices = torch.arange(B).unsqueeze(1).expand(B, N)  # [B, N]
    #     sorted_rels = ideal_relevance[batch_indices, sorted_indices]  # [B, N]

    #     # 5. 准备折损因子 log2(i + 1)，形状为 [1, N] 可广播
    #     discount = torch.log2(torch.arange(2, N + 2, dtype=torch.float, device=mean_result.device)).unsqueeze(0)  # [1, N]

    #     # 6. DCG
    #     dcg = ((2 ** sorted_rels.float() - 1) / discount).sum(dim=1)  # [B]

    #     # 7. IDCG：对 ideal_relevance 排序，得到理想排名
    #     ideal_sorted = torch.sort(ideal_relevance, dim=1, descending=True).values  # [B, N]
    #     idcg = ((2 ** ideal_sorted.float() - 1) / discount).sum(dim=1)  # [B]

    #     # 8. NDCG：避免除 0
    #     ndcg = torch.where(idcg > 0, dcg / idcg, torch.zeros_like(dcg))  # [B]

    #     return ndcg.mean()