import numpy as np
import torch
from torch import nn
from backbone_methods.SASrec.encoders import User_Encoder, MLP_Layers
from torch.nn.init import xavier_normal_, constant_

from baseline_methods.Argumentation import gen_argumentation
from utls.utilize import compute_info_nce_loss


class BasicSASrec(torch.nn.Module):
    def __init__(self, config):
        super(BasicSASrec, self).__init__()
        self.config = config
        self.max_seq_len = config["maxlen"] + 1
        self.item_emb = torch.nn.Embedding(config["n_items"]+1, self.config["hidden_units"], padding_idx=0)
        xavier_normal_(self.item_emb.weight.data[1:])

        self.user_encoder = User_Encoder(
            item_num=config["n_items"],
            max_seq_len=config["maxlen"],
            item_dim=config["hidden_units"],
            num_attention_heads=config["num_heads"],
            dropout=config["dropout_rate"],
            n_layers=config["num_blocks"])
        
        self.item_emb.weight.data[0].requires_grad = False


        self.mip_norm = nn.Linear(self.config["hidden_units"], self.config["hidden_units"])


    def forward(self, interaction_list, interaction_mask, neg_list):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])
        input_embs_all = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))
        input_logs_embs = input_embs_all
        target_pos_embs = input_embs_all[:, 1:, :]
        target_neg_embs = self.item_emb(torch.LongTensor(np.array(neg_list)).to(self.config["device"]))[:, :-1, :]

        prec_vec = self.user_encoder(input_logs_embs, log_mask, self.config["device"])

        return prec_vec[:, :-1, :], target_pos_embs, target_neg_embs
    
    def predict(self, interaction_list, interaction_mask, item_indices):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])
        input_logs_embs = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))
        item_embs = self.item_emb(torch.LongTensor(np.array(item_indices)).to(self.config["device"]))

        prec_vec = self.user_encoder(input_logs_embs, log_mask, self.config["device"])[:, -1, :]
        logits = item_embs.matmul(prec_vec.unsqueeze(-1)).squeeze(-1)

        return logits


class ArgumentationSASrec(BasicSASrec):
    def __init__(self, config):
        super().__init__(config)

    def argumentation_forward_loss(self, interaction_list, interaction_mask, rate, arg_type):
        num_items = self.item_emb.weight.size(0)
        index_1, mask_1, index_2, mask_2 = gen_argumentation(interaction_list, interaction_mask, rate, arg_type, num_items, self.config["device"])
        input_embs_1 = self.item_emb(index_1)
        input_embs_2 = self.item_emb(index_2)
        # Prediction vector BxD
        prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]
        
        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)
        
        return info_nce_loss.mean()

class AdaptiveSSLSASrec(BasicSASrec):
    def __init__(self, config):
        super().__init__(config)
        # self.ssl = AdaptiveSSL(config)
    
    def get_seq_emb(self, interaction_list):
        return  self.item_emb(interaction_list).to(self.config["device"])

    def adaptiveSSL_forward_loss(self, interaction_list, log_mask, M_1, M_2, N):
        # 计算扰动后的 embedding 和 mask
        input_embs_1, mask_1, input_embs_2, mask_2 = self.apply_perturbation(M_1, M_2, interaction_list, log_mask, N)

         # 2. 编码器输出
        output_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])  # [B, N, D]
        output_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])  # [B, N, D]

        # 3. 计算哪些样本有非零 mask
        valid_mask_1 = mask_1.sum(dim=1) > 0  # [B]
        valid_mask_2 = mask_2.sum(dim=1) > 0
        valid_mask = valid_mask_1 & valid_mask_2  # 两边都有效的样本

        if valid_mask.sum() == 0:
            # 所有样本都无效，返回 0 loss，避免报错
            return torch.tensor(0.0, device=output_1.device, requires_grad=True)

        # 4. 仅保留有效样本
        output_1 = output_1[valid_mask]  # [B', N, D]
        output_2 = output_2[valid_mask]
        mask_1 = mask_1[valid_mask].unsqueeze(-1).float()  # [B', N, 1]
        mask_2 = mask_2[valid_mask].unsqueeze(-1).float()

        # 5. Masked Pooling
        prec_vec_1 = torch.sum(output_1 * mask_1, dim=1) / torch.clamp(mask_1.sum(dim=1), min=1e-6)
        prec_vec_2 = torch.sum(output_2 * mask_2, dim=1) / torch.clamp(mask_2.sum(dim=1), min=1e-6)

        # 6. InfoNCE 损失
        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)  # [B']
        return info_nce_loss.mean()
    
        # # 计算 InfoNCE 损失
        # prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        # prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

        # info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

        # return info_nce_loss.mean()

    
    def apply_perturbation(self, M_1, M_2, interaction_list, log_mask, N):
        # 输入：
        # - M_1, M_2: [B, L, L]
        # - interaction_list: [B, L]（整数）
        # - log_mask: [B, L]（0/1，表示 padding）
        # - N: 取前 N 项
        # 输出：
        # - input_embs_1, mask_1, input_embs_2, mask_2

        interaction_list = interaction_list.float().unsqueeze(-1)  # -> [B, L, 1]

        # 扰动后的 item id（浮点），再四舍五入成整数
        perturbed_1 = torch.matmul(M_1, interaction_list).squeeze(-1)  # [B, L]
        perturbed_2 = torch.matmul(M_2, interaction_list).squeeze(-1)

        interaction_list_1 = torch.round(perturbed_1).long()[:, :N]  # [B, N]
        interaction_list_2 = torch.round(perturbed_2).long()[:, :N]


        # 获取 item embedding
        input_embs_1 = self.item_emb(interaction_list_1)  # [B, N, D]
        input_embs_2 = self.item_emb(interaction_list_2)

        # === 构造 mask ===
        # 逻辑：非零 id 且原来的位置不是 padding（log_mask） => 有效
        log_mask_clip = log_mask[:, :N]  # [B, N]，和 interaction_list_X 对齐
        mask_1 = ((interaction_list_1 != 0) & (log_mask_clip == 1)).float()
        mask_2 = ((interaction_list_2 != 0) & (log_mask_clip == 1)).float()

        return input_embs_1, mask_1, input_embs_2, mask_2

        
    def SSL_forward_loss(self, input_logs_embs, log_mask, M_1, M_2, N):
        # 计算扰动后的 embedding 和 mask
        mask_1, mask_2 = log_mask[:, :N], log_mask[:, :N]
        
        input_embs_1 = torch.matmul(M_1, input_logs_embs)[:, :N, :]
        input_embs_2 = torch.matmul(M_2, input_logs_embs)[:, :N, :]
        
        # 2. 编码器输出
        output_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])  # [B, N, D]
        output_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])  # [B, N, D]

        # 3. 计算哪些样本有非零 mask
        valid_mask_1 = mask_1.sum(dim=1) > 0  # [B]
        valid_mask_2 = mask_2.sum(dim=1) > 0
        valid_mask = valid_mask_1 & valid_mask_2  # 两边都有效的样本

        if valid_mask.sum() == 0:
            # 所有样本都无效，返回 0 loss，避免报错
            return torch.tensor(0.0, device=output_1.device, requires_grad=True)

        # 4. 仅保留有效样本
        output_1 = output_1[valid_mask]  # [B', N, D]
        output_2 = output_2[valid_mask]
        mask_1 = mask_1[valid_mask].unsqueeze(-1).float()  # [B', N, 1]
        mask_2 = mask_2[valid_mask].unsqueeze(-1).float()

        # 5. Masked Pooling
        prec_vec_1 = torch.sum(output_1 * mask_1, dim=1) / torch.clamp(mask_1.sum(dim=1), min=1e-6)
        prec_vec_2 = torch.sum(output_2 * mask_2, dim=1) / torch.clamp(mask_2.sum(dim=1), min=1e-6)

        # 6. InfoNCE 损失
        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)  # [B']
        return info_nce_loss.mean()
    
    # def SSL_forward_loss(self, input_logs_embs, log_mask, M_1, M_2, N):
    #     # 计算扰动后的 embedding 和 mask
        
    #     input_embs_1 = torch.matmul(M_1, input_logs_embs)[:, :N, :]
    #     input_embs_2 = torch.matmul(M_2, input_logs_embs)[:, :N, :]
        
    #     mask_1, mask_2 = log_mask[:, :N], log_mask[:, :N]

    #     # 计算 InfoNCE 损失
    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

    #     return info_nce_loss.mean()