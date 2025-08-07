'''
Date: 2023-09-22 17:32:56
LastEditors: git config Kaike Zhang && git config kaikezhang99@gmail.com
LastEditTime: 2023-10-16 11:27:39
FilePath: /LLM4Rec-Dec/baseline_models/SASrec/model.py
'''
import numpy as np
import torch
from torch import nn
from backbone_methods.SASrec.encoders import User_Encoder, MLP_Layers
from torch.nn.init import xavier_normal_, constant_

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
    
    def crop_forward_loss(self, interaction_list, interaction_mask, rate=0.6):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"]) # B x L
        input_embs_all = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"])) # B x L x D

        non_zero_counts = log_mask.sum(dim=1)
        L_prime = int(non_zero_counts.max().item() * rate)  # 计算L'

        # 计算可以选择的最小起始位置
        min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())

        # 确保起始位置大于 min_start_pos
        start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
        start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()

        # 从 input_embs_all 中抽取子序列
        input_embs_1 = input_embs_all[:, start_pos_1:start_pos_1 + L_prime, :]
        input_embs_2 = input_embs_all[:, start_pos_2:start_pos_2 + L_prime, :]

        # 获取对应的掩码
        mask_1 = log_mask[:, start_pos_1:start_pos_1 + L_prime]
        mask_2 = log_mask[:, start_pos_2:start_pos_2 + L_prime]


        # 计算权重向量w
        w = torch.ones((log_mask.size(0), 1), dtype=torch.float32).to(self.config["device"])
        w[(mask_1.sum(dim=1) == 0) | (mask_2.sum(dim=1) == 0)] = 0

        # prediction vector BxD
        prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]


        filtered_prec_vec_1 = prec_vec_1[w.squeeze() == 1].mean(dim=1, keepdim=True)
        filtered_prec_vec_2 = prec_vec_2[w.squeeze() == 1].mean(dim=1, keepdim=True)

        info_nce_loss = compute_info_nce_loss(filtered_prec_vec_1, filtered_prec_vec_2)

        return info_nce_loss
    
    
    def insert_forward_loss(self, interaction_list, interaction_mask, rate):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
        input_embs_all = self.item_emb(
            torch.LongTensor(np.array(interaction_list)).to(self.config["device"])
        )  # B x L x D

        B, L, D = input_embs_all.size()
        num_items = self.item_emb.weight.size(0)
        
        non_zero_counts = log_mask.sum(dim=1)
        min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())
        
        insert_num = int(rate * non_zero_counts.max())

        # Randomly select insert_num item embeddings, repeat twice for insert_item_emb_1 and insert_item_emb_2
        insert_item_indices_1 = torch.randint(1, num_items, (B, insert_num)).to(self.config["device"])
        insert_item_indices_2 = torch.randint(1, num_items, (B, insert_num)).to(self.config["device"])
        insert_item_emb_1 = self.item_emb(insert_item_indices_1)  # B x insert_num x D
        insert_item_emb_2 = self.item_emb(insert_item_indices_2)  # B x insert_num x D


        # Randomly generate insert positions greater than min_start_pos
        positions_1 = torch.randint(min_start_pos, L + insert_num, (B, insert_num)).to(self.config["device"])
        positions_2 = torch.randint(min_start_pos, L + insert_num, (B, insert_num)).to(self.config["device"])

        # Initialize input embeddings and masks with additional space for insertions
        input_embs_1 = torch.zeros(B, L + insert_num, D).to(self.config["device"])
        input_embs_2 = torch.zeros(B, L + insert_num, D).to(self.config["device"])
        mask_1 = torch.zeros(B, L + insert_num).to(self.config["device"])
        mask_2 = torch.zeros(B, L + insert_num).to(self.config["device"])

        for i in range(B):
            emb_i = input_embs_all[i]  # Original embeddings
            mask_i = log_mask[i]  # Original mask

            # Insert embeddings for input_embs_1
            emb_new_1, mask_new_1 = self.insert_embeddings(
                emb_i, mask_i, insert_item_emb_1[i], positions_1[i], L + insert_num
            )
            input_embs_1[i] = emb_new_1
            mask_1[i] = mask_new_1

            # Insert embeddings for input_embs_2
            emb_new_2, mask_new_2 = self.insert_embeddings(
                emb_i, mask_i, insert_item_emb_2[i], positions_2[i], L + insert_num
            )
            input_embs_2[i] = emb_new_2
            mask_2[i] = mask_new_2

        prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

        return info_nce_loss

    def substitute_forward_loss(self, interaction_list, interaction_mask, rate):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
        input_embs_all = self.item_emb(
            torch.LongTensor(np.array(interaction_list)).to(self.config["device"])
        )  # B x L x D

        B, L, D = input_embs_all.size()
        num_items = self.item_emb.weight.size(0)
        
        non_zero_counts = log_mask.sum(dim=1)
        min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())
        
        insert_num = int(rate * non_zero_counts.max())

        # Randomly select insert_num item embeddings, repeat twice for insert_item_emb_1 and insert_item_emb_2
        insert_item_indices_1 = torch.randint(1, num_items, (B, insert_num)).to(self.config["device"])
        insert_item_indices_2 = torch.randint(1, num_items, (B, insert_num)).to(self.config["device"])
        insert_item_emb_1 = self.item_emb(insert_item_indices_1)  # B x insert_num x D
        insert_item_emb_2 = self.item_emb(insert_item_indices_2)  # B x insert_num x D

        # Randomly generate substitute positions greater than min_start_pos
        positions_1 = torch.randint(min_start_pos, L, (B, insert_num)).to(self.config["device"])
        positions_2 = torch.randint(min_start_pos, L, (B, insert_num)).to(self.config["device"])

        input_embs_1 = input_embs_all.clone()
        input_embs_2 = input_embs_all.clone()
        mask_1 = log_mask.clone()
        mask_2 = log_mask.clone()

        # Substitute embeddings and update masks
        for i in range(B):
            input_embs_1[i, positions_1[i], :] = insert_item_emb_1[i]
            mask_1[i, positions_1[i]] = 1.0
            input_embs_2[i, positions_2[i], :] = insert_item_emb_2[i]
            mask_2[i, positions_2[i]] = 1.0

        prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

        return info_nce_loss

    def insert_embeddings(self, emb_i, mask_i, emb_insert, pos_insert, new_length):
        # emb_i: (L, D)
        # mask_i: (L,)
        # emb_insert: (insert_num, D)
        # pos_insert: (insert_num,)
        L, D = emb_i.size()
        insert_num = emb_insert.size(0)
        emb_new = torch.zeros(new_length, D).to(self.config["device"])
        mask_new = torch.zeros(new_length).to(self.config["device"])

        # Initialize pointers
        idx_original = 0
        idx_insert = 0

        # Positions where insertions happen
        indicator = torch.zeros(new_length).to(self.config["device"])
        indicator[pos_insert.long()] = 1

        for pos in range(new_length):
            if idx_insert < insert_num and indicator[pos] == 1:
                # Insert embedding
                emb_new[pos] = emb_insert[idx_insert]
                mask_new[pos] = 1.0
                idx_insert += 1
            else:
                if idx_original < L:
                    emb_new[pos] = emb_i[idx_original]
                    mask_new[pos] = mask_i[idx_original]
                    idx_original += 1
                else:
                    break
        return emb_new, mask_new

    def mask_forward_loss(self, interaction_list, interaction_mask, rate=0.3):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
        input_embs_org = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))
        input_embs_all = input_embs_org.clone()

        non_zero_counts = log_mask.sum(dim=1)
        B, L = log_mask.size()
        min_start_pos = int(L - non_zero_counts.max().item())
        positions = torch.arange(min_start_pos, L).to(self.config["device"])  # 从 min_start_pos 到 L-1 的位置

        num_to_mask = max(1, int((positions.numel()) * rate))  # 计算需要 Mask 的位置数量
        if num_to_mask > positions.size(0):
            num_to_mask = positions.size(0)

        # 随机选择要 Mask 的位置
        mask_idx_1 = positions[torch.randperm(positions.size(0))[:num_to_mask]]
        mask_idx_2 = positions[torch.randperm(positions.size(0))[:num_to_mask]]

        # 在所有序列的相同位置进行 Mask
        input_embs_org[:, mask_idx_1] = self.item_emb.weight[0]  # 使用 padding
        input_embs_all[:, mask_idx_2] = self.item_emb.weight[0]  # 使用 padding

        # 计算编码
        prec_vec_org = self.user_encoder(input_embs_org, log_mask, self.config["device"])[:, -1, :]
        prec_vec_all = self.user_encoder(input_embs_all, log_mask, self.config["device"])[:, -1, :]

        # 计算 InfoNCE 损失
        info_nce_loss = compute_info_nce_loss(prec_vec_org, prec_vec_all)

        return info_nce_loss

    
    # def mask_forward_loss(self, interaction_list, interaction_mask, rate=0.3):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"]) # B x L
    #     input_embs_org = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))
    #     input_embs_all = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"])) # B x L x D


    #     non_zero_counts = log_mask.sum(dim=1)
    #     num_to_mask = (non_zero_counts * rate).int()  # 每个用户未被 mask 的表示数量的 0.3


    #     for i in range(input_embs_org.size(0)):  # 遍历每个用户
    #         mask_positions = torch.nonzero(log_mask[i]).squeeze()  # 获取未被 mask 的位置
    #         if mask_positions.numel() > 0:  # 如果存在未被 mask 的位置
    #             mask_idx = mask_positions[torch.randperm(mask_positions.size(0))[:num_to_mask[i]]]  # 随机选择 0.3 的位置
    #             input_embs_org[i, mask_idx] = self.item_emb.weight[0]  # 将对应位置替换为 padding

    #             mask_idx2 = mask_positions[torch.randperm(mask_positions.size(0))[:num_to_mask[i]]]  # 随机选择 0.3 的位置
    #             input_embs_all[i, mask_idx2] = self.item_emb.weight[0]  # 将对应位置替换为 padding


    #      # 计算 input_embs_org 和 input_embs_all 对应的编码
    #     prec_vec_org = self.user_encoder(input_embs_org, log_mask, self.config["device"])[:, -1, :]
    #     prec_vec_all = self.user_encoder(input_embs_all, log_mask, self.config["device"])[:, -1, :]

    #     # 计算 InfoNCE 损失
    #     info_nce_loss = compute_info_nce_loss(prec_vec_org, prec_vec_all)

    #     return info_nce_loss
    
    def maskpre_forward_loss(self, interaction_list, interaction_mask):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
        input_embs_all = self.item_emb(torch.tensor(interaction_list, dtype=torch.long).to(self.config["device"]))  # B x L x D
        input_embs_org = input_embs_all.clone()  # 复制一份原始的 input_embs

        # 计算每个用户需要 mask 的数量
        num_to_mask = 1

        target_vecs = []
        target_pos_list = []

        for i in range(input_embs_all.size(0)):  # 遍历每个用户
            mask_positions = torch.nonzero(log_mask[i]).squeeze()  # 获取未被 mask 的位置
            if mask_positions.numel() > 0:  # 如果存在未被 mask 的位置
                mask_idx = mask_positions[torch.randperm(mask_positions.size(0))[:num_to_mask]]  # 随机选择 1 个位置
                target_vecs.append(input_embs_org[i, mask_idx])  # 保存这些位置对应的原始向量
                input_embs_all[i, mask_idx] = self.item_emb.weight[0]  # 将对应位置替换为 padding
                target_pos_list.append(mask_idx)

        target_vec = torch.cat(target_vecs, dim=0)  # 将 target_vecs 堆叠为一个张量

        # 计算 input_embs_all 对应的编码
        prec_vec_all = self.user_encoder(input_embs_all, log_mask, self.config["device"])
        
        # 在计算 prec_vec_all 的子张量时，使用正确的索引
        prec_vec = torch.stack([prec_vec_all[i, target_pos_list[i]] for i in range(prec_vec_all.size(0))])

        info_nce_loss = compute_info_nce_loss(prec_vec, target_vec)

        return info_nce_loss
    

    def maskpreseg_forward_loss(self, interaction_list, interaction_mask, rate=0.3):
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
        input_embs_all = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))  # B x L x D
        input_embs_org = input_embs_all.clone()  # 复制一份原始的 input_embs

        non_zero_counts = log_mask.sum(dim=1)
        num_to_mask = (non_zero_counts * rate).int() + 1  # 每个用户未被 mask 的表示数量的 0.3


        target_vecs = []

        target_pos_list = []

        for i in range(input_embs_all.size(0)):  # 遍历每个用户
            mask_positions = torch.nonzero(log_mask[i]).squeeze()  # 获取未被 mask 的位置
            if mask_positions.numel() > 0:  # 如果存在未被 mask 的位置
                # 从 mask_positions 中选出一个连续的子序列，其长度为 num_to_mask[i]
                mask_start_idx = torch.randint(0, mask_positions.numel() - num_to_mask[i] + 1, (1,)).item()
                mask_idx = mask_positions[mask_start_idx:mask_start_idx + num_to_mask[i]]  # 选出一个连续的子序列

                # 将对应的 input_embs_org[i, mask_idx] 进行平均，并 append 到 target_vecs 中
                target_vecs.append(input_embs_org[i, mask_idx].mean(dim=0, keepdim=True))

                # 将 input_embs_all[i, mask_idx] 对应位置替换为 padding
                input_embs_all[i, mask_idx] = self.item_emb.weight[0]  # self.item_emb.weight[0] 是 padding

                target_pos_list.append(mask_idx)


        target_vec = torch.cat(target_vecs, dim=0)  # 将 target_vecs 堆叠为一个张量

        # 计算 input_embs_all 对应的编码
        prec_vec_all = self.user_encoder(input_embs_all, log_mask, self.config["device"])
        
        # 在计算 prec_vec_all 的子张量时，使用正确的索引
        prec_vec = torch.stack([prec_vec_all[i, target_pos_list[i]].mean(dim=0) for i in range(prec_vec_all.size(0))])

        info_nce_loss = compute_info_nce_loss(prec_vec, target_vec)


        return info_nce_loss