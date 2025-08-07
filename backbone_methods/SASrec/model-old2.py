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
    
    def gen_argumentation(self, interaction_list, interaction_mask, rate, arg_type):
        """
        根据 arg_type 调用具体的数据增强函数。
        """
        if arg_type == "crop":
            return self._crop(interaction_list, interaction_mask, rate)
        elif arg_type == "mask":
            return self._mask(interaction_list, interaction_mask, rate)
        elif arg_type == "reorder":
            return self._reorder(interaction_list, interaction_mask, rate)
        elif arg_type == "insert":
            return self._insert(interaction_list, interaction_mask, rate)
        elif arg_type == "substitute":
            return self._substitute(interaction_list, interaction_mask, rate)
        elif arg_type == "predict":
            return self._predict(interaction_list, interaction_mask, rate)
        else:
            raise ValueError(f"Unknown arg_type: {arg_type}")

    def _crop(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 crop 增强。
        对于每个用户的序列，随机裁剪一段 (长度比例 = (1-rate))，得到两份不同裁剪结果。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]
        
        # 用于保存增强结果
        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        batch_size, seq_len = log_index.size(0), log_index.size(1)

        for seq_idx in range(batch_size):
            # 对第 seq_idx 个用户单独进行增强
            user_mask = log_mask[seq_idx]          # shape: [seq_len, ...] 
            user_index = log_index[seq_idx]        # shape: [seq_len, ...] 

            # 计算该用户有效序列长度
            # 假设 user_mask.sum(dim=1) 仅有一个值为 1，其余为 0；或者如果 mask 是 [seq_len]，则直接 sum
            # 这里示例假设 user_mask 是 [seq_len, 1]
            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)

            min_start_pos = seq_len - L_max
            L_prime = int(L_max * (1-rate))

            # 随机得到两份不同的起始位置
            start_pos_1 = torch.randint(min_start_pos, seq_len - L_prime + 1, (1,)).item()
            start_pos_2 = torch.randint(min_start_pos, seq_len - L_prime + 1, (1,)).item()

            # 裁剪得到两份 index、mask
            user_index_1 = user_index[start_pos_1 : start_pos_1 + L_prime]
            user_mask_1  = user_mask[start_pos_1 : start_pos_1 + L_prime]
            user_index_2 = user_index[start_pos_2 : start_pos_2 + L_prime]
            user_mask_2  = user_mask[start_pos_2 : start_pos_2 + L_prime]

            # 对齐长度到原 seq_len（看需求，不一定要对齐，这里示例保持跟原序列一样长，用 0 填充）
            # 如果只输出裁剪后的序列也可以直接返回
            pad_len_1 = seq_len - L_prime
            pad_len_2 = seq_len - L_prime

            # 拼接
            user_index_1_padded = torch.cat([
                user_index_1, 
                torch.zeros(pad_len_1, dtype=user_index.dtype, device=user_index.device)
            ], dim=0)[:seq_len]

            user_mask_1_padded = torch.cat([
                user_mask_1,
                torch.zeros(pad_len_1, dtype=user_mask.dtype, device=user_mask.device)
            ], dim=0)[:seq_len]

            user_index_2_padded = torch.cat([
                user_index_2, 
                torch.zeros(pad_len_2, dtype=user_index.dtype, device=user_index.device)
            ], dim=0)[:seq_len]

            user_mask_2_padded = torch.cat([
                user_mask_2,
                torch.zeros(pad_len_2, dtype=user_mask.dtype, device=user_mask.device)
            ], dim=0)[:seq_len]

            index_1_list.append(user_index_1_padded)
            mask_1_list.append(user_mask_1_padded)
            index_2_list.append(user_index_2_padded)
            mask_2_list.append(user_mask_2_padded)

        # 将列表堆叠回 batch 维度
        index_1 = torch.stack(index_1_list, dim=0)
        mask_1  = torch.stack(mask_1_list,  dim=0)
        index_2 = torch.stack(index_2_list, dim=0)
        mask_2  = torch.stack(mask_2_list,  dim=0)

        # 这里示例返回平均的 L_max，或者也可以直接返回 L_max_list
        return index_1, mask_1, index_2, mask_2

    def _mask(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 mask 增强。
        对序列的有效位置随机 mask 指定比例的 item ID，并将 mask 位置标记为 0。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]
        
        batch_size, seq_len = log_index.size(0), log_index.size(1)
        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        for seq_idx in range(batch_size):
            user_mask = log_mask[seq_idx].clone()
            user_index = log_index[seq_idx].clone()

            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)
            min_start_pos = seq_len - L_max

            # 生成 mask 的数量
            mask_num = int(L_max * rate)

            # 有效位置下标
            valid_positions = torch.arange(min_start_pos, seq_len, device=user_index.device)

            # 该用户自己随机挑选
            positions_1 = valid_positions[torch.randperm(len(valid_positions))[:mask_num]]
            positions_2 = valid_positions[torch.randperm(len(valid_positions))[:mask_num]]

            # 分别在两个拷贝中置 0
            user_index_1 = user_index.clone()
            user_index_2 = user_index.clone()
            user_mask_1  = user_mask.clone()
            user_mask_2  = user_mask.clone()

            user_index_1[positions_1] = 0
            user_index_2[positions_2] = 0
            # 也可以选择保持 mask 不变，这里示例把 mask=0 表示不予训练
            user_mask_1[positions_1] = 0
            user_mask_2[positions_2] = 0

            index_1_list.append(user_index_1)
            mask_1_list.append(user_mask_1)
            index_2_list.append(user_index_2)
            mask_2_list.append(user_mask_2)

        index_1 = torch.stack(index_1_list, dim=0)
        mask_1  = torch.stack(mask_1_list,  dim=0)
        index_2 = torch.stack(index_2_list, dim=0)
        mask_2  = torch.stack(mask_2_list,  dim=0)

        return index_1, mask_1, index_2, mask_2

    def _reorder(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 reorder 增强。
        从序列中选取一段 (长度比例 = rate) 对其进行随机打乱。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]
        
        batch_size, seq_len = log_index.size(0), log_index.size(1)
        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        for seq_idx in range(batch_size):
            user_mask = log_mask[seq_idx].clone()
            user_index = log_index[seq_idx].clone()

            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)
            min_start_pos = seq_len - L_max

            L_prime = int(L_max * rate)
            # 随机选两段不同的起始位置
            start_pos_1 = torch.randint(min_start_pos, seq_len - L_prime + 1, (1,)).item()
            start_pos_2 = torch.randint(min_start_pos, seq_len - L_prime + 1, (1,)).item()

            user_index_1 = user_index.clone()
            user_index_2 = user_index.clone()
            user_mask_1  = user_mask.clone()
            user_mask_2  = user_mask.clone()

            # 要打乱的片段下标
            indices_1 = torch.arange(start_pos_1, start_pos_1 + L_prime, device=user_index.device)
            indices_2 = torch.arange(start_pos_2, start_pos_2 + L_prime, device=user_index.device)

            # 生成随机排列
            perm_indices_1 = indices_1[torch.randperm(L_prime)]
            perm_indices_2 = indices_2[torch.randperm(L_prime)]

            # 应用随机重排
            user_index_1[indices_1] = user_index_1[perm_indices_1]
            user_index_2[indices_2] = user_index_2[perm_indices_2]

            # 如果也要对 mask 做同样的 reorder
            user_mask_1[indices_1] = user_mask_1[perm_indices_1]
            user_mask_2[indices_2] = user_mask_2[perm_indices_2]

            index_1_list.append(user_index_1)
            mask_1_list.append(user_mask_1)
            index_2_list.append(user_index_2)
            mask_2_list.append(user_mask_2)

        index_1 = torch.stack(index_1_list, dim=0)
        mask_1  = torch.stack(mask_1_list,  dim=0)
        index_2 = torch.stack(index_2_list, dim=0)
        mask_2  = torch.stack(mask_2_list,  dim=0)

        return index_1, mask_1, index_2, mask_2

    def _insert(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 insert 增强。
        在序列中随机插入一定数量 (数量=rate*有效长度) 的新 item。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]

        batch_size, seq_len = log_index.size(0), log_index.size(1)
        num_items = self.item_emb.weight.size(0)

        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        for seq_idx in range(batch_size):
            user_mask = log_mask[seq_idx].clone()
            user_index = log_index[seq_idx].clone()

            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)
            min_start_pos = seq_len - L_max

            insert_num = int(L_max * rate)
            # 有效插入位置取 [min_start_pos, seq_len] 之间
            valid_positions = torch.arange(min_start_pos, seq_len + 1, device=user_index.device)

            # 对第 seq_idx 个用户自己采样插入位置
            positions_1 = valid_positions[torch.randperm(len(valid_positions))[:insert_num]]
            positions_2 = valid_positions[torch.randperm(len(valid_positions))[:insert_num]]

            # 升序排序，确保从后往前 insert 时顺序不会错乱
            positions_1, _ = positions_1.sort()
            positions_2, _ = positions_2.sort()

            # 随机生成要插入的 item ID
            random_items_1 = torch.randint(1, num_items, (insert_num,), device=user_index.device)
            random_items_2 = torch.randint(1, num_items, (insert_num,), device=user_index.device)

            # 将 user_index, user_mask 转成 list 操作插入
            seq_1 = user_index.tolist()
            mask_1 = user_mask.tolist()
            for idx, pos in enumerate(positions_1):
                seq_1.insert(pos.item(), random_items_1[idx].item())
                mask_1.insert(pos.item(), 1)  # 新插入位置 mask=1

            # 截断或填充
            seq_1 = seq_1[-seq_len:]
            mask_1 = mask_1[-seq_len:]

            seq_2 = user_index.tolist()
            mask_2 = user_mask.tolist()
            for idx, pos in enumerate(positions_2):
                seq_2.insert(pos.item(), random_items_2[idx].item())
                mask_2.insert(pos.item(), 1)
            seq_2 = seq_2[-seq_len:]
            mask_2 = mask_2[-seq_len:]

            index_1_list.append(seq_1)
            mask_1_list.append(mask_1)
            index_2_list.append(seq_2)
            mask_2_list.append(mask_2)

        index_1 = torch.LongTensor(index_1_list).to(self.config["device"])
        mask_1  = torch.FloatTensor(mask_1_list).to(self.config["device"])
        index_2 = torch.LongTensor(index_2_list).to(self.config["device"])
        mask_2  = torch.FloatTensor(mask_2_list).to(self.config["device"])

        return index_1, mask_1, index_2, mask_2

    def _substitute(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 substitute 增强。
        随机替换一定数量 (数量=rate*有效长度) 的 item ID 为新的随机 ID。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]

        batch_size, seq_len = log_index.size(0), log_index.size(1)
        num_items = self.item_emb.weight.size(0)

        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        for seq_idx in range(batch_size):
            user_mask = log_mask[seq_idx].clone()
            user_index = log_index[seq_idx].clone()

            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)
            min_start_pos = seq_len - L_max

            sub_num = int(L_max * rate)
            valid_positions = torch.arange(min_start_pos, seq_len, device=user_index.device)

            positions_1 = valid_positions[torch.randperm(len(valid_positions))[:sub_num]]
            positions_2 = valid_positions[torch.randperm(len(valid_positions))[:sub_num]]

            random_items_1 = torch.randint(1, num_items, (sub_num,), device=user_index.device)
            random_items_2 = torch.randint(1, num_items, (sub_num,), device=user_index.device)

            user_index_1 = user_index.clone()
            user_index_2 = user_index.clone()

            user_index_1[positions_1] = random_items_1
            user_index_2[positions_2] = random_items_2

            # 这里示例不改动 mask，也可以 mask=0
            user_mask_1 = user_mask.clone()
            user_mask_2 = user_mask.clone()

            index_1_list.append(user_index_1)
            mask_1_list.append(user_mask_1)
            index_2_list.append(user_index_2)
            mask_2_list.append(user_mask_2)

        index_1 = torch.stack(index_1_list, dim=0)
        mask_1  = torch.stack(mask_1_list,  dim=0)
        index_2 = torch.stack(index_2_list, dim=0)
        mask_2  = torch.stack(mask_2_list,  dim=0)
        
        return index_1, mask_1, index_2, mask_2

    def _predict(self, interaction_list, interaction_mask, rate):
        """
        按用户进行 predict 增强。
        随机选取一段 (长度=rate*有效长度) 作为预测目标 mask 掉（掩码与 index 置 0）。
        """
        log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
        log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]

        batch_size, seq_len = log_index.size(0), log_index.size(1)
        index_1_list, mask_1_list = [], []
        index_2_list, mask_2_list = [], []
        L_max_list = []

        for seq_idx in range(batch_size):
            user_mask = log_mask[seq_idx].clone()
            user_index = log_index[seq_idx].clone()

            L_max = int(user_mask.sum().item())
            L_max_list.append(L_max)
            min_start_pos = seq_len - L_max

            L_prime = int(L_max * rate)
            start_pos = torch.randint(min_start_pos, seq_len - L_prime + 1, (1,)).item()

            # 选取的片段给第一份
            user_mask_1 = user_mask[start_pos:start_pos + L_prime]
            user_index_1 = user_index[start_pos:start_pos + L_prime]

            # 第二份把这段 mask 掉
            user_mask_2 = user_mask.clone()
            user_index_2 = user_index.clone()
            user_mask_2[start_pos:start_pos + L_prime] = 0
            user_index_2[start_pos:start_pos + L_prime] = 0

            # 如果需要对齐长短
            pad_len = seq_len - L_prime
            user_index_1_padded = torch.cat([
                user_index_1, 
                torch.zeros(pad_len, dtype=user_index.dtype, device=user_index.device)
            ], dim=0)[:seq_len]

            user_mask_1_padded = torch.cat([
                user_mask_1,
                torch.zeros(pad_len, dtype=user_mask.dtype, device=user_mask.device)
            ], dim=0)[:seq_len]

            index_1_list.append(user_index_1_padded)
            mask_1_list.append(user_mask_1_padded)
            index_2_list.append(user_index_2)
            mask_2_list.append(user_mask_2)

        index_1 = torch.stack(index_1_list, dim=0)
        mask_1  = torch.stack(mask_1_list,  dim=0)
        index_2 = torch.stack(index_2_list, dim=0)
        mask_2  = torch.stack(mask_2_list,  dim=0)

        return index_1, mask_1, index_2, mask_2
    
    def argumentation_forward_loss(self, interaction_list, interaction_mask, rate, arg_type):
        index_1, mask_1, index_2, mask_2 = self.gen_argumentation(interaction_list, interaction_mask, rate, arg_type)
        input_embs_1 = self.item_emb(index_1)
        input_embs_2 = self.item_emb(index_2)
        # Prediction vector BxD
        prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
        prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]
        
        info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)
        
        return info_nce_loss.mean()
        
        # num_masked_1 = (mask_1[:, -L_max:] == 1).sum(dim=-1)
        # num_masked_2 = (mask_1[:, -L_max:] == 1).sum(dim=-1)
        # total_masked = num_masked_1 + num_masked_2
        
        # weight = (total_masked) / (2 * L_max)
        
        # return (info_nce_loss * weight).mean()
    
    
    # def gen_argumentation(self, interaction_list, interaction_mask, rate, arg_type):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])[:, :-1]
    #     log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])[:, :-1]
    #     non_zero_counts = log_mask.sum(dim=1)
    #     L_max = int(non_zero_counts.max().item())
    #     min_start_pos = int(log_mask.size(1) - L_max)
        
    #     if arg_type == "crop":
    #         L_prime = int(L_max * (1-rate))  # Calculate L'
    #         # Ensure starting positions are valid
    #         start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime + 1, (1,)).item()
    #         start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime + 1, (1,)).item()
    #         mask_1 = log_mask[:, start_pos_1:start_pos_1 + L_prime]
    #         mask_2 = log_mask[:, start_pos_2:start_pos_2 + L_prime]
    #         index_1 = log_index[:, start_pos_1:start_pos_1 + L_prime]
    #         index_2 = log_index[:, start_pos_2:start_pos_2 + L_prime]
    #     elif arg_type == "mask":
    #         # Generate the number of positions to mask
    #         mask_num = int(L_max * rate)
    #         valid_positions = torch.arange(min_start_pos, log_mask.size(1))
    #         # Randomly select positions to mask, shared across the batch
    #         positions_1 = valid_positions[torch.randperm(len(valid_positions))[:mask_num]]
    #         positions_2 = valid_positions[torch.randperm(len(valid_positions))[:mask_num]]
    #         index_1 = log_index.clone()
    #         index_2 = log_index.clone()
    #         index_1[:, positions_1] = 0
    #         index_2[:, positions_2] = 0
    #         mask_1 = log_mask.clone()
    #         mask_2 = log_mask.clone()
    #         mask_1[:, positions_1] = 0
    #         mask_2[:, positions_2] = 0
    #     elif arg_type == "reorder":
    #         L_prime = int(L_max * rate)  # Calculate L'
    #         # Ensure starting positions are valid
    #         start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime + 1, (1,)).item()
    #         start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime + 1, (1,)).item()
    #         index_1 = log_index.clone()
    #         index_2 = log_index.clone()
    #         # Indices of the segment to reorder
    #         indices_1 = torch.arange(start_pos_1, start_pos_1 + L_prime)
    #         indices_2 = torch.arange(start_pos_2, start_pos_2 + L_prime)
    #         # Generate random permutations
    #         perm_indices_1 = indices_1[torch.randperm(L_prime)]
    #         perm_indices_2 = indices_2[torch.randperm(L_prime)]
    #         # Apply the permutation, shared across the batch
    #         index_1[:, indices_1] = index_1[:, perm_indices_1]
    #         index_2[:, indices_2] = index_2[:, perm_indices_2]
    #         # mask_1 = log_mask
    #         # mask_2 = log_mask
    #         mask_1[:, indices_1] = mask_1[:, perm_indices_1]
    #         mask_2[:, indices_2] = mask_2[:, perm_indices_2]
    #     elif arg_type == "insert":
    #         insert_num = int(L_max * rate)
    #         num_items = self.item_emb.weight.size(0)
    #         valid_positions = torch.arange(min_start_pos, log_mask.size(1) + 1, device=log_index.device)
    #         # 随机挑选插入位置，整个批次共享
    #         positions_1 = valid_positions[torch.randperm(len(valid_positions))[:insert_num]]
    #         positions_2 = valid_positions[torch.randperm(len(valid_positions))[:insert_num]]
    #         positions_1, _ = positions_1.sort()
    #         positions_2, _ = positions_2.sort()
    #         # 随机生成要插入的 item ID，整个批次共享
    #         random_items_1 = torch.randint(1, num_items, (insert_num,), device=log_index.device)
    #         random_items_2 = torch.randint(1, num_items, (insert_num,), device=log_index.device)
            
    #         # 在每个序列中直接插入，整个批次操作相同的位置和 item
    #         index_1 = []
    #         index_2 = []
    #         mask_1 = []
    #         mask_2 = []
    #         for seq_idx in range(log_index.size(0)):
    #             seq = log_index[seq_idx].tolist()
    #             mask_seq = log_mask[seq_idx].tolist()
    #             # 插入操作（第一个序列）
    #             for idx, pos in enumerate(positions_1):
    #                 seq.insert(pos.item(), random_items_1[idx].item())
    #                 mask_seq.insert(pos.item(), 1)
    #             # 截断或填充到原始序列长度
    #             seq = seq[:log_index.size(1)]
    #             mask_seq = mask_seq[:log_mask.size(1)]
    #             index_1.append(seq)
    #             mask_1.append(mask_seq)
    #             # 插入操作（第二个序列）
    #             seq = log_index[seq_idx].tolist()
    #             mask_seq = log_mask[seq_idx].tolist()
    #             for idx, pos in enumerate(positions_2):
    #                 seq.insert(pos.item(), random_items_2[idx].item())
    #                 mask_seq.insert(pos.item(), 1)
    #             seq = seq[:log_index.size(1)]
    #             mask_seq = mask_seq[:log_mask.size(1)]
    #             index_2.append(seq)
    #             mask_2.append(mask_seq)
    #         index_1 = torch.LongTensor(index_1).to(self.config["device"])
    #         index_2 = torch.LongTensor(index_2).to(self.config["device"])
    #         mask_1 = torch.FloatTensor(mask_1).to(self.config["device"])
    #         mask_2 = torch.FloatTensor(mask_2).to(self.config["device"])
    #     elif arg_type == "substitute":
    #         sub_num = int(L_max * rate)
    #         valid_positions = torch.arange(min_start_pos, log_mask.size(1))
    #         # Randomly select positions to substitute, shared across the batch
    #         positions_1 = valid_positions[torch.randperm(len(valid_positions))[:sub_num]]
    #         positions_2 = valid_positions[torch.randperm(len(valid_positions))[:sub_num]]
    #         num_items = self.item_emb.weight.size(0)
    #         random_items_1 = torch.randint(1, num_items, (sub_num,), device=log_index.device)
    #         random_items_2 = torch.randint(1, num_items, (sub_num,), device=log_index.device)
    #         index_1 = log_index.clone()
    #         index_2 = log_index.clone()
    #         index_1[:, positions_1] = random_items_1.unsqueeze(0)
    #         index_2[:, positions_2] = random_items_2.unsqueeze(0)
    #         mask_1 = log_mask
    #         mask_2 = log_mask
    #     elif arg_type == "predict":
    #         L_prime = int(L_max * rate)
    #         start_pos = torch.randint(min_start_pos, log_mask.size(1) - L_prime + 1, (1,)).item()
    #         mask_1 = log_mask[:, start_pos:start_pos + L_prime]
    #         index_1 = log_index[:, start_pos:start_pos + L_prime]
    #         mask_2 = log_mask.clone()
    #         index_2 = log_index.clone()
    #         mask_2[:, start_pos:start_pos + L_prime] = 0
    #         index_2[:, start_pos:start_pos + L_prime] = 0   
    #     return index_1, mask_1, index_2, mask_2, L_max
    
    # def argumentation_forward_loss(self, interaction_list, interaction_mask, rate, arg_type):
    #     index_1, mask_1, index_2, mask_2, L_max = self.gen_argumentation(interaction_list, interaction_mask, rate, arg_type)
    #     input_embs_1 = self.item_emb(index_1)
    #     input_embs_2 = self.item_emb(index_2)
    #     # Prediction vector BxD
    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]
        
    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)
        
    #     num_masked_1 = (mask_1[:, -L_max:] == 1).sum(dim=-1)
    #     num_masked_2 = (mask_1[:, -L_max:] == 1).sum(dim=-1)
    #     total_masked = num_masked_1 + num_masked_2
        
    #     weight = (total_masked) / (2 * L_max)
        
    #     return (info_nce_loss * weight).mean()


    
    
    # # 输入 interaction_list(batch 内所有用户交互过的商品 ID，维度 BXL)，interaction_mask (batch 内所有用户的 MASK，01矩阵，0表示对应 interaction_list 是 padding，1表示对应位置是交互商品，维度 BXL)，rate 生成数据增强的扰动率,arg_type 生成的类型
    # def gen_argumentation(self, interaction_list, interaction_mask, rate, arg_type):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])
    #     log_index = torch.LongTensor(np.array(interaction_list)).to(self.config["device"])
    #     non_zero_counts = log_mask.sum(dim=1)
    #     # 计算可以选择的最小起始位置
    #     min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())
    #     if arg_type == "crop":
    #         L_prime = int(non_zero_counts.max().item() * rate)  # 计算L'
    #         # 确保起始位置大于 min_start_pos
    #         start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #         start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #         mask_1 = log_mask[:, start_pos_1:start_pos_1 + L_prime]
    #         mask_2 = log_mask[:, start_pos_2:start_pos_2 + L_prime]
    #         index_1 = log_index[:, start_pos_1:start_pos_1 + L_prime]
    #         index_2 = log_index[:, start_pos_2:start_pos_2 + L_prime]
    #     elif arg_type == "mask":
    #         # TODO: 1. 随机生成 L_prime = int(non_zero_counts.max().item() * rate) 个 position 两次；2. 将 log_index 中对应位置设置为 0，mask不需要修改
    #         pass
    #     elif arg_type == "reorder":
    #         L_prime = int(non_zero_counts.max().item() * rate)  # 计算L'
    #         # 确保起始位置大于 min_start_pos
    #         start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #         start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #         # TODO: 将 start_pos_1， start_pos_2 开始长度为 L_prime 的片段乱序，生成对应的 index_1, mask_1, index_2, mask_2 
    #         pass
    #     elif arg_type == "insert":
    #         insert_num = int(non_zero_counts * rate)
    #         # TODO: 1. 随机挑选 insert_num 个 1-self.item_emb.weight.size(0) 之间的 index 两次，2.分别随机插入到 log_index 中并生成对应的 mask
    #         pass
    #     elif arg_type == "substitute":
    #         sub_num = int(non_zero_counts * rate)
    #         # TODO: 1. 随机挑选 insert_num 个 1-self.item_emb.weight.size(0) 之间的 index 两次，2.分别随机替换到 log_index 中并生成对应的 mask
    #         pass
    #     elif arg_type == "predict":
    #         L_prime = int(non_zero_counts.max().item() * rate)
    #         start_pos = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #         mask_1 = log_mask[:, start_pos:start_pos + L_prime]
    #         index_1 = log_index[:, start_pos:start_pos + L_prime]
    #         mask_2 = log_mask
    #         mask_2[:, start_pos:start_pos + L_prime] = 0
    #         index_2[:, start_pos:start_pos + L_prime] = 0   
        
    #     return index_1, mask_1, index_2, mask_2
    
    # def argumentation_forward_loss(self, index_1, mask_1, index_2, mask_2):
    #     input_embs_1 = self.item_emb(index_1)
    #     input_embs_2 = self.item_emb(index_2)
    #     # prediction vector BxD
    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]
        
    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)
        
    #     return info_nce_loss
        
    
    # def crop_forward_loss(self, interaction_list, interaction_mask, rate=0.6):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"]) # B x L
    #     input_embs_all = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"])) # B x L x D

    #     non_zero_counts = log_mask.sum(dim=1)
    #     L_prime = int(non_zero_counts.max().item() * rate)  # 计算L'

    #     # 计算可以选择的最小起始位置
    #     min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())

    #     # 确保起始位置大于 min_start_pos
    #     start_pos_1 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()
    #     start_pos_2 = torch.randint(min_start_pos, log_mask.size(1) - L_prime, (1,)).item()

    #     # 从 input_embs_all 中抽取子序列
    #     input_embs_1 = input_embs_all[:, start_pos_1:start_pos_1 + L_prime, :]
    #     input_embs_2 = input_embs_all[:, start_pos_2:start_pos_2 + L_prime, :]

    #     # 获取对应的掩码
    #     mask_1 = log_mask[:, start_pos_1:start_pos_1 + L_prime]
    #     mask_2 = log_mask[:, start_pos_2:start_pos_2 + L_prime]

    #     # prediction vector BxD
    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]
        
    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

    #     return info_nce_loss
    
    
    # def mask_forward_loss(self, interaction_list, interaction_mask, rate=0.3):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
    #     input_embs_1 = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))
    #     input_embs_2 = input_embs_1.clone()

    #     non_zero_counts = log_mask.sum(dim=1)
    #     min_start_pos = int(log_mask.size(1) - non_zero_counts.max().item())
    #     positions = torch.arange(min_start_pos, log_mask.size(1)).to(self.config["device"])  # 从 min_start_pos 到 L-1 的位置

    #     num_to_mask = max(1, int((positions.numel()) * rate))  # 计算需要 Mask 的位置数量
    #     if num_to_mask > positions.size(0):
    #         num_to_mask = positions.size(0)

    #     # 随机选择要 Mask 的位置
    #     mask_idx_1 = positions[torch.randperm(positions.size(0))[:num_to_mask]]
    #     mask_idx_2 = positions[torch.randperm(positions.size(0))[:num_to_mask]]

    #     # 在所有序列的相同位置进行 Mask
    #     input_embs_1[:, mask_idx_1] = self.item_emb.weight[0]  # 使用 padding
    #     input_embs_2[:, mask_idx_2] = self.item_emb.weight[0]  # 使用 padding

    #     # 计算编码
    #     prec_vec_org = self.user_encoder(input_embs_1, log_mask, self.config["device"])[:, -1, :]
    #     prec_vec_all = self.user_encoder(input_embs_2, log_mask, self.config["device"])[:, -1, :]

    #     # 计算 InfoNCE 损失
    #     info_nce_loss = compute_info_nce_loss(prec_vec_org, prec_vec_all)

    #     return info_nce_loss
    
    
    # def insert_forward_loss(self, interaction_list, interaction_mask, insert_num):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
    #     input_embs_all = self.item_emb(
    #         torch.LongTensor(np.array(interaction_list)).to(self.config["device"])
    #     )  # B x L x D

    #     B, L, D = input_embs_all.size()
    #     num_items = self.item_emb.weight.size(0)

    #     # 随机从 self.item_emb 中挑选 insert_num 个商品的 embedding，重复两次
    #     insert_item_indices_1 = torch.randint(1, num_items, (insert_num,)).to(self.config["device"])
    #     insert_item_indices_2 = torch.randint(1, num_items, (insert_num,)).to(self.config["device"])
    #     insert_item_emb_1 = self.item_emb(insert_item_indices_1)  # insert_num x D
    #     insert_item_emb_2 = self.item_emb(insert_item_indices_2)  # insert_num x D

    #     non_zero_counts = log_mask.sum(dim=1)
    #     B, L = log_mask.size()
    #     min_start_pos = int(L - non_zero_counts.max().item())
    #     positions = torch.arange(min_start_pos, L + insert_num).to(self.config["device"])  # 从 min_start_pos 到 L + insert_num - 1

    #     if insert_num > positions.size(0):
    #         insert_num = positions.size(0)

    #     # 随机选择插入位置
    #     positions = positions[torch.randperm(positions.size(0))[:insert_num]]

    #     # 扩充输入嵌入和掩码以适应插入
    #     new_length = L + insert_num
    #     input_embs_1 = torch.zeros(B, new_length, D).to(self.config["device"])
    #     input_embs_2 = torch.zeros(B, new_length, D).to(self.config["device"])
    #     mask_1 = torch.zeros(B, new_length).to(self.config["device"])
    #     mask_2 = torch.zeros(B, new_length).to(self.config["device"])

    #     for i in range(B):
    #         emb_i = input_embs_all[i]
    #         mask_i = log_mask[i]

    #         emb_new_1, mask_new_1 = self.insert_embeddings_shared(
    #             emb_i, mask_i, insert_item_emb_1, positions, new_length
    #         )
    #         input_embs_1[i] = emb_new_1
    #         mask_1[i] = mask_new_1

    #         emb_new_2, mask_new_2 = self.insert_embeddings_shared(
    #             emb_i, mask_i, insert_item_emb_2, positions, new_length
    #         )
    #         input_embs_2[i] = emb_new_2
    #         mask_2[i] = mask_new_2

    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

    #     return info_nce_loss

    # def insert_embeddings_shared(self, emb_i, mask_i, emb_insert, pos_insert, new_length):
    #     L, D = emb_i.size()
    #     insert_num = emb_insert.size(0)
    #     emb_new = torch.zeros(new_length, D).to(self.config["device"])
    #     mask_new = torch.zeros(new_length).to(self.config["device"])

    #     idx_original = 0
    #     idx_insert = 0

    #     # 标记插入位置
    #     indicator = torch.zeros(new_length).to(self.config["device"])
    #     indicator[pos_insert.long()] = 1

    #     for pos in range(new_length):
    #         if idx_insert < insert_num and indicator[pos] == 1:
    #             # 插入嵌入
    #             emb_new[pos] = emb_insert[idx_insert]
    #             mask_new[pos] = 1.0
    #             idx_insert += 1
    #         else:
    #             if idx_original < L:
    #                 emb_new[pos] = emb_i[idx_original]
    #                 mask_new[pos] = mask_i[idx_original]
    #                 idx_original += 1
    #             else:
    #                 break
    #     return emb_new, mask_new
    
    
    # def substitute_forward_loss(self, interaction_list, interaction_mask, insert_num):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
    #     input_embs_all = self.item_emb(
    #         torch.LongTensor(np.array(interaction_list)).to(self.config["device"])
    #     )  # B x L x D

    #     B, L, D = input_embs_all.size()
    #     num_items = self.item_emb.weight.size(0)

    #     # 随机从 self.item_emb 中挑选 insert_num 个商品的 embedding，重复两次
    #     substitute_item_indices_1 = torch.randint(1, num_items, (insert_num,)).to(self.config["device"])
    #     substitute_item_indices_2 = torch.randint(1, num_items, (insert_num,)).to(self.config["device"])
    #     substitute_item_emb_1 = self.item_emb(substitute_item_indices_1)  # insert_num x D
    #     substitute_item_emb_2 = self.item_emb(substitute_item_indices_2)  # insert_num x D

    #     non_zero_counts = log_mask.sum(dim=1)
    #     B, L = log_mask.size()
    #     min_start_pos = int(L - non_zero_counts.max().item())
    #     positions = torch.arange(min_start_pos, L).to(self.config["device"])  # 从 min_start_pos 到 L-1 的位置

    #     if insert_num > positions.size(0):
    #         insert_num = positions.size(0)

    #     # 随机选择替换位置
    #     substitute_positions = positions[torch.randperm(positions.size(0))[:insert_num]]

    #     input_embs_1 = input_embs_all.clone()
    #     input_embs_2 = input_embs_all.clone()
    #     mask_1 = log_mask.clone()
    #     mask_2 = log_mask.clone()

    #     # 在所有序列的相同位置进行替换
    #     input_embs_1[:, substitute_positions, :] = substitute_item_emb_1
    #     input_embs_2[:, substitute_positions, :] = substitute_item_emb_2

    #     # 对于替换位置，如果原本 `log_mask` 为 0，需要将其设置为 1
    #     mask_1[:, substitute_positions] = 1.0
    #     mask_2[:, substitute_positions] = 1.0

    #     prec_vec_1 = self.user_encoder(input_embs_1, mask_1, self.config["device"])[:, -1, :]
    #     prec_vec_2 = self.user_encoder(input_embs_2, mask_2, self.config["device"])[:, -1, :]

    #     info_nce_loss = compute_info_nce_loss(prec_vec_1, prec_vec_2)

    #     return info_nce_loss
    
    
    # def maskpre_forward_loss(self, interaction_list, interaction_mask):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
    #     input_embs_1 = self.item_emb(torch.tensor(interaction_list, dtype=torch.long).to(self.config["device"]))  # B x L x D
    #     input_embs_2 = input_embs_1.clone()

    #     non_zero_counts = log_mask.sum(dim=1)
    #     B, L = log_mask.size()
    #     min_start_pos = int(L - non_zero_counts.max().item())
    #     positions = torch.arange(min_start_pos, L).to(self.config["device"])  # 从 min_start_pos 到 L-1 的位置

    #     # 随机选择一个位置进行 Mask
    #     if positions.numel() == 0:
    #         raise ValueError("没有可用的位置进行 Mask。")
    #     mask_idx = positions[torch.randperm(positions.size(0))[:1]]

    #     # 保存被 Mask 位置的原始嵌入
    #     target_vecs = []
    #     for i in range(B):
    #         if log_mask[i, mask_idx].item() == 1:
    #             target_vecs.append(input_embs_1[i, mask_idx, :])
    #         else:
    #             # 如果该位置在该序列中无效，用零向量代替
    #             target_vecs.append(torch.zeros(1, input_embs_1.size(2)).to(self.config["device"]))
    #     target_vec = torch.cat(target_vecs, dim=0).squeeze(1)  # B x D

    #     # 在所有序列的相同位置进行 Mask
    #     input_embs_2[:, mask_idx, :] = self.item_emb.weight[0]  # 使用 padding

    #     # 计算编码
    #     prec_vec_all = self.user_encoder(input_embs_2, log_mask, self.config["device"])

    #     # 提取被 Mask 位置的编码
    #     prec_vecs = []
    #     for i in range(B):
    #         if log_mask[i, mask_idx].item() == 1:
    #             prec_vecs.append(prec_vec_all[i, mask_idx, :])
    #         else:
    #             # 如果该位置在该序列中无效，用零向量代替
    #             prec_vecs.append(torch.zeros(1, prec_vec_all.size(2)).to(self.config["device"]))
    #     prec_vec = torch.cat(prec_vecs, dim=0).squeeze(1)  # B x D

    #     # 计算 InfoNCE 损失
    #     info_nce_loss = compute_info_nce_loss(prec_vec, target_vec)

    #     return info_nce_loss
    
    
    # def maskpreseg_forward_loss(self, interaction_list, interaction_mask, rate=0.3):
    #     log_mask = torch.FloatTensor(interaction_mask).to(self.config["device"])  # B x L
    #     input_embs_1 = self.item_emb(torch.LongTensor(np.array(interaction_list)).to(self.config["device"]))  # B x L x D
    #     input_embs_2 = input_embs_1.clone()

    #     non_zero_counts = log_mask.sum(dim=1)
    #     B, L = log_mask.size()
    #     min_start_pos = int(L - non_zero_counts.max().item())
    #     positions = torch.arange(min_start_pos, L).to(self.config["device"])  # 从 min_start_pos 到 L-1 的位置

    #     num_to_mask = max(1, int((positions.numel()) * rate))
    #     if num_to_mask > positions.size(0):
    #         num_to_mask = positions.size(0)

    #     if positions.numel() < num_to_mask:
    #         raise ValueError("没有足够的位置进行连续的 Mask。")

    #     # 选择一个连续的片段进行 Mask
    #     start_idx = torch.randint(0, positions.numel() - num_to_mask + 1, (1,)).item()
    #     mask_idx = positions[start_idx:start_idx + num_to_mask]

    #     # 保存被 Mask 位置的原始嵌入的平均值
    #     target_vecs = []
    #     for i in range(B):
    #         valid_mask = log_mask[i, mask_idx] == 1
    #         if valid_mask.any():
    #             target_vecs.append(input_embs_1[i, mask_idx[valid_mask], :].mean(dim=0, keepdim=True))
    #         else:
    #             # 如果没有有效的位置，用零向量代替
    #             target_vecs.append(torch.zeros(1, input_embs_1.size(2)).to(self.config["device"]))
    #     target_vec = torch.cat(target_vecs, dim=0)  # B x D

    #     # 在所有序列的相同位置进行 Mask
    #     input_embs_2[:, mask_idx, :] = self.item_emb.weight[0]  # 使用 padding

    #     # 计算编码
    #     prec_vec_all = self.user_encoder(input_embs_2, log_mask, self.config["device"])

    #     # 提取并平均被 Mask 位置的编码
    #     prec_vecs = []
    #     for i in range(B):
    #         valid_mask = log_mask[i, mask_idx] == 1
    #         if valid_mask.any():
    #             prec_vecs.append(prec_vec_all[i, mask_idx[valid_mask], :].mean(dim=0, keepdim=True))
    #         else:
    #             # 如果没有有效的位置，用零向量代替
    #             prec_vecs.append(torch.zeros(1, prec_vec_all.size(2)).to(self.config["device"]))
    #     prec_vec = torch.cat(prec_vecs, dim=0)  # B x D

    #     # 计算 InfoNCE 损失
    #     info_nce_loss = compute_info_nce_loss(prec_vec, target_vec)

    #     return info_nce_loss




