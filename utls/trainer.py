import json
import os
import pickle
import time
import numpy as np
import torch
import torch.optim as optim
import random
from torch.utils.data import DataLoader
from datetime import datetime
import torch.nn.functional as F
from utls.mydataset import SASDataset
from backbone_methods.SASrec.model import BasicSASrec, AdaptiveSSLSASrec

from model.Adaptive import AdaptiveSSL


class BasicTrainer:
    def __init__(self, trainer_config) -> None:
        self.config = trainer_config
        self.device = trainer_config['device']
        self.n_epochs = trainer_config['n_epochs']
        self.min_epochs = trainer_config['min_epochs']
        self.max_patience = trainer_config.get('patience', 50)
        self.val_interval = trainer_config.get('val_interval', 1)
    
    def _create_dataset(self, path):
        raise NotImplementedError
    
    def _create_dataloader(self):
        self.dataloader = DataLoader(self.dataset, batch_size=self.config["batch_size"], shuffle=True)

    def _create_model(self):
        raise NotImplementedError
    
    def _create_opt(self):
        raise NotImplementedError

    def _train_epoch(self, epoch):
        raise NotImplementedError
    
    def _eval_model(self, epoch):
        raise NotImplementedError

    def _save_model(self, best_model_path):
        raise NotImplementedError
    
    def _load_model(self, best_model_path):
        raise NotImplementedError

    def train(self, path=None):
        patience = self.config["patience"]
        best_metrics = -1
        
        best_model_path = f"{self.config['checkpoints']}/{self.config['model']}/{self.config['dataset']}" if self.config["method"] == None else f"{self.config['checkpoints']}/{self.config['model']}_{self.config['method']}/{self.config['dataset']}"
        if self.config["main_file"] != "":
            best_model_path = os.path.join(best_model_path, self.config["main_file"])
        if path is not None:
            best_model_path = path
        if not os.path.exists(best_model_path):
            os.makedirs(best_model_path, exist_ok=True)
        best_model_path = os.path.join(best_model_path, f"{self.config['noise']}_{self.config['seed']}.pth")

        self.update_flag = False
        for epoch in range(self.n_epochs):
            self._train_epoch(epoch)
            if (epoch + 1) % self.config["val_interval"] == 0:
                metrics_list, _ = self._eval_model(epoch)
                metrics = metrics_list[-1]
                if (epoch + 1) >= self.config["min_epochs"]:
                    if metrics > best_metrics:
                        best_metrics = metrics
                        # Save the best model
                        self._save_model(best_model_path)
                        patience = self.config["patience"]
                    else:
                        patience -= self.config["val_interval"]
                        if patience <= 0:
                            print('Early stopping!')
                            break

        if best_metrics == -1:
            self._save_model(best_model_path)
        self._load_model(best_model_path)
        # Test
        avg_hr, avg_ndcg = self._eval_model(eval_type='test')

        return avg_hr, avg_ndcg


class SASrecTrainer(BasicTrainer):
    def __init__(self, trainer_config) -> None:
        super().__init__(trainer_config)

        self._create_dataset(f"data/{trainer_config['dataset']}")
        self._create_dataloader()
        self._create_model()
        self._create_opt()

    def _create_dataset(self, path):
        self.dataset = SASDataset(path, self.config, max_len=self.config["max_interaction"])
    
    def _create_dataloader(self):
        return super()._create_dataloader()

    def _create_model(self):
        self.config["model_config"]["n_users"] = self.dataset.n_users
        self.config["model_config"]["n_items"] = self.dataset.n_items
        self.model = BasicSASrec(self.config["model_config"]).to(self.device)

        if torch.cuda.is_available() and self.config["use_gpu"]:
            self.model.cuda()
    
    def _create_opt(self):
        self.opt = optim.AdamW(self.model.parameters(), lr=self.config["lr"], weight_decay=self.config["weight_decay"])
        self.bce_criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
        

    def _train_epoch(self, epoch):
        start_t = time.time()
        epoch_loss = 0

        for batch_data in self.dataloader:
            self.opt.zero_grad()
            self.model.train()
            seq, mask, neg = self.dataset.get_train_batch(batch_data)
            predict_emb, target_pos_embs, target_neg_embs = self.model(seq, mask, neg)
            pos_logits = (predict_emb * target_pos_embs).sum(-1)
            neg_logits = (predict_emb * target_neg_embs).sum(-1)
            loss = self._get_rec_loss(pos_logits, neg_logits, mask)
            loss.backward()
            self.opt.step()
            epoch_loss += loss.item()
             
        end_t = time.time()
        loss_text = f"Epoch {epoch}: Rec Loss: {epoch_loss / len(self.dataloader):.4f}"
        print(loss_text + f", Time: {end_t-start_t:.2f}")

    def _eval_rec(self, seq, mask, pos):
        self.model.eval()
        all_idx = list(range(self.dataset.n_items + 1))
        with torch.no_grad():
            all_logits = self.model.predict(seq, mask, all_idx)
        
        for i in range(all_logits.size(0)):
            all_logits[i, seq[i]] = float('-inf')
        
        all_logits = all_logits[:, 1:]

        hr_list = [0 for _ in self.config["rec_top_k"]]
        ndcg_list = [0 for _ in self.config["rec_top_k"]]

    
        _, sorted_indices = all_logits.sort(dim=1, descending=True)
        
        for user_idx, item_idx in enumerate(pos):
            rank = (sorted_indices[user_idx] == item_idx - 1).nonzero().item() + 1
            for idx, k in enumerate(self.config["rec_top_k"]):
                if rank <= k:
                    hr_list[idx] += 1
                    ndcg_list[idx] += 1 / np.log2(rank + 1)


        return hr_list, ndcg_list

    def _eval_model(self, epoch=0, eval_type='val'):
        self.model.eval()

        hr_all_list = [0 for _ in self.config["rec_top_k"]]
        ndcg_all_list = [0 for _ in self.config["rec_top_k"]]

        for batch_data in self.dataloader:
            if eval_type == 'val':
                seq, mask, pos = self.dataset.get_val_batch(batch_data)
            else:
                seq, mask, pos = self.dataset.get_test_batch(batch_data)

            hr_list, ndcg_list = self._eval_rec(seq, mask, pos)

            hr_all_list = [hr + hr_b for hr, hr_b in zip(hr_all_list, hr_list)]
            ndcg_all_list = [ndcg + ndcg_b for ndcg, ndcg_b in zip(ndcg_all_list, ndcg_list)]

        avg_hr = [hr / self.dataset.n_users for hr in hr_all_list]
        avg_ndcg = [ndcg / self.dataset.n_users for ndcg in ndcg_all_list]


        epoch_text = f"at Epoch {epoch}" if eval_type == 'val' else ""

        self._print_performance("Recommendation Performance" + epoch_text, ("HR", "NDCG"), avg_hr, avg_ndcg, self.config["rec_top_k"])
    
        return avg_hr, avg_ndcg


    def _print_performance(self, title, metrics, m1_list, m2_list, top_k_list):
        out_text = f"{title}:"
        for i, k in enumerate(top_k_list):
            out_text += f"\n{metrics[0]}@{k}: {m1_list[i]:.4f}, {metrics[1]}@{k}: {m2_list[i]:.4f};"
        print(out_text)

   
    def _save_model(self, best_model_path):
        torch.save({
            'SASrec': self.model.state_dict(),
        }, best_model_path)
    
    def _load_model(self, best_model_path):
        checkpoint = torch.load(best_model_path)
        self.model.load_state_dict(checkpoint['SASrec'])

    def _get_rec_loss(self, pos_logits, neg_logits, mask):
        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.device), torch.zeros(neg_logits.shape, device=self.device)
        indices = torch.where(torch.FloatTensor(mask)[:,:-1] != 0)
        weighted_pos_loss = self.bce_criterion(pos_logits[indices], pos_labels[indices]).mean()
        weighted_neg_loss = self.bce_criterion(neg_logits[indices], neg_labels[indices]).mean()

        return weighted_pos_loss + weighted_neg_loss
    

class AdaptiveSSL4SASrecTrainer(SASrecTrainer):
    def __init__(self, trainer_config):
        super().__init__(trainer_config)
        self.ssl_cache = [() for _ in range(self.dataset.n_users)]


    def _create_model(self):
        self.config["model_config"]["n_users"] = self.dataset.n_users
        self.config["model_config"]["n_items"] = self.dataset.n_items
        self.model = AdaptiveSSLSASrec(self.config["model_config"]).to(self.device)
        self.ssl = AdaptiveSSL(self.config["model_config"]["denoise_config"]).to(self.device)
        if torch.cuda.is_available() and self.config["use_gpu"]:
            self.model.cuda()
            self.ssl.cuda()
    
    def _create_opt(self):
        self.opt = optim.AdamW(self.model.parameters(), lr=self.config["lr"], weight_decay=self.config["weight_decay"])
        self.ssl_opt = optim.AdamW(self.ssl.parameters(), lr=0.01, weight_decay=0.01)
        
        self.bce_criterion = torch.nn.BCEWithLogitsLoss(reduction='none')


    def _train_epoch(self, epoch):
        epoch_time = 0
        epoch_loss = 0
        
        update_cnt = 0
        
        self.final_ssl = []
        
        for batch_data in self.dataloader:
            batch_start = time.time()
            self.opt.zero_grad()
            self.model.train()
            seq, mask, neg = self.dataset.get_train_batch(batch_data)
            predict_emb, target_pos_embs, target_neg_embs = self.model(seq, mask, neg)
            pos_logits = (predict_emb * target_pos_embs).sum(-1)
            neg_logits = (predict_emb * target_neg_embs).sum(-1)
            loss = self._get_rec_loss(pos_logits, neg_logits, mask)
            if epoch >= self.config["model_config"]["denoise_config"]["begin"] and self.ssl_cache:
                self.ssl.eval()
                candidate_indices = torch.randint(1, self.config["model_config"]["n_items"], (self.config["model_config"]["denoise_config"]["candidate_num"],))
                extended_interaction_list = torch.cat([torch.LongTensor(np.array(seq)), candidate_indices.unsqueeze(0).expand(len(seq), -1)], dim=1).to(self.config["device"])
                extended_mask = torch.cat([torch.FloatTensor(mask), torch.ones(len(mask), self.config["model_config"]["denoise_config"]["candidate_num"])], dim=1).to(self.config["device"])
                org_embs = self.model.get_seq_emb(extended_interaction_list)
                M_1, M_2, _ = self.ssl(org_embs, extended_mask)
                
                epoch_time += time.time() - batch_start
                t_cnt, M_1, M_2 = self.update_ssl(M_1, M_2, extended_mask)
                update_cnt += t_cnt
                batch_start = time.time()
                
                if t_cnt > 0 and (epoch + 1) % 10 == 0:
                    self.final_ssl.append(M_1.mean(dim=0).detach())
                
                loss += self.config["model_config"]["denoise_config"]["lambda"] * self.model.adaptiveSSL_forward_loss(
                    extended_interaction_list, extended_mask, M_1, M_2, len(seq[1])
                )
            loss.backward()
            self.opt.step()
            epoch_loss += loss.item()
            epoch_time += time.time() - batch_start
        
        loss_text = f"Epoch {epoch}: Rec Loss: {epoch_loss / len(self.dataloader):.4f}"
        
        if epoch >= self.config["model_config"]["denoise_config"]["begin"] and self.ssl_cache:
            loss_text += f"~~ Updating Percentage: {update_cnt / self.dataset.n_users:.4f}"
        
        print(loss_text + f", Time: {epoch_time:.2f}")
        
        
        if (epoch + 1) % 20 == 0 and self.final_ssl:
            ssl_tensor = torch.stack(self.final_ssl, dim=0)  # 转为 Tensor
            ssl_matrix = ssl_tensor.mean(dim=0).cpu().numpy()
            save_dir = os.path.join("log", "Games_epoch_0")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"epoch_{epoch}.pkl")
            with open(save_path, "wb") as f:
                pickle.dump(ssl_matrix, f)
        
        
        if epoch % self.config["model_config"]["denoise_config"]["interval"] == 0:
            print("SSL Epoch" + "-" * 50)
            cur_ndcg = 0
            for ssl_epoch in range(self.config["model_config"]["denoise_config"]["times"]):
                start_t = time.time()
                epoch_ssl_loss = 0
                epoch_rank_loss = 0
                epoch_trace = 0
                for batch_data in self.dataloader:
                    self.ssl_opt.zero_grad()
                    self.ssl.train()
                    self.model.eval()
                    seq, mask, neg = self.dataset.get_train_batch(batch_data)
                    candidate_indices = torch.randint(1, self.config["model_config"]["n_items"], (self.config["model_config"]["denoise_config"]["candidate_num"],))
                    extended_interaction_list = torch.cat([torch.LongTensor(np.array(seq)), candidate_indices.unsqueeze(0).expand(len(seq), -1)], dim=1).to(self.config["device"])
                    extended_mask = torch.cat([torch.FloatTensor(mask), torch.ones(len(mask), self.config["model_config"]["denoise_config"]["candidate_num"])], dim=1).to(self.config["device"])
                    org_embs = self.model.get_seq_emb(extended_interaction_list).detach()
                    M_1, M_2, trace_loss = self.ssl(org_embs, extended_mask)
                    ssl_loss = -1 * self.model.SSL_forward_loss(org_embs, extended_mask, M_1, M_2, len(seq[1]))
                    reg_loss, rank_loss = self.ssl.get_loss(M_1, M_2, extended_mask)
                    ssl_loss += self.config["model_config"]["denoise_config"]["lambda_reg"] * reg_loss +  self.config["model_config"]["denoise_config"]["lambda_rank"] * max(rank_loss, self.config["model_config"]["denoise_config"]["max_rank"])
                    ssl_loss += self.config["model_config"]["denoise_config"]["lambda_tra"] * (org_embs.size(1) - min(trace_loss, org_embs.size(1) * 0.85))
                    ssl_loss.backward()
                    self.ssl_opt.step()
                    epoch_ssl_loss += ssl_loss.item()
                    epoch_rank_loss += rank_loss.item()
                    epoch_trace += trace_loss.item()
                

                end_t = time.time()
                loss_text = f"SSL Epoch {ssl_epoch}: SSL Loss: {epoch_ssl_loss / len(self.dataloader):.4f}"
                print(loss_text + f", Time: {end_t-start_t:.2f}")
                epoch_rank_loss /= len(self.dataloader)
                epoch_trace /= len(self.dataloader)
                cur_ndcg = 1-epoch_rank_loss
                print(f"Avg. NDCG: {cur_ndcg:.4f}")
                print(f"Avg. Trace: {epoch_trace:.4f}")
            
            print("SSL Epoch End" + "-" * 46)


    def get_vali_ndcg(self, u_M1, u_M2, user_mask):
        valid_len = user_mask.sum().item()
        if valid_len == 0:
            return False

        L = int(valid_len) - self.config["model_config"]["denoise_config"]["candidate_num"]
        bnd = torch.arange(1, L + 1, device=u_M1.device).unsqueeze(1).expand(L, u_M1.shape[-1]).float()

        if self.config["model_config"]["denoise_config"]["candidate_num"] != 0:
            M_1 = u_M1[-(L + self.config["model_config"]["denoise_config"]["candidate_num"]): -self.config["model_config"]["denoise_config"]["candidate_num"], -(L + self.config["model_config"]["denoise_config"]["candidate_num"]): -self.config["model_config"]["denoise_config"]["candidate_num"]]
            M_2 = u_M2[-(L + self.config["model_config"]["denoise_config"]["candidate_num"]): -self.config["model_config"]["denoise_config"]["candidate_num"], -(L + self.config["model_config"]["denoise_config"]["candidate_num"]): -self.config["model_config"]["denoise_config"]["candidate_num"]]
        else:
            M_1 = u_M1[-L:, -L:]
            M_2 = u_M2[-L:, -L:]
        
        perturbed_1 = torch.matmul(M_1, bnd).mean(dim=1)
        perturbed_2 = torch.matmul(M_2, bnd).mean(dim=1)

        # 归一化
        perturbed_1 = (perturbed_1) / (L + 1e-6)
        perturbed_2 = (perturbed_2) / (L + 1e-6)

        pred_scores_1 = torch.flip(perturbed_1, dims=[0])
        pred_scores_2 = torch.flip(perturbed_2, dims=[0])

        dcg_1 = torch.sum((2 ** pred_scores_1 - 1) / torch.log2(torch.arange(2, L + 2, device=u_M1.device).float()))
        dcg_2 = torch.sum((2 ** pred_scores_2 - 1) / torch.log2(torch.arange(2, L + 2, device=u_M1.device).float()))

        offset = int(L * self.config["model_config"]["denoise_config"]["perturbation"])
        ideal_scores = torch.flip(torch.arange(1, L + 1 - offset, device=u_M1.device), dims=[0]).float()
        ideal_scores = ideal_scores / (L + 1e-6)
        min_dcg = torch.sum((2 ** ideal_scores - 1) / torch.log2(torch.arange(2, L + 2 - offset, device=u_M1.device).float()))
        
        if dcg_1.item() >= min_dcg.item() and dcg_2.item() >= min_dcg.item() and dcg_1.item() != dcg_2.item():
            return u_M1, u_M2, 1
        else:
            rand_M1, rand_M2 = self.generate_valid_permutation_pair(user_mask, 1-self.config["model_config"]["denoise_config"]["perturbation"])
            if dcg_1.item() < min_dcg.item() and dcg_2.item() < min_dcg.item():
                return rand_M1, rand_M2, 0
            elif dcg_1.item() < min_dcg.item():
                return u_M2, rand_M1, 1
            else:
                return u_M1, rand_M2, 1
            
        
    def update_ssl(self, M_1, M_2, mask_list):
        cnt = 0
        final_M1 = []
        final_M2 = []
        for idx, user_mask in enumerate(mask_list):
            user_mask = mask_list[idx]

            u_M1 = M_1[idx]
            u_M2 = M_2[idx]

            u_M1, u_M2, t_cnt = self.get_vali_ndcg(u_M1, u_M2, user_mask)
            final_M1.append(u_M1.detach())
            final_M2.append(u_M2.detach())
            cnt += t_cnt

        return cnt, torch.stack(final_M1, dim=0), torch.stack(final_M2, dim=0)

    def generate_valid_permutation_pair(self, user_mask, keep_ratio=0.9):
        N = user_mask.shape[0] - self.config["model_config"]["denoise_config"]["candidate_num"]
        device = user_mask.device

        valid_len = int(user_mask.sum().item()) - self.config["model_config"]["denoise_config"]["candidate_num"]
        pad_len = N - valid_len
        
        keep_len = int(keep_ratio * valid_len)

        if valid_len - keep_len < 1:
            keep_len = max(2, valid_len - 1)


        start_1 = torch.randint(pad_len, N - keep_len + 1, (1,)).item()
        start_2 = torch.randint(pad_len, N - keep_len + 1, (1,)).item()
        
        def build_perm(start_idx):
            eye = torch.eye(N + self.config["model_config"]["denoise_config"]["candidate_num"], device=device)
            keep_range = set(range(start_idx, start_idx + keep_len))
            for i in range(pad_len, N): 
                if i not in keep_range:
                    eye[i] = 0
            return eye

        return build_perm(start_1), build_perm(start_2)