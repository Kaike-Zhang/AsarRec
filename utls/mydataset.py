from collections import defaultdict
import csv
import datetime
import json
import os
import random
from typing import Counter
import numpy as np
import torch
import pickle
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from tqdm import tqdm


class BasicDataset(Dataset):
    def __init__(self, path, config, max_len=1000) -> None:
        super().__init__()
        self.path = path
        self.config = config
        self.max_len = max_len
        self.min_len = config["min_interaction"]

    def __len__(self):
        return self.n_users
    
    def __getitem__(self, index):
        return index
    
    def _load_org_data(self):
        '''
        data format:
        User ID; [Item IDs]
        '''
        with open(os.path.join(self.path, "data.json"), 'r') as f:
            users = json.load(f)

        valid_users = {user: items for user, items in users.items() if len(items) >= self.config['min_interaction']}

        user_mapping = {user: idx for idx, user in enumerate(valid_users.keys())}
        item_set = {item for items in valid_users.values() for item in items}
        item_mapping = {item: idx+1 for idx, item in enumerate(item_set)}

        user_item_dict = {user_mapping[user]: [item_mapping[item] for item in items] for user, items in valid_users.items()}

        
        for user, interaction in user_item_dict.items():
            user_item_dict[user] = interaction[-(self.max_len+3):]

        
        if not os.path.exists(os.path.join(self.path, "processed")): os.makedirs(f'{self.path}/processed', exist_ok=True)
        with open(os.path.join(self.path, f"processed/user_interactions_more_{self.config['min_interaction']}.pickle"), 'wb') as f:
            pickle.dump((user_item_dict, len(user_mapping), len(item_mapping), item_mapping), f)
        
        return user_item_dict, len(user_mapping), len(item_mapping), item_mapping

    def _add_noise(self, noise_ratio, add_p):
        if noise_ratio == 0.0:
            return
        for user, interaction in self.user_interactions.items():
            noisy = int(noise_ratio * (len(interaction)-2))
            if noisy > 0:
                for _ in range(noisy):
                    pos = random.randint(0, len(interaction) - 2)

                    own_add_p = add_p if len(interaction) < self.max_len else 0
                    own_add_p = own_add_p if len(interaction) > self.min_len else 1.0

                    if random.random() < own_add_p:
                        interaction.insert(pos, random.choice([item for item in range(1, self.n_items + 1) if item not in interaction]))
                    else:
                        interaction.pop(pos)
            self.user_interactions[user] = interaction

    def _load_data(self):
        if os.path.exists(os.path.join(self.path, f"processed/user_interactions_more_{self.config['min_interaction']}.pickle")):
            with open(os.path.join(self.path, f"processed/user_interactions_more_{self.config['min_interaction']}.pickle"), 'rb') as f:
                self.user_interactions, self.n_users, self.n_items, item_map = pickle.load(f)
        else:
            self.user_interactions, self.n_users, self.n_items, item_map = self._load_org_data()
        self._add_noise(self.config["noise"], self.config["add_p"])

    def _padding_list(self, list):
        emb_list_padded = [([0] * (self.max_len - len(sub_list)+1) + sub_list) for sub_list in list]
        mask_list = [([0] * (self.max_len - len(sub_list)+1) + [1] * len(sub_list)) for sub_list in list]

        return emb_list_padded, mask_list

    def get_train_batch(self, idx):
        raise NotImplementedError

    def get_val_batch(self, idx):
        raise NotImplementedError

    def get_test_batch(self, idx):
        raise NotImplementedError

    @staticmethod
    def collate_fn(samples):
        return samples

class SASDataset(BasicDataset):
    def __init__(self, path, config, max_len=1000) -> None:
        super().__init__(path, config, max_len)
        self._load_data()
        
        
    def get_train_batch(self, idx):
        idx = idx.squeeze().tolist()
        whole_item_set = set(range(1, self.n_items + 1))
        all_interaction_list = []
        neg_interaction_list = []
        
        user_ids = list(self.user_interactions.keys())
        for i in idx:
            user_id = user_ids[i]
            interaction_list = self.user_interactions[user_id]
            interaction_set = set(interaction_list)
            all_interaction_list.append(interaction_list[:-2])
            neg_samples = random.sample(whole_item_set - interaction_set, len(interaction_list[:-2]))
            neg_interaction_list.append(neg_samples)
        
        all_interaction_list, mask_list = self._padding_list(all_interaction_list)
        neg_interaction_list, _ = self._padding_list(neg_interaction_list)
        
        return all_interaction_list, mask_list, neg_interaction_list

    def get_val_batch(self, idx):
        idx = idx.squeeze().tolist()
        user_ids = list(self.user_interactions.keys())
        label_list = [self.user_interactions[user_ids[i]][-2] for i in idx]
        interaction_list = [self.user_interactions[user_ids[i]][-(self.max_len + 2):-2] for i in idx]
        interaction_list, mask_list = self._padding_list(interaction_list)
        
        return interaction_list, mask_list, label_list

    def get_test_batch(self, idx):
        idx = idx.squeeze().tolist()
        user_ids = list(self.user_interactions.keys())
        label_list = [self.user_interactions[user_ids[i]][-1] for i in idx]
        interaction_list = [self.user_interactions[user_ids[i]][-(self.max_len + 1):-1] for i in idx]
        interaction_list, mask_list = self._padding_list(interaction_list)
        
        return interaction_list, mask_list, label_list
