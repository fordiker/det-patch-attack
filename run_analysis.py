from core.attacks.utils import smoothmax, smoothmin
import os
import sys
import torch
import numpy as np
import pickle
import pandas as pd
from tqdm import tqdm


FILE_PATH = os.path.abspath(__file__)
ABS_PATH = os.path.dirname(FILE_PATH)
ROOT_PATH = ABS_PATH
# append root path to sys path
sys.path.append(ROOT_PATH)


# LOSS_PATH = os.path.join(ROOT_PATH, "results/Linf",
#                          'cifar10', 'steps50', 'SetAPGD', 'n_restarts1_K5_LossNum8')
# ANALYZE_PATH = os.path.join(ROOT_PATH, "ANALYZE", 'cifar10')
#
# R18_ID_LIST = ["Rade2021Helper_R18_extra",
#                "Rade2021Helper_R18_ddpm", "Sehwag2021Proxy_R18"]
# R50_ID_LIST = ["Chen2020Adversarial"]
# WR28_10_ID_LIST = ["Gowal2020Uncovering_28_10_extra",
#                    "Wang2023Better_WRN-28-10", "Rebuffi2021Fixing_28_10_cutmix_ddpm"]
# WR34_10_ID_LIST = ["Sehwag2021Proxy", "Rade2021Helper_extra"]
# WR70_16_ID_LIST = ["Gowal2021Improving_70_16_ddpm_100m",
#                    "Gowal2020Uncovering_70_16_extra", "Rebuffi2021Fixing_70_16_cutmix_extra"]
#
# ID_LIST = R18_ID_LIST + R50_ID_LIST + \
#     WR28_10_ID_LIST + WR34_10_ID_LIST + WR70_16_ID_LIST


# LOSS_PATH = os.path.join(ROOT_PATH, "results", 'imagenet', 'SetAPGD-50-1-8', 'Linf')
# ANALYZE_PATH = os.path.join(ROOT_PATH, "ANALYZE", 'imagenet')
# R18_ID_LIST = ["Salman2020Do_R18"]
# R50_ID_LIST = ["Salman2020Do_R50", "Wong2020Fast",  "Engstrom2019Robustness"]
# WR50_2_ID_LIST = ["Salman2020Do_50_2"]
# ID_LIST = R18_ID_LIST + R50_ID_LIST + WR50_2_ID_LIST

# LOSS_PATH = os.path.join(ROOT_PATH, "results_new", 'SetAPGD-50-1-3', 'Linf')
# ANALYZE_PATH = os.path.join(ROOT_PATH, "ANALYZE_new", 'cifar10')

# R18_ID_LIST = ["Rade2021Helper_R18_extra", "Rade2021Helper_R18_ddpm", "Sehwag2021Proxy_R18"]
# R50_ID_LIST = ["Chen2020Adversarial"]
# WR28_10_ID_LIST = ["Gowal2020Uncovering_28_10_extra", "Wang2023Better_WRN-28-10", "Rebuffi2021Fixing_28_10_cutmix_ddpm"]
# WR34_10_ID_LIST = ["Sehwag2021Proxy","Rade2021Helper_extra"]
# WR70_16_ID_LIST = ["Gowal2021Improving_70_16_ddpm_100m", "Gowal2020Uncovering_70_16_extra", "Rebuffi2021Fixing_70_16_cutmix_extra"]
#
# ID_LIST = R18_ID_LIST + R50_ID_LIST + WR28_10_ID_LIST + WR34_10_ID_LIST + WR70_16_ID_LIST

LOSS_PATH = os.path.join(ROOT_PATH, "results/Linf", 'imagenet','steps20','SetAPGD','n_restarts1_K1_LossNum8')
ANALYZE_PATH = os.path.join(ROOT_PATH, "ANALYZE", 'imagenet')
R18_ID_LIST = ["Salman2020Do_R18"]
R50_ID_LIST = ["Salman2020Do_R50", "Wong2020Fast",  "Engstrom2019Robustness"]
WR50_2_ID_LIST = ["Salman2020Do_50_2"]
ID_LIST = R18_ID_LIST + R50_ID_LIST + WR50_2_ID_LIST

class StepLRScheduler:
    def __init__(self, init_lr, step_size, gamma):
        self.init_lr = init_lr
        self.current_lr = init_lr
        self.step_size = step_size
        self.gamma = gamma
        self.step_counter = 0

    def get_lr(self):
        return self.current_lr

    def step(self):
        self.step_counter += 1
        if self.step_counter % self.step_size == 0:
            self.current_lr *= self.gamma
            self.step_counter = 0


if __name__ == '__main__':
    if not os.path.exists(ANALYZE_PATH):
        os.makedirs(ANALYZE_PATH)

    loss_file_list = os.listdir(LOSS_PATH)
    for every_id in ID_LIST:
        # find a file that starts with the id
        loss_file = [f for f in loss_file_list if f.startswith(every_id)]
        if len(loss_file) == 0:
            print(f"No loss file found for {every_id}")
            continue
        # find a file that ends with .pkl
        loss_file = [f for f in loss_file if f.endswith(".pkl")]
        if len(loss_file) == 0:
            print(f"No loss file found for {every_id}")
            continue
        LOSS_FILE = loss_file[0]
        print("LOSS FILE:", LOSS_FILE)
        full_loss_file_name = os.path.join(LOSS_PATH, LOSS_FILE)

        with open(full_loss_file_name, 'rb') as f:
            full_loss_dict = pickle.load(f)

        VAR_OMIT = 0.1
        OPT_LR = 0.1
        OPT_STEP = 100
        LR_STEP = 20
        SPARSE_LAMBDA = 1.
        BINARY_THRESHOLD = 0.85
        CONTRIBUTE_THRESHOLD = 0.75

        voting_dict = {}
        tqdm_bar = tqdm(
            range(full_loss_dict.shape[2]), desc="Processing examples")

        for single_example_loss_idx in tqdm_bar:
            # for single_example_loss_idx in range(full_loss_dict.shape[2]):
            single_example_loss = full_loss_dict[:, :, single_example_loss_idx]
            # Compute the variance of the loss
            loss_var = np.var(single_example_loss, axis=0)
            loss_var_large = loss_var > VAR_OMIT
            if not np.any(loss_var_large):
                voting_item = [i for i in range(single_example_loss.shape[1])]
                voting_item_str = '+'.join(map(str, voting_item))
                if voting_item_str not in voting_dict:
                    voting_dict[voting_item_str] = 1
                else:
                    voting_dict[voting_item_str] += 1
            else:
                opt_epoch_lr = OPT_LR
                lr_scheduler = StepLRScheduler(
                    opt_epoch_lr, step_size=LR_STEP, gamma=0.1)

                beta_vector = torch.ones(single_example_loss.shape[0], 1)
                # max-min normalization
                single_example_loss_norm = (single_example_loss - single_example_loss.min(axis=0)) / (
                    single_example_loss.max(axis=0) - single_example_loss.min(axis=0) + 1e-8)
                single_example_loss_torch_norm = torch.from_numpy(
                    single_example_loss_norm)

                beta_vector.requires_grad_()
                # sgd_optimizer = torch.optim.SGD([beta_vector])

                for _ in range(OPT_STEP):
                    with torch.enable_grad():
                        weighted_loss = beta_vector * single_example_loss_torch_norm
                        max_single = smoothmax(
                            single_example_loss_torch_norm, smooth_dim=0)
                        max_weighted = smoothmin(weighted_loss, smooth_dim=0)
                        obj = torch.abs(max_single - max_weighted).sum() + \
                            SPARSE_LAMBDA * torch.abs(beta_vector).sum()
                    # print("epoch {}, obj: {}, learning rate: {}".format(_, obj.item(), lr_scheduler.get_lr()))
                    grad = torch.autograd.grad(obj, [beta_vector])[0].detach()

                    beta_vector = beta_vector - lr_scheduler.get_lr()*grad
                    beta_vector = torch.clamp(beta_vector, min=0.0, max=1.0)
                    lr_scheduler.step()
                beta_vector_np = beta_vector.cpu().detach().numpy()
                binary_beta_vector = np.where(
                    beta_vector_np > BINARY_THRESHOLD, 1, 0)
                MASKED_norm_loss = single_example_loss_norm * binary_beta_vector
                solution_idx, loss_idx = np.where(
                    MASKED_norm_loss > CONTRIBUTE_THRESHOLD)
                solution_unique = np.unique(solution_idx)
                solution_unique_dict = {}
                for every_unique in solution_unique:
                    voting_item = loss_idx[solution_idx == every_unique]
                    voting_item_str = '+'.join(map(str, voting_item))
                    if voting_item_str not in voting_dict.keys():
                        voting_dict[voting_item_str] = 1
                    else:
                        voting_dict[voting_item_str] += 1

        voting_df = pd.DataFrame(voting_dict, index=[0])
        voting_df = voting_df.T
        voting_df.to_csv(os.path.join(
            ANALYZE_PATH, every_id + ".csv"), header=False)
