from pathlib import Path
import joblib
import numpy as np
import random
import torch
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from custom_breizhcrops import custom_breizhcrops as bzh


N_BANDS = 10
N_OBS = 45
N_CLASSES = 9

class CustomDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def compute_band_statistics(dataset, handle_clouds="keep"):
    sum_values = torch.zeros(N_BANDS, dtype=torch.float64)
    sum_squared = torch.zeros(N_BANDS, dtype=torch.float64)
    n_observations = 0
    for X, y, id, cloud in dataset:
        if handle_clouds == "keep":
            cloud = torch.ones_like(cloud)
        elif handle_clouds == "remove":
            cloud = 1 - cloud
        sum_values += torch.transpose(X, 0, 1) @ cloud
        sum_squared += torch.transpose(X**2, 0, 1) @ cloud
        n_observations += cloud.sum()
    mean = sum_values / n_observations
    variance = sum_squared / n_observations - mean**2
    std = torch.sqrt(variance.clamp(min=0))
    return {"mean": mean.float(), "std": std.float()}

def normalise_dataset(dataset, mean, std):
    normalised = []
    for X, y, id, cloud in dataset:
        X = (X - mean) / (std + 1e-8)
        normalised.append((X, y, id, cloud))
    return CustomDataset(normalised)

def add_noise(dataset, epsilon):
    new_dataset = []
    loader = DataLoader(dataset, batch_size=1)
    for X, y, id, cloud in loader:
        X = torch.squeeze(X)
        X = X + torch.randn_like(X)*epsilon
        y = torch.tensor(y.item())
        id = id.item()
        cloud = torch.squeeze(cloud)
        new_dataset.append((X, y, id, cloud))
    return new_dataset

def balanced_dataset(dataset, numbers, list_epsilon=None):
    if list_epsilon is None:
        list_epsilon = [0] * len(numbers)
    all_subdatasets = [[] for i in numbers]
    for sample in dataset:
        X, y, id, cloud = sample
        all_subdatasets[y.item()].append(sample)
    new_dataset = []
    for i, subdataset in enumerate(all_subdatasets):
        if len(subdataset) != 0:
            target = numbers[i]
            n_repeats = (target + len(subdataset) - 1) // len(subdataset)
            balanced = (subdataset * n_repeats)[:target]
            new_dataset.extend(add_noise(balanced, list_epsilon[i]))
    random.shuffle(new_dataset)
    return CustomDataset(new_dataset)

def keep_some_obs(dataset, kept_obs):
    new_dataset = []
    for X, y, id, cloud in dataset:
        new_X = X[kept_obs, :]
        new_cloud = cloud[kept_obs]
        new_dataset.append((new_X, y, id, new_cloud))
    return CustomDataset(new_dataset)

def preprocess_all():
    dossier = Path("../processed_data/")
    if not dossier.exists():
        dossier.mkdir(parents=True, exist_ok=True)

    dataset1 = bzh.CustomBreizhCrops(region="frh01",year=2017, level="L2A")
    dataset4 = bzh.CustomBreizhCrops(region="frh04",year=2017, level="L2A")
    train_dataset = ConcatDataset([dataset1, dataset4])
    val_dataset = bzh.CustomBreizhCrops(region="frh02",year=2017, level="L2A")
    test_dataset = bzh.CustomBreizhCrops(region="frh03",year=2017, level="L2A")

    mean_std_wc = compute_band_statistics(train_dataset)
    joblib.dump(mean_std_wc, dossier / "mean_std_withclouds.pkl")

    mean_std_nc = compute_band_statistics(train_dataset, handle_clouds="remove")
    joblib.dump(mean_std_wc, dossier / "mean_std_noclouds.pkl")

    norm_train_dataset_withclouds = normalise_dataset(
        train_dataset, mean_std_wc["mean"], mean_std_wc["std"]
        )
    joblib.dump(norm_train_dataset_withclouds, dossier / "normwc_traindataset.pkl")

    norm_test_dataset_withclouds = normalise_dataset(
        test_dataset, mean_std_wc["mean"], mean_std_wc["std"]
        )
    joblib.dump(norm_test_dataset_withclouds, dossier / "normwc_testdataset.pkl")

    norm_val_dataset_withclouds = normalise_dataset(
        val_dataset, mean_std_wc["mean"], mean_std_wc["std"]
        )
    joblib.dump(norm_val_dataset_withclouds, dossier / "normwc_valdataset.pkl")

    norm_train_dataset_noclouds = normalise_dataset(
        train_dataset, mean_std_nc["mean"], mean_std_nc["std"]
        )
    joblib.dump(norm_train_dataset_noclouds, "../../processed_data/normnc_traindataset.pkl")
    norm_test_dataset_noclouds = normalise_dataset(
        test_dataset, mean_std_nc["mean"], mean_std_nc["std"]
        )
    joblib.dump(norm_test_dataset_noclouds, "../../processed_data/normnc_testdataset.pkl")
    norm_val_dataset_noclouds = normalise_dataset(
        val_dataset, mean_std_nc["mean"], mean_std_nc["std"]
        )
    joblib.dump(norm_val_dataset_noclouds, "../../processed_data/normnc_valdataset.pkl")