import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
import torch.multiprocessing as mp
from custom_breizhcrops import custom_breizhcrops as bzh
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.metrics import balanced_accuracy_score
from scipy.optimize import differential_evolution
from scipy.special import softmax as np_softmax
import plotly.express as px
import plotly.io as pio
from models.classifiers import Transformer, evaluate
pio.renderers.default = "iframe"

mp.set_sharing_strategy("file_system")

N_BANDS = 10
N_OBS = 45
N_CLASSES = 9
LABELS = ["Barley", "Wheat", "Rapeseed", "Corn", "Sunflowers", "Orchards", "Nuts",
          "Permanent Meadows", "Temporary Meadows"]

def tensor_to_np(dataset_tensor, batch_size=256, num_workers=2, handle_clouds="ignore"):
    loader = DataLoader(
        dataset_tensor,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    X_list, y_list, id_list, cloud_list = [], [], [], []
    for X, y, id, cloud in loader:
        if handle_clouds == "mask":
            cloud = cloud.unsqueeze(2)
            mask = cloud.expand(-1, -1, N_BANDS)
            mask = (cloud == 1.0)
            X = X.masked_fill(mask, float("NaN"))
        X_list.append(X.reshape(X.shape[0], -1).numpy().copy())
        y_list.append(y.numpy().copy())
        id_list.extend(id.tolist())
        cloud_list.append((cloud.numpy().copy()))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    id = np.array(id_list)
    cloud = np.concatenate(cloud_list)
    return X, y, id, cloud

def display_one_point(X, ax=None, marker="", linestyle="--", std=None, cloud=None):
    time = np.arange(len(X))
    mask = np.full(len(X), True)
    if cloud is not None:
        mask = (cloud==0.0)
        time = time[mask]
    X = X.numpy()
    cmap = plt.get_cmap("viridis")
    if ax == None:
        fig, ax = plt.subplots()
    for i in range(N_BANDS):
        color = cmap(i / (N_BANDS-1))
        if std != None:
            ax.errorbar(time,
                X[mask, i],
                yerr=std[mask, i],
                linestyle=linestyle, 
                marker=marker,
                color=color, 
                elinewidth=0,
                capsize=1)
        else:
            ax.plot(time,
                X[mask, i],
                linestyle=linestyle, 
                marker=marker,
                color=color)

def prepare_histplot():
    list_datasets = [bzh.CustomBreizhCrops(region="frh01",year=2017, level="L2A"),
                     bzh.CustomBreizhCrops(region="frh02",year=2017, level="L2A"),
                     bzh.CustomBreizhCrops(region="frh03",year=2017, level="L2A"),
                     bzh.CustomBreizhCrops(region="frh04",year=2017, level="L2A")]
    list_y = []
    for dataset in list_datasets:
        for X, y, id, cloud in dataset:
            list_y.append(y.item())
    df = pd.DataFrame({
        "class": np.array(list_y),
        "region": (["frh01"]*len(list_datasets[0]) + 
                   ["frh02"]*len(list_datasets[1]) + 
                   ["frh03"]*len(list_datasets[2]) + 
                   ["frh04"]*len(list_datasets[3]))
    })
    joblib.dump(df, "../processed_data/histplot.pkl")

def histplot():
    try:
        df = joblib.load("../processed_data/histplot.pkl")
    except FileNotFoundError:
        print("DataFrame not found, please run prepare_histplot() before histplot()")
    fig, ax = plt.subplots()
    sns.countplot(
        data=df,
        x="classe",
        hue="region",
        palette="Set1",
        ax=ax
    )
    ax.set_yscale("log")
    plt.xticks(
        ticks=[i for i in range(9)],
        labels=LABELS,
        rotation=45,
        ha="right"
    )
    plt.tight_layout()
    plt.show()

def compute_averages_per_class(dataset):
    averages = [torch.zeros(10, 45) for i in range(N_CLASSES)]
    stds = [torch.zeros(10, 45) for i in range(N_CLASSES)]
    n_obs = [torch.zeros(45) for i in range(N_CLASSES)]
    for X, y, id, cloud in dataset:
        keep = 1 - cloud
        values = torch.transpose(X, 0, 1) * keep
        averages[y.item()] += values
        stds[y.item()] += values**2
        n_obs[y.item()] += keep
    n_obs = [n_obs[i].unsqueeze(1) for i in range(N_CLASSES)]
    averages = [torch.transpose(averages[i], 0, 1) / n_obs[i] for i in range(N_CLASSES)]
    stds = [torch.sqrt(torch.transpose(stds[i], 0, 1) / n_obs[i] - averages[i]**2) for i in range(N_CLASSES)]
    return averages, stds

def save_random_search(list_random_search, filename):
    list_weights = []
    list_data = []
    for model in list_random_search:
        list_data.append({"params": model["params"],
                          "overall accuracy": model["overall accuracy"],
                          "balanced accuracy": model["balanced accuracy"],
                          "n_epochs": model["n_epochs"]})
        list_weights.append(model["model"].state_dict())
    with open(f"../trained_models/{filename}_hyperparameters.json", "w") as file:
        json.dump(list_data, file)
    torch.save(list_weights, f"../trained_models/{filename}_weights.pth")

def load_random_search(file_name):
    with open(f"../trained_models/{file_name}_hyperparameters.json", "r") as file:
        list_data = json.load(file)
    list_weights = torch.load(
        f"../trained_models/{file_name}_weights.pth",
    )
    list_models = []
    for data, weights in zip(list_data, list_weights):
        model = Transformer(
            n_heads=data["params"]["n_heads"],
            n_blocks=data["params"]["n_blocks"],
            dim_emb=data["params"]["dim_emb"],
            dim_work=data["params"]["dim_work"],
            tokenisation=data["params"]["tokenisation"],
            handle_clouds=data["params"]["handle_clouds"],
            num_classes=9,
        )
        model.load_state_dict(weights)
        model.eval()
        list_models.append({
            "model": model,
            **data
        })
    return list_models

def cmatrix(model, test_loader):
    evaluation = evaluate(model, test_loader, N_CLASSES)
    y_pred, y_true = evaluation["y_pred"], evaluation["y_true"]
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues", values_format='.2f')

def roc_precision_recall(model, dataset, list_targets):
    model.eval()
    loader = DataLoader(dataset, batch_size=256, num_workers=4)
    all_y_true = [[] for target in list_targets]
    all_y_pred = [[] for target in list_targets]
    with torch.inference_mode():
        for X, y, id, cloud in loader:
            for i, target in enumerate(list_targets):
                y_true = (y == target).int()
                all_y_true[i].append(y_true.numpy())
                logits = model(X, cloud)
                probs = torch.softmax(logits, dim=1)
                y_pred = probs[:, target]
                all_y_pred[i].append(y_pred.numpy())
    all_y_true = [np.concatenate(all_y_true[i]) for i in range(len(list_targets))]
    all_y_pred = [np.concatenate(all_y_pred[i]) for i in range(len(list_targets))]
    fig, axis = plt.subplots(len(list_targets), 2, figsize=(9, 3*len(list_targets)), layout="constrained")
    for i, target in enumerate(list_targets):
        precision, recall, _ = precision_recall_curve(all_y_true[i], all_y_pred[i])
        fpr, tpr, _ = roc_curve(all_y_true[i], all_y_pred[i])
        index0, index1 = (i, 0), (i, 1)
        if len(list_targets) == 1:
            index0, index1 = 0, 1
        axis[index0].plot(fpr, tpr, color="blue")
        axis[index0].set_title(f"ROC {LABELS[target]}")
        axis[index0].set_xlabel("False Positive Rate")
        axis[index0].set_ylabel("True Positive Rate")
        axis[index1].plot(recall, precision, color="blue")
        axis[index1].set_title(f"Precision-Recall {LABELS[target]}")
        axis[index1].set_xlabel("Precision")
        axis[index1].set_ylabel("Recall")

def visualise_probas(probas, y, list_targets, threshold=None, ax=None):
    if ax is not None:
        fig, ax = plt.subplots(figsize=(5, 3))
    for target in list_targets:
        mask = (y == target)
        target_probas = probas[mask, target]
        sns.kdeplot(target_probas, clip=(0, 1), label=f"{LABELS[target]}", fill=True, alpha=0.4, ax=ax)
        ax.legend(bbox_to_anchor=(1.02, 0.8))
        title  = "Density of points depending on \nthe predicted probability to belong to the correct class"
        ax.set_title(title)
        ax.set_xlabel("Probability predicted by the model to belong to the correct class")
        ax.set_ylabel("Density of points")
        if threshold is not None:
            ax.axvline(threshold, linestyle="--", color="k")

def visualise_probas_target(probas, y, target, list_displayed, threshold=None, ax=None):
    if ax is not None:
        fig, ax = plt.subplots(figsize=(5, 3))
    for displayed in list_displayed:
        mask = (y == displayed)
        target_probas = probas[mask, target]
        sns.kdeplot(target_probas, clip=(0, 1), label=f"{LABELS[displayed]}", fill=True, alpha=0.4, ax=ax)
        plt.legend(bbox_to_anchor=(1.02, 0.8))
        title = f"Density of points depending on \nthe predicted probability to belong to the {LABELS[target]} class"
        ax.set_title(title)
        ax.set_xlabel(f"Probability predicted by the model to belong to the {LABELS[target]} class")
        ax.set_ylabel("Density of points")
        if threshold is not None:
            ax.axvline(threshold, linestyle="--", color="k")

def optimise_biases(logits, y_true):
    logits = np.asarray(logits)
    y_true = np.asarray(y_true)
    def objective(biases):
        biases = np.append(biases, 0.0)
        predictions = np.argmax(np_softmax(logits + biases[None, :], axis=1), axis=1)
        score = balanced_accuracy_score(y_true, predictions)
        return -score
    result = differential_evolution(
        objective,
        bounds=[(-3, 3)] * (N_CLASSES - 1),
        maxiter=300,
        popsize=30,
        seed=42,
        polish=False
    )
    default = np.zeros(N_CLASSES - 1)  
    default_score = objective(default)
    optimised = result.x
    optimised_score = objective(optimised)
    if -optimised_score >= -default_score:
        return np.append(optimised, 0.0)
    return np.zeros(N_CLASSES)