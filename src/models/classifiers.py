import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from sklearn.metrics import balanced_accuracy_score

N_BANDS = 10
N_OBS = 45
N_CLASSES = 9

def validate_config(tokenisation, handle_clouds):
    valid_tokenisations = ["lambdas", "observations"]
    valid_clouds = ["ignore", "indicate", "mask", "replace"]

    if tokenisation not in valid_tokenisations:
        raise ValueError(f"Unknown tokenisation: {tokenisation}")

    if handle_clouds not in valid_clouds:
        raise ValueError(f"Unknown handle_clouds: {handle_clouds}")

    if tokenisation == "lambdas" and handle_clouds in ["mask", "replace"]:
        raise ValueError(
            f"Incompatible configuration: {tokenisation=} and {handle_clouds=}"
        )

class Embedding(nn.Module):
    def __init__(self, dim_emb, tokenisation="lambdas", handle_clouds="ignore"):
        validate_config(tokenisation, handle_clouds)
        super().__init__()
        self.emb = nn.LazyLinear(dim_emb)
        self.tokenisation = tokenisation
        self.handle_clouds = handle_clouds
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim_emb)*0.02)
        self.default_token = nn.Parameter(torch.randn(1, N_OBS, dim_emb))

    def forward(self, X, cloud):
        if self.handle_clouds == "indicate":
            X = torch.cat([cloud.unsqueeze(-1), X], dim=-1)

        if self.tokenisation == "lambdas":
            X = torch.transpose(X, 1, 2)
            default_token = torch.transpose(self.default_token, 1, 2)
        elif self.tokenisation == "observations":
            default_token = self.default_token

        token = self.emb(X)
        #(batch, n_token, n_features) -> (batch, n_token, dim_emb)
        batch, n_token, _ = token.shape
        cls = self.cls_token.expand(batch, -1, -1)
        token = torch.cat([cls, token], dim=1)

        mask = torch.zeros(batch, 1, 1, n_token + 1)
        if self.handle_clouds == "mask":
            mask = cloud[:, None, None, :]  # (batch, 1, 1, n_obs)  
            cls_mask = torch.zeros(batch, 1, 1, 1)
            mask = torch.cat([cls_mask, mask], dim=-1)  
        if self.handle_clouds == "replace":
            replace_mask = (cloud == 1.0)
            default_token = default_token.expand(batch, -1, -1)
            token[:, 1:, :][replace_mask] = default_token[replace_mask]

        mask = (mask == 1.0)
        return token, mask

class AttentionBlock(nn.Module):
    def __init__(self, dim_emb, n_heads=1):
        super().__init__()
        self.dim_emb = dim_emb
        self.n_heads = n_heads
        self.query = nn.Linear(dim_emb, dim_emb)
        self.key = nn.Linear(dim_emb, dim_emb)
        self.value = nn.Linear(dim_emb, dim_emb)
        self.linear = nn.Linear(dim_emb, dim_emb)
        self.norm = nn.LayerNorm(dim_emb)
        nn.init.xavier_uniform_(self.key.weight)
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.xavier_uniform_(self.value.weight)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.zeros_(self.key.bias)
        nn.init.zeros_(self.value.bias)
        nn.init.zeros_(self.linear.bias)

    def forward(self, token, mask):
        residual = token
        token = self.norm(token)
        query = self.query(token)
        key = self.key(token)
        value = self.value(token)
        batch, n_token, dim_emb = query.shape[0], query.shape[1], query.shape[2]
        n_heads = self.n_heads
        dim_head = dim_emb//n_heads

        query = torch.reshape(query, (batch, n_token, n_heads, dim_head))
        key = torch.reshape(key, (batch, n_token, n_heads, dim_head))
        value = torch.reshape(value, (batch, n_token, n_heads, dim_head))
        #(batch, n_token, dim_emb) -> (batch, n_token, n_heads, dim_head)

        query = torch.transpose(query, 1, 2)
        key = torch.transpose(key, 1, 2)
        value = torch.transpose(value, 1, 2)
        #(batch, n_token, n_heads, dim_head) -> (batch, n_heads, n_token, dim_head)
        scores = query @ torch.transpose(key, 2, 3) / np.sqrt(dim_head)
        #(batch, n_heads, n_token, n_token)
        scores = scores.masked_fill(mask, float('-inf'))
        attention = F.softmax(scores, dim=-1)
        
        value = attention @ value
        value = torch.transpose(value, 1, 2)
        #(batch, n_token, n_heads, dim_head) -> (batch, n_token, n_heads, dim_head)
        value = value.reshape(batch, n_token, dim_emb)
        #(batch, n_token, n_heads, dim_head) -> (batch, n_token, dim_emb)
        value = self.linear(value)
        value = residual + value

        return value, mask

class ProcessingBlock(nn.Module):
    def __init__(self, dim_emb, dim_work):
        super().__init__()
        self.processing1 = nn.Linear(dim_emb, dim_work)
        self.processing2 = nn.Linear(dim_work, dim_emb)
        self.norm = nn.LayerNorm(dim_emb)

        nn.init.xavier_uniform_(self.processing1.weight)
        nn.init.xavier_uniform_(self.processing2.weight)
        nn.init.zeros_(self.processing1.bias)
        nn.init.zeros_(self.processing2.bias)

    def forward(self, value, mask):
        residual = value
        value = self.norm(value)
        processed = self.processing1(value) 
        processed = F.gelu(processed)
        processed = self.processing2(processed) + residual
        return processed, mask

class Decoding(nn.Module):
    def __init__(self, dim_emb, n_class):
        super().__init__()
        self.decoding = nn.Linear(dim_emb, n_class)
        nn.init.xavier_uniform_(self.decoding.weight)
        nn.init.zeros_(self.decoding.bias)
        self.norm = nn.LayerNorm(dim_emb)

    def forward(self, token):
        result = self.decoding(self.norm(token[:, 0, :]))
        return result 

class Transformer(nn.Module):
    def __init__(self,
                 n_heads,
                 n_blocks,
                 dim_emb,
                 dim_work=1,
                 tokenisation="lambdas",
                 handle_clouds="ignore",
                 num_classes=9):
        super().__init__()
        self.embedding = Embedding(dim_emb, tokenisation=tokenisation, handle_clouds=handle_clouds)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(AttentionBlock(dim_emb, n_heads))
            self.blocks.append(ProcessingBlock(dim_emb, dim_emb*dim_work))
        self.decoding = Decoding(dim_emb, num_classes)

    def forward(self, X, clouds):
        token, mask = self.embedding(X, clouds)
        for block in self.blocks:
            token, mask = block(token, mask)
        return self.decoding(token)

    def get_logits(self, dataset, final_bias=None):
        self.eval()
        loader = DataLoader(dataset, batch_size=256, num_workers=1)
        all_logits = []
        all_y = []
        if final_bias is not None:
            final_bias = np.expand_dims(final_bias, axis=0)
        else:
            final_bias = np.zeros((1, N_CLASSES))
        with torch.inference_mode():
            for X, y, id, cloud in loader:
                logits = self(X, cloud)
                all_logits.append(logits.numpy() + final_bias)
                all_y.append(y.numpy())
        return (
            np.concatenate(all_logits),
            np.concatenate(all_y)
        )

    def get_probas(self, dataset, final_bias=None):
        self.eval()
        loader = DataLoader(dataset, batch_size=256, num_workers=1)
        all_probas = []
        all_y = []
        if final_bias is not None:
            final_bias = np.expand_dims(final_bias, axis=0)
            final_bias = torch.tensor(final_bias)
        else:
            final_bias = torch.zeros(1, N_CLASSES)
        with torch.inference_mode():
            for X, y, id, cloud in loader:
                logits = self(X, cloud)
                all_probas.append(torch.softmax(logits + final_bias, dim=1).numpy())
                all_y.append(y.numpy())
        return (
            np.concatenate(all_probas),
            np.concatenate(all_y)
        )

    def get_predictions(self, dataset, final_bias=None):
        self.eval()
        loader = DataLoader(dataset, batch_size=256, num_workers=1)
        all_probas = []
        all_y = []
        if final_bias is not None:
            final_bias = np.expand_dims(final_bias, axis=0)
            final_bias = torch.tensor(final_bias)
        else:
            final_bias = torch.zeros((1, N_CLASSES))
        with torch.inference_mode():
            for X, y, id, cloud in loader:
                logits = self(X, cloud)
                all_probas.append(torch.softmax(logits + final_bias, dim=1).numpy())
                all_y.append(y.numpy())
        return (
            np.argmax(np.concatenate(all_probas), axis=1),
            np.concatenate(all_y)
        )    

def training(model, optimizer, train_loader, n_epochs=1, weight=None):
    if weight is not None:
        weight = torch.tensor(weight, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight)
    model.train()
    for epoch in range(n_epochs):
        for data in train_loader:
            optimizer.zero_grad()
            X, target, id, cloud = data
            y = model(X, cloud)
            loss = criterion(y, target)
            loss.backward()
            optimizer.step() 

def evaluate(model, test_loader, num_classes=9):
    model.eval()
    metric1 = MulticlassAccuracy(num_classes=num_classes, average="micro")
    metric2 = MulticlassAccuracy(num_classes=num_classes, average="macro")
    y_pred = np.array([])
    y_true = np.array([])
    with torch.no_grad():
        for data in test_loader:
            X, y, id, cloud = data
            outputs = model(X, cloud)
            preds = outputs.argmax(dim=1)
            y_pred = np.concatenate([y_pred, preds.detach().numpy()])
            y_true = np.concatenate([y_true, y.detach().numpy()])
            metric1.update(preds, y)
            metric2.update(preds, y)
    score1 = metric1.compute().item()
    score2 = metric2.compute().item()
    evaluation = {"y_pred": y_pred, "y_true": y_true, "overall accuracy": score1, "balanced accuracy": score2}
    return evaluation

def random_search(all_configs, train_loader, test_loader, n_candidate=16, num_classes=9, weight=None, stats=1):
    generator = torch.Generator()
    generator.manual_seed(42)
    selected_configs = random.sample(all_configs, n_candidate)
    list_models = []
    for k in range(stats):
        for config in selected_configs:
            n_heads, n_blocks, dim_emb, dim_work, tokenisation, handle_clouds = config
            model = Transformer(n_heads, n_blocks, dim_emb, dim_work, tokenisation, handle_clouds, num_classes)
            params = {
                "n_heads": n_heads,
                "n_blocks": n_blocks,
                "dim_emb": dim_emb,
                "dim_work": dim_work,
                "tokenisation": tokenisation,
                "handle_clouds": handle_clouds,
                "weight": weight
                }
            list_models.append({
                "model": model,
                "params": params,
                "overall accuracy": None,
                "balanced accuracy": None,
                "n_epochs": 0
            })
    for candidate in list_models:
        optimizer = torch.optim.Adam(candidate["model"].parameters(), lr=0.001)
        stop = False
        old_score = 0
        count = 0
        while not stop:
            training(
                candidate["model"],
                optimizer,
                train_loader,
                n_epochs=1,
                weight=weight
            )
            evaluation = evaluate(
                candidate["model"],
                test_loader,
                num_classes
                )
            stop = (evaluation["balanced accuracy"] - old_score) <= 0.005
            old_score = evaluation["balanced accuracy"]
            count += 1
        candidate["overall accuracy"] = evaluation["overall accuracy"]
        candidate["balanced accuracy"] = evaluation["balanced accuracy"]
        candidate["n_epochs"] = count
    list_models.sort(
        key=lambda x: x["balanced accuracy"],
        reverse=True
    )
    return list_models