import torch
import sys
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import time
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
import numpy as np

@torch.enable_grad()
def train_one_epoch(model, optimizer, data_loader, device, epoch, criterion, model_ema):
    model.train()

    accu_loss = torch.zeros(1).to(device)  # 累计损失
    accu_num = torch.zeros(1).to(device)   # 累计预测正确的样本数
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader)
    for step, data in enumerate(data_loader):
        eeg_norm, labels = data
        eeg_norm = eeg_norm.to(device).type(torch.float32)
        labels = labels.to(device).type(torch.int64)
        sample_num += len(labels)

        pred = model(eeg_norm)
        loss = criterion(pred, labels)

        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum().detach()

        loss.backward()
        accu_loss += loss.detach()

        l = (accu_loss / (step + 1)).detach().cpu().numpy()[0]
        a = (accu_num / sample_num).detach().cpu().numpy()[0]
        data_loader.desc = "[train epoch {}] loss: {:.5f}, acc: {:.3f}".format(epoch, l, a)

        if not torch.isfinite(loss):
            return None, None

        optimizer.step()
        optimizer.zero_grad()

        model_ema.update(model)

    return l, a

def to_categorical(y, num_classes=None, dtype='float32', device='cuda'):
    #one-hot encoding
    y = np.array(y, dtype='int16')
    input_shape = y.shape
    if input_shape and input_shape[-1] == 1 and len(input_shape) > 1:
        input_shape = tuple(input_shape[:-1])
    y = y.ravel()
    if not num_classes:
        num_classes = np.max(y) + 1
    n = y.shape[0]
    categorical = np.zeros((n, num_classes), dtype=dtype)
    categorical[np.arange(n), y] = 1
    output_shape = input_shape + (num_classes,)
    categorical = np.reshape(categorical, output_shape)
    categorical = torch.tensor(categorical).to(device)
    return categorical