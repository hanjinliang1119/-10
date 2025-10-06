import torch
from tqdm import tqdm
import sys
from utils import colorPrint
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

def performance_metrics(true, predictions, labels):
    #loop over each row, and then get the index corresponding to the max probability
    predictions_class = []
    for prediction in predictions:
        predictions_class.append(np.argmax(prediction))

    #repeat for the true labels
    true_class = []
    for true_row in true:
        true_class.append(np.argmax(true_row))

    #calculate confusion matrix
    conf_mat = confusion_matrix(true_class, predictions_class)
    conf_mat = pd.DataFrame(conf_mat, columns=labels, index=labels)

    #calculate per class f1
    f1 = f1_score(true_class, predictions_class, average=None)
    f1 = pd.Series(f1, index=labels)

    return conf_mat, f1, predictions_class, true_class

@torch.no_grad()
def evaluate(model, data_loader, device, criterion, epoch):
    model.eval()
    predictions = []
    label_lst = []

    accu_num = torch.zeros(1).to(device)   # 累计预测正确的样本数
    accu_loss = torch.zeros(1).to(device)  # 累计损失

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
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        accu_loss += loss

        label_lst.append(to_categorical(labels.detach().cpu().numpy(), num_classes=pred.shape[1]).detach().cpu().numpy())
        predictions.append(pred.detach().cpu().numpy())

        l = (accu_loss / (step + 1)).detach().cpu().numpy()[0]
        a = (accu_num / sample_num).detach().cpu().numpy()[0]
        data_loader.desc = "[valid epoch {}] loss: {:.5f}, acc: {:.3f}".format(epoch, l, a)
    colorPrint(data_loader.desc, displayMode=0, foreground=33)

    # AUC score estimation
    predictions = np.vstack(predictions)
    label_lst = np.vstack(label_lst)
    AUC = roc_auc_score(label_lst, predictions, average='macro')
    f1 = f1_score(np.argmax(label_lst, axis=1), np.argmax(predictions, axis=1), average='macro')
    cm = confusion_matrix(y_true=np.argmax(label_lst, axis=1), y_pred=np.argmax(predictions, axis=1))

    conf_mat, f1, _, _ = performance_metrics(label_lst, predictions, ['Wake', 'N1', 'N2', 'N3', 'REM'])

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num, AUC, f1, cm, conf_mat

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