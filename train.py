import numpy as np
import matplotlib.pyplot as plt
import pdb
import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import datetime
import torch
from torch.utils.data import Dataset
import torch.optim as optim
from timm.utils import NativeScaler, get_state_dict, ModelEma
import math
from torch.optim import lr_scheduler
from engine_val import evaluate
from engine_train import train_one_epoch
from utils import GetLogging
from Generate_Spectrograms import get_data
from scipy.io import loadmat
from glob import glob
from tqdm import tqdm
from librosa.feature import melspectrogram
from librosa import power_to_db
from models.CNN import InceptionV3

class ConfuseDataset(Dataset):
    """自定义数据集"""

    def __init__(self, data):
        self.data = data[0]
        self.label = data[1]

    def __len__(self):
        return len(self.label)

    def normalized(self, data, axis=2, method='maxmin'):
        if method == 'meanstd':
            x_mean = np.mean(data, axis=axis, keepdims=True)  # 保持数据维度
            x_var = np.var(data, axis=axis, keepdims=True)
            return (data - x_mean) / (np.sqrt(x_var) + 1e-8)
        elif method == 'maxmin':
            x_max = np.max(data, axis=axis, keepdims=True)
            x_min = np.min(data, axis=axis, keepdims=True)
            return (data - x_min) / ((x_max - x_min) + 1e-8)

    def __getitem__(self, item):
        data = self.data[item]
        # data = self.normalized(data, axis=-1)

        data = torch.tensor(data, dtype=torch.float32).unsqueeze(0)
        label = self.label[item]
        label = torch.tensor(label, dtype=torch.int32)

        return data, label

def performance_metrics(true, predictions, labels):
    #loop over each row, and then get the index corresponding to the max probability
    predictions_class = []
    for prediction in predictions:
        for row in prediction:
            predictions_class.append(np.argmax(row))

    #repeat for the true labels
    true_class = []
    for true_row in true:
        for row in true_row:
            true_class.append(np.argmax(row))

    #calculate confusion matrix
    conf_mat = confusion_matrix(true_class, predictions_class)
    conf_mat = pd.DataFrame(conf_mat, columns=labels, index=labels)

    #calculate per class f1
    f1 = f1_score(true_class, predictions_class, average=None)
    f1 = pd.Series(f1, index=labels)

    return conf_mat, f1, predictions_class, true_class

def load_data():
    spec_files = glob('split_data/*.mat')
    data_lst = []
    label_lst = []
    for spec_file in spec_files:
        data = loadmat(spec_file)

        _data = data['data']
        _label = data['label'][0]

        label_4_inds = np.where(_label == 4)[0]
        label_5_inds = np.where(_label == 5)[0]
        _label[label_4_inds] = 3
        _label[label_5_inds] = 4

        data_lst.append(_data)
        label_lst.append(_label)

    data_lst = np.concatenate(data_lst, axis=0)
    label_lst = np.concatenate(label_lst, axis=0)

    #gan_spec_data = loadmat('DCGAN/gen_spec/gen_spec.mat')
    #data_lst = np.concatenate([data_lst, gan_spec_data['data']], axis=0)
    #label_lst = np.concatenate([label_lst, gan_spec_data['label'][0]], axis=0)

    return data_lst, label_lst

if __name__ == '__main__':
    BATCH_SIZE = 16
    EPOCH = 50
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger = GetLogging.get_logger('Sleep')

    data_lst, label_lst = load_data()
    train_data, val_data, train_label, val_label = train_test_split(data_lst, label_lst, test_size=0.3, shuffle=True, random_state=0)

    train_set = ConfuseDataset(data=[train_data, train_label])
    val_set = ConfuseDataset(data=[val_data, val_label])

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=True)

    model = InceptionV3(num_classes=5).to(device)

    model_name = model.__class__.__name__
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1E-5)

    model_ema = ModelEma(model, decay=0.99996, device='', resume='')

    lf = lambda x: ((1 + math.cos(x * math.pi / EPOCH)) / 2) * (1 - 1e-4) + 1e-4  # cosine
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    best_loss = 9e10000
    best_acc = 0
    flag = 0

    train_loss_lst, train_acc_lst, val_loss_lst, val_acc_lst = [], [], [], []
    val_auc, val_f1 = [], []
    best_cm = None
    best_conf, best_f1 = None, None

    for epoch in range(EPOCH):
        # train
        train_loss, train_acc = train_one_epoch(model=model,
                                                optimizer=optimizer,
                                                data_loader=train_loader,
                                                device=device,
                                                epoch=epoch,
                                                criterion=criterion,
                                                model_ema=model_ema)

        if train_loss is None and train_acc is None:
            break

        scheduler.step()

        # validate
        val_loss, val_acc, AUC, f1, CM, conf_mat = evaluate(model=model,
                                                  data_loader=val_loader,
                                                  device=device,
                                                  criterion=criterion,
                                                  epoch=epoch)

        train_loss_lst.append(train_loss)
        train_acc_lst.append(train_acc)
        val_loss_lst.append(val_loss)
        val_acc_lst.append(val_acc)
        val_auc.append(AUC)
        # val_f1.append(f1)

        if epoch >= 1:
            if val_acc >= best_acc:
                best_loss = train_loss
                best_acc = val_acc
                best_cm = CM
                best_conf = conf_mat
                best_f1 = f1
                save_folder = os.path.join('weights')
                if not os.path.exists(save_folder):
                    os.makedirs(save_folder)

                torch.save(model.state_dict(), os.path.join(save_folder, f'{model_name}.pth'))

        logger.info(f"Epoch: {epoch}, train loss: {train_loss},"
                    f" test loss: {val_loss}, test acc: {val_acc}")

    train_loss_lst = np.array(train_loss_lst).reshape(-1, 1)
    train_acc_lst = np.array(train_acc_lst).reshape(-1, 1)
    val_loss_lst = np.array(val_loss_lst).reshape(-1, 1)
    val_acc_lst = np.array(val_acc_lst).reshape(-1, 1)
    val_auc = np.array(val_auc).reshape(-1, 1)
    # val_f1 = np.array(val_f1).reshape(-1, 1)

    save_folder = os.path.join('results')
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    saveData = np.concatenate([train_loss_lst, train_acc_lst, val_loss_lst, val_acc_lst, val_auc], axis=1)
    col = ['train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'val_auc']
    saveData_frame = pd.DataFrame(saveData, columns=col)
    saveData_frame.to_csv(os.path.join(save_folder, f'{model_name}.csv'))

    cm = pd.DataFrame(best_cm)
    cm.to_csv(os.path.join(save_folder, f'{model_name}_cm.csv'))

    print(best_conf)
    print(best_f1)
