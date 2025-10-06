import numpy as np
import pandas as pd
import os
from glob import glob
import matplotlib.pyplot as plt
import itertools
from sklearn.metrics import confusion_matrix
import collections

# 显示混淆矩阵
def plot_confuse(cm, name):
    plt.figure()
    # 指定分类类别
    classes = len(cm)
    title=f'{name} Confusion matrix'
    #混淆矩阵颜色风格
    cmap=plt.cm.Blues
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(classes)
    plt.tick_params(labelsize=9)

    plt.xticks(tick_marks, list(range(classes)), rotation=0)
    plt.yticks(tick_marks, list(range(classes)), rotation=90)
    thresh = cm.max() / 2.
    # 按照行和列填写百分比数据
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, '{:.2f}'.format(cm[i, j]), horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.gcf().subplots_adjust(top=0.93, bottom=0.13)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig('{}_cm.png'.format(name))
    plt.show()

if __name__ == '__main__':
    models = glob('results/*')

    cmFile = os.path.join(f'results/InceptionV3_raw_cm.csv')
    res_file = os.path.join(f'results/InceptionV3.csv')

    cm_data = pd.read_csv(cmFile).values[:, 1:]
    plot_confuse(cm_data, 'CNNLSTM')

    result_info = pd.read_csv(res_file)
    train_loss = result_info['train_loss'].values
    train_accuracy = result_info['train_accuracy'].values
    test_loss = result_info['val_loss'].values
    test_acc = result_info['val_accuracy'].values

    plt.plot(range(len(train_loss)), train_loss, label='train_loss')
    plt.plot(range(len(test_loss)), train_loss, label='test_loss')
    plt.title('Loss')
    plt.legend()
    plt.savefig(f'loss.png')
    plt.show()

    plt.plot(range(len(train_accuracy)), train_accuracy, label='train_accuracy')
    plt.plot(range(len(test_acc)), test_acc, label='test_acc')
    plt.title('Accuracy')
    plt.legend()
    plt.savefig(f'accuracy.png')
    plt.show()

