import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from utils import mfcc2 as mfcc

my_dict = {'不会': 0, '不可以': 1, '不同意': 2, '不好': 3, '不愿意': 4, '不是': 5, '不知道': 6, '不能': 7,
           '不行': 8,
           '会': 9, '可以': 10, '同意': 11, '否': 12, '好': 13, '好的': 14, '愿意': 15, '是': 16, '是的': 17,
           '有': 18,
           '没有': 19, '知道': 20, '能': 21, '行': 22}


def get_my_mfcc(audio_path):
    """
    Extract and preprocess MFCC features for audio classification.
    
    This function extracts MFCC features from audio file, concatenates them across
    multiple time steps, pads or truncates to fixed length, and reshapes for model input.
    
    Args:
        audio_path (str): Path to the WAV audio file
    
    Returns:
        numpy.ndarray: Preprocessed MFCC features with shape (1, 13, 3, pad_len)
    """
    wav_feature = mfcc(audio_path, delta=2)
    feature = np.concatenate(
        [wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13)], 0)

    if feature.shape[1] > pad_len:
        feature = feature[:, :pad_len, :]
    else:
        feature = np.pad(feature, ((0, 0), (0, pad_len - feature.shape[1]), (0, 0)), 'constant')

    feature = feature.transpose((2, 0, 1))
    feature = feature[np.newaxis, :]
    return feature


def mydatareader(tsv):
    """
    Read audio data and labels from TSV file.
    
    This function reads a TSV file containing audio file paths and their corresponding
    labels, extracts MFCC features for each audio file, and returns a list of (feature, label) pairs.
    
    Args:
        tsv (str): Path to the TSV file containing audio paths and labels
    
    Returns:
        list: List of tuples containing (feature, label) pairs
    """
    datas = []
    with open(tsv, 'r', encoding='UTF-8') as f:
        for line in f:
            audio_path, label = line[:-1].split('\t')
            feature = get_my_mfcc(audio_path)
            datas.append([feature, int(label)])
    return datas


def reader(datas, batch_size, is_random=True):
    """
    Generate batches of features and labels for training or testing.
    
    This function creates a generator that yields batches of features and labels.
    It optionally shuffles the data before batching.
    
    Args:
        datas (list): List of (feature, label) pairs
        batch_size (int): Number of samples per batch
        is_random (bool): Whether to shuffle data before batching (default True)
    
    Yields:
        tuple: (features, labels) where features has shape (batch_size, 13, 3, pad_len)
               and labels has shape (batch_size, 1)
    """
    features = []
    labels = []
    if is_random:
        random.shuffle(datas)
    for data in datas:
        feature, label = data
        features.append(feature)
        labels.append(label)
        if len(labels) == batch_size:
            features = np.concatenate(features, 0).reshape(-1, 13, 3, pad_len).astype('float32')
            labels = np.array(labels).reshape(-1, 1).astype('int64')
            yield features, labels
            features = []
            labels = []


def accuracy(output, target):
    """
    Calculate accuracy of predictions.
    
    This function computes the accuracy by comparing predicted labels with ground truth.
    
    Args:
        output (torch.Tensor): Model output logits with shape (batch_size, num_classes)
        target (torch.Tensor): Ground truth labels with shape (batch_size,)
    
    Returns:
        torch.Tensor: Accuracy percentage as a scalar tensor
    """
    with torch.no_grad():
        batch_size = target.size(0)
        pred = torch.argmax(output, dim=1)
        correct = pred.eq(target).float().sum(0)
        acc = correct * 100 / batch_size
    return acc


class Audio(nn.Module):
    """
    Convolutional Neural Network for audio classification.
    
    This class implements a CNN model for speech command recognition.
    The network consists of 8 convolutional layers followed by 2 fully connected layers.
    
    Args:
        None
    
    Attributes:
        conv1-conv8 (nn.Conv2d): Convolutional layers with increasing channels
        fc1-fc2 (nn.Linear): Fully connected layers for classification
        criterion (nn.CrossEntropyLoss): Loss function for training
    """
    
    def __init__(self):
        super(Audio, self).__init__()
        self.conv1 = nn.Conv2d(13, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 16, (3, 2), (1, 2), (1, 0))
        self.conv3 = nn.Conv2d(16, 32, 3, 1, 1)
        self.conv4 = nn.Conv2d(32, 32, (3, 2), (1, 2), (1, 0))
        self.conv5 = nn.Conv2d(32, 64, 3, 1, 1)
        self.conv6 = nn.Conv2d(64, 64, (3, 2), 2)
        self.conv7 = nn.Conv2d(64, 128, 3, 1, 1)
        self.conv8 = nn.Conv2d(128, 128, (3, 2), (1, 2), (1, 0))
        self.fc1 = nn.Linear(8 * pad_len, 128)
        self.fc2 = nn.Linear(128, len(my_dict))
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, inputs, labels=None):
        """
        Forward pass through the network.
        
        Args:
            inputs (torch.Tensor): Input tensor with shape (batch_size, 13, 3, pad_len)
            labels (torch.Tensor, optional): Ground truth labels for training. Default None.
        
        Returns:
            tuple or torch.Tensor: If labels are provided, returns (loss, accuracy).
                                  Otherwise, returns logits.
        """
        out = self.conv1(inputs)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.conv6(out)
        out = self.conv7(out)
        out = self.conv8(out)
        out = out.contiguous().view(-1, 8 * pad_len)
        out = self.fc1(out)
        out = self.fc2(out)
        
        if labels is not None:
            loss = self.criterion(out, labels.squeeze())
            acc = accuracy(out, labels.squeeze())
            return loss, acc
        else:
            return out


def train():
    """
    Train the audio classification model.
    
    This function trains the CNN model on the training dataset, evaluates on the test dataset,
    and saves the best model based on validation accuracy.
    
    Args:
        None
    
    Returns:
        None: Trains and saves the model
    """
    train_datas = mydatareader('commands/train.tsv')
    test_datas = mydatareader('commands/test.tsv')

    device = torch.device("cpu")
    epochs = 20

    model = Audio().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    global_step = 0
    max_acc = 0

    for epoch in range(epochs):
        model.train()
        train_reader = reader(train_datas, 10)
        for step, data in enumerate(train_reader):
            signal, label = [torch.tensor(_, dtype=torch.float32).to(device) for _ in data]
            label = label.long()
            loss, acc = model(signal, label)
            if step % 20 == 0:
                print('train epoch:%d step:%d, loss:%5f acc:%5f' % (epoch, step, loss.item(), acc.item()))
                global_step += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        dev_reader = reader(test_datas, 10, False)
        accs = []
        losses = []
        with torch.no_grad():
            for data in dev_reader:
                signal, label = [torch.tensor(_, dtype=torch.float32).to(device) for _ in data]
                label = label.long()
                loss, acc = model(signal, label)
                losses.append(loss.item())
                accs.append(acc.item())
        avg_acc = np.mean(accs)
        avg_loss = np.mean(losses)

        if avg_acc > max_acc:
            max_acc = avg_acc
            print('the best accuracy:%5f' % max_acc)
            torch.save(model.state_dict(), './checkpoints/torch/best_model.pth')
        print('dev epoch%d loss:%5f acc:%5f' % (epoch, avg_loss, avg_acc))

    print('the best accuracy:%5f' % max_acc)
    torch.save(model.state_dict(), './checkpoints/torch/model_final.pth')


def asr_test():
    """
    Test the trained model on test dataset.
    
    This function loads the best model and performs inference on the test dataset,
    printing predictions and accuracy.
    
    Args:
        None
    
    Returns:
        None: Prints prediction results and accuracy
    """
    with torch.no_grad():
        test_datas = mydatareader('commands/test.tsv')
        model = Audio()
        model.eval()
        model.load_state_dict(torch.load('./checkpoints/torch/best_model.pth'))
        test_reader = reader(test_datas, 1, False)
        nums = len(test_datas)
        i = 0
        for data in test_reader:
            signal, label = [torch.tensor(_, dtype=torch.float32) for _ in data]
            out = model(signal)
            out = torch.softmax(torch.squeeze(out, 0), 0)
            out = out.numpy()
            idx = np.argmax(out)
            score = out[idx]
            if int(idx) == label.numpy()[0][0]:
                i += 1
            print("预测: ", idx, "\t真实: ", label.numpy()[0][0], "\tscore: ", score)
            exit()
        print("acc: ", round(i / nums, 3))


def to_onnx():
    """
    Export trained model to ONNX format.
    
    This function loads the best model and exports it to ONNX format for inference.
    
    Args:
        None
    
    Returns:
        None: Exports model to ONNX file
    """
    model = Audio()
    model.eval()
    model.load_state_dict(torch.load('./checkpoints/torch/best_model.pth'))

    input = torch.rand(1, 13, 3, pad_len)
    output = model(input)
    torch.onnx.export(model,
                      input,
                      "./checkpoints/torch/best_model.onnx",
                      export_params=True,
                      opset_version=11,
                      verbose=False,
                      input_names=["input"],
                      output_names=["output"],
                      )
    print("Exporting onnx successfully!")


def softmax(x):
    """
    Compute softmax activation function.
    
    Args:
        x (numpy.ndarray): Input array
    
    Returns:
        numpy.ndarray: Softmax probabilities
    """
    x -= np.max(x, axis=1, keepdims=True)
    f_x = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)
    return f_x


def onnx_inference():
    """
    Perform inference using ONNX model.
    
    This function loads an ONNX model and performs inference on the test dataset,
    calculating and printing overall accuracy.
    
    Args:
        None
    
    Returns:
        None: Prints inference results and accuracy
    """
    import onnxruntime
    ort_session = onnxruntime.InferenceSession('./checkpoints/torch/best_model.onnx',
                                               providers=['CPUExecutionProvider', ])
    model_inputs = ort_session.get_inputs()

    test_datas = mydatareader('commands/test.tsv')
    test_reader = reader(test_datas, 1, False)
    nums = len(test_datas)
    i = 0
    for data in test_reader:
        signal, label = data
        ort_inputs = {model_inputs[0].name: signal}
        out = ort_session.run(None, ort_inputs)[0]
        out = softmax(out)
        out = np.squeeze(out)
        idx = np.argmax(out)
        if idx == label[0][0]:
            i += 1
        else:
            print("pre: ", idx, "gt: ", label[0][0], "score: ", out[idx])
    print("Totle %d, Pred:%d Accuracy: %.2f" % (nums, i, i * 100 / nums))


if __name__ == '__main__':
    pad_len = 128
    # train()
    # asr_test()
    # to_onnx()
    onnx_inference()