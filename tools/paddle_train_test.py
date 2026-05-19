import paddle.fluid as fluid
from paddle.fluid.dygraph import Linear, Conv2D, BatchNorm
from paddle.fluid.layers import softmax_with_cross_entropy, accuracy, reshape
import random
import os
import paddle
import numpy as np
from utils import mfcc2 as mfcc

from paddle.fluid.optimizer import Adam
from paddle.fluid.dygraph import to_variable, save_dygraph, load_dygraph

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
    feature = np.concatenate([wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13)], 0)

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


def split_data():
    """
    Split audio data into training and test sets and write to TSV files.
    
    This function reads audio files from train and test directories, extracts labels,
    and writes the file paths and labels to TSV files.
    
    Args:
        None
    
    Returns:
        None: Creates train.tsv and test.tsv files
    """
    root_train = os.path.join(os.getcwd(), "commands", "train")
    root_test = os.path.join(os.getcwd(), "commands", "test")

    train = open('./commands/train.tsv', 'w', encoding='UTF-8')
    test = open('./commands/test.tsv', 'w', encoding='UTF-8')

    for cate in os.listdir(root_train):
        cate_path = os.path.join(root_train, cate)
        for file in os.listdir(cate_path):
            line = '%s\t%s' % (os.path.join(cate_path, file), my_dict[cate])
            train.write(line)
            train.write('\n')

    for cate in os.listdir(root_test):
        cate_path = os.path.join(root_test, cate)
        for file in os.listdir(cate_path):
            line = '%s\t%s' % (os.path.join(cate_path, file), my_dict[cate])
            test.write(line)
            test.write('\n')

    train.close()
    test.close()


class Audio(fluid.dygraph.Layer):
    """
    Convolutional Neural Network for audio classification using PaddlePaddle.
    
    This class implements a CNN model for speech command recognition.
    The network consists of 8 convolutional layers followed by 2 fully connected layers.
    
    Args:
        None
    
    Attributes:
        conv1-conv8 (Conv2D): Convolutional layers with increasing channels
        fc1-fc2 (Linear): Fully connected layers for classification
    """
    
    def __init__(self):
        super(Audio, self).__init__()
        self.conv1 = Conv2D(13, 16, 3, 1, 1)
        self.conv2 = Conv2D(16, 16, (3, 2), (1, 2), (1, 0))
        self.conv3 = Conv2D(16, 32, 3, 1, 1)
        self.conv4 = Conv2D(32, 32, (3, 2), (1, 2), (1, 0))
        self.conv5 = Conv2D(32, 64, 3, 1, 1)
        self.conv6 = Conv2D(64, 64, (3, 2), 2)
        self.conv7 = Conv2D(64, 128, 3, 1, 1)
        self.conv8 = Conv2D(128, 128, (3, 2), (1, 2), (1, 0))
        self.fc1 = Linear(8 * pad_len, 128)
        self.fc2 = Linear(128, len(my_dict))

    def forward(self, inputs, labels=None):
        """
        Forward pass through the network.
        
        Args:
            inputs (paddle.Tensor): Input tensor with shape (batch_size, 13, 3, pad_len)
            labels (paddle.Tensor, optional): Ground truth labels for training. Default None.
        
        Returns:
            tuple or paddle.Tensor: If labels are provided, returns (loss, accuracy).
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
        out = reshape(out, [-1, 8 * pad_len])
        out = self.fc1(out)
        out = self.fc2(out)
        
        if labels is not None:
            loss = softmax_with_cross_entropy(out, labels)
            acc = accuracy(out, labels)
            return loss, acc
        else:
            return out


def train():
    """
    Train the audio classification model using PaddlePaddle.
    
    This function trains the CNN model on the training dataset, evaluates on the test dataset,
    and saves the best model based on validation accuracy.
    
    Args:
        None
    
    Returns:
        None: Trains and saves the model
    """
    train_datas = mydatareader('commands/train.tsv')
    test_datas = mydatareader('commands/test.tsv')

    place = fluid.CPUPlace()
    epochs = 20

    with fluid.dygraph.guard(place):
        model = Audio()
        optimizer = Adam(0.001, parameter_list=model.parameters())
        global_step = 0
        max_acc = 0
        
        for epoch in range(epochs):
            model.train()
            train_reader = reader(train_datas, 10)
            for step, data in enumerate(train_reader):
                signal, label = [to_variable(_) for _ in data]
                loss, acc = model(signal, label)
                if step % 20 == 0:
                    print('train epoch:%d step:%d, loss:%5f acc:%5f' % (epoch, step, loss.numpy().mean(), acc.numpy()))
                    global_step += 1
                loss.backward()
                optimizer.minimize(loss)
                model.clear_gradients()

            model.eval()
            dev_reader = reader(test_datas, 10, False)
            accs = []
            losses = []
            for data in dev_reader:
                signal, label = [to_variable(_) for _ in data]
                loss, acc = model(signal, label)
                losses.append(loss.numpy().mean())
                accs.append(acc.numpy())
            avg_acc = np.array(accs).mean()
            avg_loss = np.array(losses).mean()

            if avg_acc > max_acc:
                max_acc = avg_acc
                print('the best accuracy:%5f' % max_acc)
                save_dygraph(optimizer.state_dict(), './checkpoints/cnn/best_model')
                save_dygraph(model.state_dict(), './checkpoints/cnn/best_model')
            print('dev epoch%d loss:%5f acc:%5f' % (epoch, avg_loss, avg_acc))
        
        print('the best accuracy:%5f' % max_acc)
        save_dygraph(optimizer.state_dict(), './checkpoints/cnn/model_final')
        save_dygraph(model.state_dict(), './checkpoints/cnn/model_final')


def asr_test():
    """
    Test the trained model on test dataset.
    
    This function loads the best model and performs inference on the test dataset,
    printing predictions.
    
    Args:
        None
    
    Returns:
        None: Prints prediction results
    """
    test_datas = mydatareader('commands/test.tsv')
    print('%d data in test set' % len(test_datas))
    
    with fluid.dygraph.guard(fluid.CPUPlace()):
        model = Audio()
        model.eval()
        params_dict, _ = load_dygraph('./checkpoints/cnn/best_model')
        model.set_dict(params_dict)
        test_reader = reader(test_datas, 1, False)
        
        for data in test_reader:
            signal, label = [to_variable(_) for _ in data]
            out = model(signal)
            out = out.numpy()[0]
            idx = np.argmax(out)
            print("预测: ", idx, "\t真实: ", label.numpy())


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
    params_dict, _ = load_dygraph('./checkpoints/cnn/best_model')
    model.set_dict(params_dict)
    save_path = './checkpoints/cnn/AudioModelOnnx'
    x_spec = paddle.static.InputSpec([None, 13, 3, pad_len], 'float32', 'input')
    paddle.onnx.export(model, save_path, input_spec=[x_spec], opset_version=11)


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
    ort_session = onnxruntime.InferenceSession('./checkpoints/cnn/AudioModelOnnx.onnx',
                                               providers=['CPUExecutionProvider', ])
    model_inputs = ort_session.get_inputs()

    test_datas = mydatareader('commands/test.tsv')
    test_reader = reader(test_datas, 1, False)
    nums = len(test_datas)
    i = 0
    aa = []
    
    for data in test_reader:
        signal, label = data
        ort_inputs = {model_inputs[0].name: signal}
        out = ort_session.run(None, ort_inputs)[0]
        out = out.reshape(-1)
        idx = np.argmax(out)
        
        if idx == label[0][0]:
            i += 1
            aa.append(out[idx])
        else:
            print("gt: ", idx, "pre: ", label[0][0], "score: ", out[idx])
    
    print("Totle %d, Pred:%d Accuracy: %.2f" % (nums, i, i * 100 / nums))
    print(np.mean(np.array(aa)))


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


def single_inference():
    """
    Perform single audio file inference using ONNX model.
    
    This function loads an ONNX model and performs inference on a single audio file,
    printing the predicted label.
    
    Args:
        None
    
    Returns:
        None: Prints prediction result
    """
    import onnxruntime
    ort_session = onnxruntime.InferenceSession('AudioModelOnnx.onnx',
                                               providers=['CPUExecutionProvider', ])
    model_inputs = ort_session.get_inputs()

    wav_path = r'F:\ASR\GMMRecognition\data_speech_commands\test\bird\0b56bcfe_nohash_0.wav'

    wav_feature = mfcc(wav_path)
    print("mfcc_feat: ", wav_feature.shape)

    feature = np.concatenate([wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13), wav_feature.reshape(1, -1, 13)], 0)

    if feature.shape[1] > pad_len:
        feature = feature[:, :pad_len, :]
    else:
        feature = np.pad(feature, ((0, 0), (0, pad_len - feature.shape[1]), (0, 0)), 'constant')

    feature = feature.transpose((2, 0, 1))
    feature = feature[np.newaxis, :]
    feature = np.concatenate(feature, 0).reshape(-1, 13, 3, pad_len).astype('float32')

    my_dict2 = {**my_dict, **{value: key for key, value in my_dict.items()}}

    ort_inputs = {model_inputs[0].name: feature}
    out = ort_session.run(None, ort_inputs)[0]
    out = out.reshape(-1)
    idx = np.argmax(out)
    print(out, idx, my_dict2[idx])


if __name__ == '__main__':
    pad_len = 128
    train()
    # asr_test()
    # to_onnx()
    # onnx_inference()
    # single_inference()