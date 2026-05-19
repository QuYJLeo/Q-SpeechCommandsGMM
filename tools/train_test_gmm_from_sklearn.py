# -*- coding: utf-8 -*-
# import sklearn
# print(sklearn.__version__)  #  1.3.2
import os.path
import numpy as np
from utils import mfcc2
from sklearn.mixture import GaussianMixture
from joblib import dump, load
from skl2onnx import convert_sklearn, to_onnx
from skl2onnx.common.data_types import FloatTensorType
# import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
def train_model_gmm(train_dir):
    """
    :param train_dir: derivative order, default order is 2
    :return: gmm_models
    """
    gmm_models = []
    for cate in os.listdir(train_dir):
        cate_dir = os.path.join(train_dir, cate)

        # start training
        X = np.array([])
        train_files = [x for x in os.listdir(cate_dir) if x.endswith('.wav')]

        for file_name in train_files:
            file_path = os.path.join(cate_dir, file_name)
            # get mfcc feature and ignore the warning
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                features_mfcc = mfcc2(file_path)
            # append mfcc to X
            if len(X) == 0:
                X = features_mfcc
            else:
                X = np.append(X, features_mfcc, axis=0)
        print(cate, "X shape: ", X.shape)


        # # 定义要测试的 n_components 范围
        # n_components_range = range(1, 31)
        # # 初始化 AIC 和 BIC 列表
        # bics = []
        # # 对每个 n_components 值训练 GMM 模型
        # for n_components in tqdm(n_components_range):
        #     gmm = GaussianMixture(n_components=n_components, covariance_type='diag', random_state=42)
        #     gmm.fit(X)
        #     bics.append(gmm.bic(X))
        # # # 绘制 AIC 和 BIC 图形
        # # plt.figure(figsize=(10, 6))
        # # plt.plot(n_components_range, bics, label='BIC')
        # # plt.xlabel('Number of Components')
        # # plt.ylabel('Criterion Value')
        # # plt.legend(loc='best')
        # # plt.title('AIC and BIC vs Number of Components')
        # # plt.show()
        # # 找到最小 AIC 和 BIC 对应的 n_components
        # best_n_components_bic = np.argmin(bics) + 1
        # print(cate, "Best number of components according to BIC:", best_n_components_bic)


        # get the gmm model
        model = GaussianMixture(n_components=8, covariance_type='diag')
        # fit gmm model
        np.seterr(all='ignore')
        model.fit(X)
        gmm_models.append((model, cate))
        print(cate, " fit finsh")

        filepath = os.path.join(os.getcwd(), "checkpoints", "gmm")
        if not os.path.exists(filepath):
            os.makedirs(filepath)
        filename = os.path.join(filepath, f'{cate}.joblib')
        dump(model, filename)
        print(cate, "joblib模型保存成功")

        onnx_model_path = os.path.join(os.getcwd(), "checkpoints", 'gmm_onnx')
        if not os.path.exists(onnx_model_path):
            os.makedirs(onnx_model_path)

        initial_type = [('float_input', FloatTensorType([None, 13]))]

        # 将 Scikit-learn 模型转换为 ONNX 格式
        # onnx_model = convert_sklearn(model, name=label, initial_types=initial_type, options=options)
        onnx_model = to_onnx(model, X.astype(np.float32), initial_types=initial_type, options={id(model): {"score_samples": True}})

        save_path = os.path.join(onnx_model_path, str(cate)+'.onnx')
        with open(save_path, "wb") as f: # 保存为 ONNX 文件
            f.write(onnx_model.SerializeToString())
        print(cate, "onnx模型保存成功")



    return gmm_models


def estimate_log_prob(X, means, covariances, covariance_type='diag'):
    n_samples, n_features = X.shape
    n_components = means.shape[0]

    log_prob = np.empty((n_samples, n_components))

    for k in range(n_components):
        diff = X - means[k]

        if covariance_type == 'full':
            cov_inv = np.linalg.inv(covariances[k])
            log_det = np.linalg.slogdet(covariances[k])[1]
        elif covariance_type == 'diag':
            cov_inv = 1.0 / covariances[k]
            log_det = np.sum(np.log(covariances[k]))
        elif covariance_type == 'spherical':
            cov_inv = 1.0 / covariances[k]
            log_det = n_features * np.log(covariances[k])
        else:
            raise ValueError(f"Unsupported covariance_type: {covariance_type}")

        if covariance_type == 'full':
            log_prob[:, k] = -0.5 * np.sum(np.dot(diff, cov_inv) * diff, axis=1)
        else:  # 'diag' or 'spherical'
            log_prob[:, k] = -0.5 * np.sum(diff ** 2 * cov_inv, axis=1)

        log_prob[:, k] -= 0.5 * (n_features * np.log(2 * np.pi) + log_det)

    return log_prob

def calculate_score(gmm, X):
    # 计算各个高斯成分的 log_prob
    # 方法1
    # log_prob = gmm._estimate_log_prob(X)
    # 方法2
    log_prob = estimate_log_prob(X, gmm.means_, gmm.covariances_)
    # print("log_prob: ", log_prob.shape)



    # 加上混合权重的对数
    weighted_log_prob = log_prob + np.log(gmm.weights_)

    # 对每个样本，对所有成分的 log_prob 取 logsumexp
    log_prob_samples = np.log(np.sum(np.exp(weighted_log_prob), axis=1))
    # 所有样本在模型下的平均对数似然
    log_likelihood = np.mean(log_prob_samples)
    return log_likelihood



def predict_gmm(gmm_models, test_files):
    """
    :param gmm_models: trained hmm models
    :param test_files: test files
    """
    count = 0
    pred_true = 0
    right_sc, err_sc = [], []
    for test_file in test_files:
        # get mfcc feature and ignore the warning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            features_mfcc = mfcc2(test_file)

        # print("test file: ", test_file, features_mfcc.shape)
        # calculate the score and get the maximum score
        max_score = -float('inf')
        predicted_label = ""
        for item in gmm_models:
            model, label = item

            # # 方法1  sklearn score 求score
            # score = model.score(features_mfcc)

            # 方法2 sklearn score_samples 求score
            score_samples = model.score_samples(features_mfcc)
            # 计算所有样本的对数概率密度总和
            log_prob_total = np.sum(score_samples)
            # 计算模型的平均对数概率密度 (即 score)
            average_log_prob = log_prob_total / features_mfcc.shape[0]


            # # 方法3 计算模型的平均对数概率密度
            # log_likelihood = calculate_score(model, features_mfcc)
            # print("score: ", score, "prob: ", log_likelihood, "average_log_prob: ", average_log_prob)

            score = average_log_prob
            if score > max_score:
                max_score = score
                predicted_label = label

        gt = test_file.split("\\")[5]
        print("gt: ", gt, "\tpred： ", predicted_label, "\tmax_score: ", max_score)

        # determine if the prediction is correct
        count += 1
        if gt == predicted_label:
            pred_true += 1
            right_sc.append(max_score)
        else:
            err_sc.append(max_score)

    print("---------- GMM (GaussianMixture) ----------")
    print("Test num: %d, Predict true num: %d"%(count, pred_true))
    print("Accuracy: %.2f" % (pred_true / count))
    print("Right score: ", np.mean(np.array(right_sc)))
    print("Error score: ", np.mean(np.array(err_sc)))


if __name__ == '__main__':
    mode = "train"
    model_path = os.path.join(os.getcwd(), "checkpoints", "gmm")
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    train_dir = r'F:\ASR\GMMRecognition\commands\train'
    test_dir = r'F:\ASR\GMMRecognition\commands\test'

    if mode == "train":
        # train the model
        gmm_models = train_model_gmm(train_dir)
    else:
        # 加载模型
        gmm_models = []
        for ckpt in os.listdir(model_path):
            label = ckpt.split('_')[-1].split('.')[0]
            model = load(os.path.join(model_path, ckpt))
            gmm_models.append((model, label))


        # append all test records and start digit recognition
        test_files = []
        for root, dirs, files in os.walk(test_dir):
            for file in files:
                # Make sure the suffix is correct and avoid the influence of hidden files
                if os.path.splitext(file)[1] == '.wav':
                    test_files.append(os.path.join(root, file))
        predict_gmm(gmm_models, test_files)

