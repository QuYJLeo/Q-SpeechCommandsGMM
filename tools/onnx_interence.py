from utils import mfcc2
import numpy as np
import warnings
import os
import onnxruntime as ort
ort.set_default_logger_severity(3)


def asr_test():
    """
    Perform ASR testing on test dataset using GMM ONNX models.
    
    This function loads multiple GMM ONNX models, performs inference on all test audio files,
    and calculates overall accuracy. It uses log-likelihood scoring to determine the best
    matching model for each audio sample.
    
    Args:
        None
    
    Returns:
        None: Prints test results and accuracy statistics
    """
    test_dir = r'F:\ASR\GMMRecognition\commands\test'
    model_path = os.path.join(os.getcwd(), "checkpoints", "gmm_onnx")

    onx_models = []
    for ckpt in os.listdir(model_path):
        label = ckpt.split('_')[-1].split('.')[0]
        onx_path = os.path.join(model_path, ckpt)
        session = ort.InferenceSession(onx_path, providers=['CUDAExecutionProvider'])
        onx_models.append((session, label))
    print("model init")

    test_files = []
    for root, dirs, files in os.walk(test_dir):
        for file in files:
            if os.path.splitext(file)[1] == '.wav':
                test_files.append(os.path.join(root, file))

    count = 0
    pred_true = 0
    right_sc, err_sc = [], []
    
    for test_file in test_files:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            features_mfcc = mfcc2(test_file)

        max_score = -float('inf')
        predicted_label = ""
        
        for item in onx_models:
            session, label = item
            input_name = session.get_inputs()[0].name
            result = session.run(None, {input_name: features_mfcc})
            score_samples = result[2]

            log_prob_total = np.sum(score_samples)
            average_log_prob = log_prob_total / features_mfcc.shape[0]

            if average_log_prob > max_score:
                max_score = average_log_prob
                predicted_label = label

        gt = test_file.split("\\")[5]
        print("gt: ", gt, "pre: ", predicted_label, "\tmax: ", max_score)
        count += 1
        
        if gt == predicted_label:
            pred_true += 1
            right_sc.append(max_score)
        else:
            err_sc.append(max_score)

    print("---------- Onnx Inference ----------")
    print("Test : %d, Pred True: %d"%(count, pred_true))
    print("Accuracy: %.2f" % (pred_true / count))
    print("Right min score: ", np.min(np.array(right_sc)))
    print("Error max score: ", np.max(np.array(err_sc)), "\tmean score: ", np.mean(np.array(err_sc)))


def onnx_inference():
    """
    Perform single audio file inference using GMM ONNX models.
    
    This function loads multiple GMM ONNX models and performs inference on a single audio file,
    printing the ground truth and predicted labels.
    
    Args:
        None
    
    Returns:
        None: Prints prediction result for single file
    """
    model_path = os.path.join(os.getcwd(), "checkpoints", "gmm_onnx")

    onx_models = []
    for ckpt in os.listdir(model_path):
        label = ckpt.split('_')[-1].split('.')[0]
        onx_path = os.path.join(model_path, ckpt)
        session = ort.InferenceSession(onx_path, providers=['CUDAExecutionProvider'])
        onx_models.append((session, label))
    print("model init")

    test_file = r'F:\ASR\GMMRecognition\commands\train\不愿意\quyongjie_不愿意.wav'
    features_mfcc = mfcc2(test_file)
    print("features_mfcc: ", features_mfcc)

    max_score = -float('inf')
    predicted_label = ""
    
    for item in onx_models:
        session, label = item
        input_name = session.get_inputs()[0].name
        result = session.run(None, {input_name: features_mfcc})

        score_samples = result[2]
        log_prob_total = np.sum(score_samples)
        average_log_prob = log_prob_total / features_mfcc.shape[0]

        if average_log_prob > max_score:
            max_score = average_log_prob
            predicted_label = label

    gt = test_file.split("\\")[5]
    print("gt: ", gt, "pre: ", predicted_label, "\tmax: ", max_score)


if __name__ == '__main__':
    # asr_test()
    onnx_inference()