from rknn.api import RKNN
import cv2
import numpy as np


def show_outputs(output):
    """
    Display the top 5 predicted classes with their probabilities.
    
    This function sorts the output probabilities in descending order and prints
    the top 5 predictions with their indices and values.
    
    Args:
        output (numpy.ndarray): Model output probabilities
    
    Returns:
        None: Prints top 5 predictions
    """
    output_sorted = sorted(output, reverse=True)
    top5_str = '\n----------top5-----------\n'
    
    for i in range(5):
        value = output_sorted[i]
        index = np.where(output == value)
        
        for j in range(len(index)):
            if (i + j) >= 5:
                break
            if value > 0:
                top1 = "{}:{}\n".format(index[j], value)
            else:
                top1 = "-1:0.0\n"
            top5_str += top1
    
    print(top5_str)


def show_perfs(perfs):
    """
    Display model performance metrics.
    
    This function prints the performance metrics of the RKNN model inference.
    
    Args:
        perfs (dict): Performance metrics dictionary
    
    Returns:
        None: Prints performance metrics
    """
    perfs = "perfs:{}\n".format(perfs)
    print(perfs)


def softmax(x):
    """
    Compute softmax activation function.
    
    Args:
        x (numpy.ndarray): Input array
    
    Returns:
        numpy.ndarray: Softmax probabilities
    """
    return np.exp(x) / sum(np.exp(x))


def rknn_inference():
    """
    Perform inference using RKNN model.
    
    This function demonstrates how to load an RKNN model, initialize the runtime,
    and perform inference on an image. It shows how to use RKNN for edge deployment.
    
    Args:
        None
    
    Returns:
        None: Performs inference and prints results
    """
    rknn = RKNN(verbose=True)

    rknn.load_rknn(path="resnet18.rknn")
    rknn.export_rknn(export_path="resnet18.rknn")

    rknn.init_runtime(
        target="rk3588",
        target_sub_class=None,
        device_id=None,
        perf_debug=False,
        eval_mem=False,
        async_mode=False,
        core_mask=RKNN.NPU_CORE_AUTO,
    )

    img = cv2.imread(
        filename="space_shuttle_224.jpg",
        flags=None
    )

    cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    outputs = rknn.inference(
        inputs=[img],
        data_format="nhwc",
    )

    show_outputs(softmax(np.array(outputs[0][0])))
    rknn.release()


if __name__ == '__main__':
    rknn_inference()