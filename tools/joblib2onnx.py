import os
from joblib import load
from skl2onnx import convert_sklearn, to_onnx
from skl2onnx.common.data_types import FloatTensorType


def convert_joblib_to_onnx():
    """
    Convert scikit-learn models from joblib format to ONNX format.
    
    This function loads GMM models saved in joblib format and converts them to ONNX format
    for deployment. The converted models are saved to a separate directory.
    
    Args:
        None
    
    Returns:
        None: Converts and saves models as ONNX files
    """
    name = "gmm_from_skleran"
    joblib_models = []
    model_path = os.path.join(os.getcwd(), "checkpoints", name)
    onnx_model_path = os.path.join(os.getcwd(), "checkpoints", str(name + '_onnx'))
    
    if not os.path.exists(onnx_model_path):
        os.mkdir(onnx_model_path)

    for ckpt in os.listdir(model_path):
        label = ckpt.split('_')[-1].split('.')[0]
        model = load(os.path.join(model_path, ckpt))
        joblib_models.append((model, label))

    for model, label in joblib_models:
        print(label)
        initial_type = [('float_input', FloatTensorType([None, 39]))]
        options = {id(model): {"score_samples": True}}
        onnx_model = to_onnx(model, initial_types=initial_type, options=options)

        save_path = os.path.join(onnx_model_path, str(name + '_' + label + '.onnx'))
        with open(save_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        break


if __name__ == '__main__':
    convert_joblib_to_onnx()