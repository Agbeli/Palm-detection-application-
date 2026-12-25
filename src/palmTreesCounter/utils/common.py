import os
from box.exceptions import BoxValueError
import yaml
from palmTreesCounter import logger
from ensure import ensure_annotations
from box import ConfigBox
from pathlib import Path


@ensure_annotations
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    """reads and returns yaml file

    Args:
        path_to_yaml (str): path like input

    Raises:
        ValueError: if yaml file is empty
        e: empty file

    Returns:
        ConfigBox: ConfigBox type
    """
    try:
        with open(path_to_yaml) as yaml_file:
            content = yaml.safe_load(yaml_file)
            logger.info(f"yaml file: {path_to_yaml} loaded successfully")
            return ConfigBox(content)
    except BoxValueError:
        raise ValueError("yaml file is empty")
    except Exception as e:
        raise e


@ensure_annotations
def create_directories(path_to_directories: list, verbose=True):
    """create list of directories

    Args:
        path_to_directories (list): list of path of directories
        ignore_log (bool, optional): ignore if multiple dirs is to be created. Defaults to False.
    """
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logger.info(f"Created directory at: {path}")

def get_device():
    """Pick the best available device: CUDA (cloud/NVIDIA GPU), MPS (Apple Silicon Mac), else CPU."""
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")
    return device


def log_model_to_mlflow(model, registered_model_name: str):
    """Log a PyTorch model to MLflow; uses the pickle format on MLflow 3 (whose default 'pt2' needs an input example)."""
    import inspect
    import mlflow.pytorch

    kwargs = {"registered_model_name": registered_model_name}
    if "serialization_format" in inspect.signature(mlflow.pytorch.log_model).parameters:
        kwargs["serialization_format"] = "pickle"
    try:
        mlflow.pytorch.log_model(model, "model", **kwargs)
    except Exception as e:
        # e.g. no DagsHub credentials: keep the run going, the weights are already saved locally
        logger.warning(f"Could not log/register model in MLflow ({e.__class__.__name__}: {str(e)[:200]}). "
                       "Set MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD for DagsHub to enable it.")
