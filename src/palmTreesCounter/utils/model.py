import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_model(num_classes: int, image_size: int, pretrained: bool = False):
    """
    Build the Faster R-CNN used everywhere in the project (base model, training, evaluation).

    image_size must match the size the dataset resizes images to (params.yaml IMAGE_SIZE).
    Faster R-CNN otherwise rescales every image to 800 px internally, which uses ~6x
    the memory at IMAGE_SIZE=320 and pushes a 16 GB Mac's GPU (MPS) into swap.
    """
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT" if pretrained else None,
        weights_backbone=None,
        min_size=image_size,
        max_size=image_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
