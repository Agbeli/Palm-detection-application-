import numpy as np
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def count_palm_trees(predictions):
    """ Count the number of palm trees predicted in the images """
    return sum((pred['labels'] == 1).sum().item() for pred in predictions)


def compute_metrics(predictions, targets):
    """
    Compute detection and counting metrics.

    predictions: list of model outputs, dicts with 'boxes', 'scores', 'labels'
    targets: list of ground-truth dicts with 'boxes', 'labels'

    Returns a dict with:
      map     - COCO mAP averaged over IoU 0.50:0.95
      map_50  - mAP at IoU 0.50
      map_75  - mAP at IoU 0.75
      mae     - mean absolute error of the palm tree count per image
    """
    preds = [{k: p[k].detach().cpu() for k in ('boxes', 'scores', 'labels')} for p in predictions]
    gts = [{k: t[k].detach().cpu() for k in ('boxes', 'labels')} for t in targets]

    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox')
    metric.update(preds, gts)
    result = metric.compute()

    pred_counts = np.array([count_palm_trees([p]) for p in preds])
    gt_counts = np.array([(t['labels'] == 1).sum().item() for t in gts])

    return {
        'map': result['map'].item(),
        'map_50': result['map_50'].item(),
        'map_75': result['map_75'].item(),
        'mae': float(np.mean(np.abs(pred_counts - gt_counts))),
    }
