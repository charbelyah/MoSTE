import numpy as np
import torch
from sklearn import metrics


def calculate_metrics_for_train(label, output):
    """Batch-level AUC / EER / accuracy / AP from logits (B, 2) or probabilities (B,)."""
    if output.size(1) == 2:
        prob = torch.softmax(output, dim=1)[:, 1]
    else:
        prob = output

    # Accuracy
    _, prediction = torch.max(output, 1)
    correct = (prediction == label).sum().item()
    accuracy = correct / prediction.size(0)

    # Average precision
    y_true = label.cpu().detach().numpy()
    y_pred = prob.cpu().detach().numpy()
    ap = metrics.average_precision_score(y_true, y_pred)

    # AUC and EER
    try:
        fpr, tpr, _ = metrics.roc_curve(label.squeeze().cpu().numpy(),
                                        prob.squeeze().cpu().numpy(),
                                        pos_label=1)
    except Exception:
        # a single sample in the batch
        return None, None, accuracy, ap

    if np.isnan(fpr[0]) or np.isnan(tpr[0]):
        # the batch contains only real or only fake samples
        auc, eer = None, None
    else:
        auc = metrics.auc(fpr, tpr)
        fnr = 1 - tpr
        eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]

    return auc, eer, accuracy, ap


class Recorder:
    """Running average of a scalar (None values are ignored)."""

    def __init__(self):
        self.sum = 0
        self.num = 0

    def update(self, item, num=1):
        if item is not None:
            if torch.is_tensor(item):
                item = item.detach().item()
            self.sum += item * num
            self.num += num

    def average(self):
        if self.num == 0:
            return None
        return self.sum / self.num

    def clear(self):
        self.sum = 0
        self.num = 0
