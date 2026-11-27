import numpy as np
from sklearn import metrics


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"
    s = "\n"
    s += "================================ Each dataset best metric ================================ \n"
    for key, value in metric_dict.items():
        if key != 'avg':
            s += f"| {key}: "
            for k, v in value.items():
                s += f" {k}={v} "
            s += "| \n"
        else:
            s += "============================================================================================= \n"
            s += "================================== Average best metric ====================================== \n"
            for avg_key, avg_value in value.items():
                if avg_key == 'dataset_dict':
                    for name, v in avg_value.items():
                        s += f"| {name}: {v} | \n"
                else:
                    s += f"| avg {avg_key}: {avg_value} | \n"
    s += "============================================================================================="
    return s


def get_test_metrics(y_pred, y_true, img_names):
    """Test metrics over one dataset.

    `img_names` is the dataset's list of samples. For frame-level models each entry is one
    frame path and `video_auc` averages frame scores per video folder. For video-level
    models (MoSTE) each entry is a clip (list of frame paths) and `video_auc` is the
    clip-level AUC, identical to `auc`.
    """
    def get_video_metrics(image, pred, label):
        result_dict = {}
        new_label = []
        new_pred = []
        for item in np.transpose(np.stack((image, pred, label)), (1, 0)):
            # group frames by their parent folder (= video)
            s = item[0]
            parts = s.split('\\') if '\\' in s else s.split('/')
            video = parts[-2]
            result_dict.setdefault(video, []).append(item)

        for video in result_dict.values():
            pred_sum, label_sum, leng = 0, 0, 0
            for frame in video:
                pred_sum += float(frame[1])
                label_sum += int(frame[2])
                leng += 1
            new_pred.append(pred_sum / leng)
            new_label.append(int(label_sum / leng))
        fpr, tpr, _ = metrics.roc_curve(new_label, new_pred)
        v_auc = metrics.auc(fpr, tpr)
        fnr = 1 - tpr
        v_eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        return v_auc, v_eer

    y_pred = y_pred.squeeze()
    # auc
    fpr, tpr, _ = metrics.roc_curve(y_true, y_pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    # eer
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    # ap
    ap = metrics.average_precision_score(y_true, y_pred)
    # acc
    prediction_class = (y_pred > 0.5).astype(int)
    correct = (prediction_class == np.clip(y_true, a_min=0, a_max=1)).sum().item()
    acc = correct / len(prediction_class)
    if not isinstance(img_names[0], (list, tuple)):
        # frame-level model: aggregate frames into videos
        try:
            v_auc, _ = get_video_metrics(img_names, y_pred, y_true)
        except Exception as e:
            print(e)
            v_auc = auc
    else:
        # video-level model: one score per clip already
        v_auc = auc

    return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap, 'pred': y_pred, 'video_auc': v_auc, 'label': y_true}
