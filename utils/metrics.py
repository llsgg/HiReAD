import numpy as np
from skimage import measure
from sklearn.metrics import auc
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import average_precision_score
from scipy.ndimage import label as cc_label, generate_binary_structure


def compute_aupro(
    anomaly_maps,
    gt_masks,
    fpr_limit=0.3,
    num_thresholds=300,
    connectivity=8,
):
    """Compute region-overlap AUC using the SubspaceAD evaluation protocol."""
    preds = np.stack([np.asarray(item, dtype=np.float32) for item in anomaly_maps])
    gts = np.stack([np.asarray(item, dtype=np.uint8) for item in gt_masks])
    if preds.shape != gts.shape:
        raise ValueError(f"shape mismatch: {preds.shape} vs {gts.shape}")
    if not np.isfinite(preds).all():
        return float("nan")

    structure = generate_binary_structure(2, 2 if connectivity == 8 else 1)
    region_sorted_scores = []
    for image_index in range(gts.shape[0]):
        if gts[image_index].sum() == 0:
            continue
        labeled, region_count = cc_label(gts[image_index], structure=structure)
        for region_index in range(1, region_count + 1):
            region_sorted_scores.append(
                np.sort(preds[image_index][labeled == region_index])
            )
    if not region_sorted_scores:
        return float("nan")

    negative_scores = preds[gts == 0]
    if negative_scores.size == 0:
        return float("nan")
    negative_scores = np.sort(negative_scores)
    negative_count = negative_scores.size

    target_fprs = np.linspace(0.0, fpr_limit, num_thresholds + 1)[1:]
    quantile_indices = np.clip(
        np.floor((1.0 - target_fprs) * (negative_count - 1)).astype(np.int64),
        0,
        negative_count - 1,
    )
    thresholds = negative_scores[quantile_indices]
    false_positive_counts = negative_count - np.searchsorted(
        negative_scores, thresholds, side="left",
    )
    fprs = false_positive_counts.astype(np.float64) / negative_count

    pros = np.zeros(num_thresholds, dtype=np.float64)
    for region_scores in region_sorted_scores:
        overlap_counts = region_scores.size - np.searchsorted(
            region_scores, thresholds, side="left",
        )
        pros += overlap_counts / region_scores.size
    pros /= len(region_sorted_scores)

    order = np.argsort(fprs, kind="stable")
    fprs = np.concatenate([[0.0], fprs[order]])
    pros = np.concatenate([[0.0], pros[order]])
    if fprs[-1] > fpr_limit:
        cut = np.searchsorted(fprs, fpr_limit, side="right")
        f0, f1 = fprs[cut - 1], fprs[cut]
        p0, p1 = pros[cut - 1], pros[cut]
        boundary_pro = (
            p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
            if f1 > f0 else p0
        )
        fprs = np.concatenate([fprs[:cut], [fpr_limit]])
        pros = np.concatenate([pros[:cut], [boundary_pro]])
    elif fprs[-1] < fpr_limit:
        fprs = np.concatenate([fprs, [fpr_limit]])
        pros = np.concatenate([pros, [pros[-1]]])
    return float(np.trapezoid(pros, fprs) / fpr_limit)


def calculate_pr_metrics(gt, scores):
    """Return AP and maximum F1 from one precision-recall curve.

    This matches AnomalyDINO's F1-max definition while avoiding a second sort of
    the full pixel-score array. Values are returned in [0, 1].
    """
    precision, recall, thresholds = precision_recall_curve(gt, scores)
    denominator = precision + recall
    f1_scores = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    finite = np.isfinite(f1_scores)
    max_f1 = float(np.max(f1_scores[finite])) if finite.any() else float("nan")

    # sklearn average_precision_score is the non-interpolated PR integral below.
    average_precision = float(-np.sum(np.diff(recall) * precision[:-1]))
    return average_precision, max_f1


def calculate_max_f1(gt, scores):
    """Backward-compatible maximum-F1 helper."""
    _, max_f1 = calculate_pr_metrics(gt, scores)
    return max_f1


def metric_cal_img(img_scores, gt_list, map_scores=None, use_top1p=False):
    """Calculate image-level metrics.

    Parameters
    ----------
    img_scores : array of image anomaly scores
    gt_list : array of ground truth labels
    map_scores : array of pixel anomaly maps (optional)
    use_top1p : bool
        If True, use img_scores directly (already computed as mean(top1%)).
        If False, fuse img_scores with max(map_scores) via harmonic mean.
    """
    gt_list = np.asarray(gt_list, dtype=int)

    if use_top1p:
        # img_scores already = mean(top 1%) of anomaly map, use directly
        final_scores = np.asarray(img_scores)
    else:
        # Original PromptAD: fuse CLIP text score with VAD max
        max_map_scores = map_scores.reshape(map_scores.shape[0], -1).max(axis=1)
        final_scores = 1.0 / (1.0 / max_map_scores + 1.0 / np.asarray(img_scores))

    img_roc_auc = roc_auc_score(gt_list, final_scores)

    if gt_list.sum() == 0:
        i_aupr = np.nan
        i_f1 = np.nan
    else:
        i_ap, i_f1_raw = calculate_pr_metrics(gt_list, final_scores)
        i_aupr = i_ap * 100
        i_f1 = i_f1_raw * 100

    result_dict = {
        'i_roc': img_roc_auc * 100,
        'i_aupr': i_aupr,
        'i_f1': i_f1,
    }
    return result_dict



def metric_cal_pix(map_scores, gt_mask_list):

    gt_mask = np.asarray(gt_mask_list, dtype=int)

    # calculate per-pixel level ROCAUC
    # fpr, tpr, _ = roc_curve(gt_mask.flatten(), map_scores.flatten())
    gt_flat = gt_mask.flatten()
    score_flat = map_scores.flatten()

    per_pixel_rocauc = roc_auc_score(gt_flat, score_flat)

    # AUPR（Average Precision）
    if gt_flat.sum() == 0:
        p_aupr = np.nan
        p_f1 = np.nan
    else:
        p_ap, p_f1_raw = calculate_pr_metrics(gt_flat, score_flat)
        p_aupr = p_ap * 100
        p_f1 = p_f1_raw * 100

    result_dict = {
        'p_roc': per_pixel_rocauc * 100,
        'p_aupr': p_aupr,
        'p_f1': p_f1,
    }
    return result_dict


def rescale(x):
    return (x - x.min()) / (x.max() - x.min())


def cal_pro_metric(labeled_imgs, score_imgs, fpr_thresh=0.3, max_steps=200):
    labeled_imgs = np.array(labeled_imgs)
    labeled_imgs[labeled_imgs <= 0.45] = 0
    labeled_imgs[labeled_imgs > 0.45] = 1
    labeled_imgs = labeled_imgs.astype(np.bool)

    max_th = score_imgs.max()
    min_th = score_imgs.min()
    delta = (max_th - min_th) / max_steps

    ious_mean = []
    ious_std = []
    pros_mean = []
    pros_std = []
    threds = []
    fprs = []
    binary_score_maps = np.zeros_like(score_imgs, dtype=bool)
    for step in range(max_steps):
        thred = max_th - step * delta
        # segmentation
        binary_score_maps[score_imgs <= thred] = 0
        binary_score_maps[score_imgs > thred] = 1

        pro = []  # per region overlap
        iou = []  # per image iou
        # pro: find each connected gt region, compute the overlapped pixels between the gt region and predicted region
        # iou: for each image, compute the ratio, i.e. intersection/union between the gt and predicted binary map
        for i in range(len(binary_score_maps)):  # for i th image
            # pro (per region level)
            label_map = measure.label(labeled_imgs[i], connectivity=2)
            props = measure.regionprops(label_map)
            for prop in props:
                x_min, y_min, x_max, y_max = prop.bbox
                cropped_pred_label = binary_score_maps[i][x_min:x_max, y_min:y_max]
                # cropped_mask = masks[i][x_min:x_max, y_min:y_max]
                cropped_mask = prop.filled_image  # corrected!
                intersection = np.logical_and(cropped_pred_label, cropped_mask).astype(np.float32).sum()
                pro.append(intersection / prop.area)
            # iou (per image level)
            intersection = np.logical_and(binary_score_maps[i], labeled_imgs[i]).astype(np.float32).sum()
            union = np.logical_or(binary_score_maps[i], labeled_imgs[i]).astype(np.float32).sum()
            if labeled_imgs[i].any() > 0:  # when the gt have no anomaly pixels, skip it
                iou.append(intersection / union)
        # against steps and average metrics on the testing data
        ious_mean.append(np.array(iou).mean())
        #             print("per image mean iou:", np.array(iou).mean())
        ious_std.append(np.array(iou).std())
        pros_mean.append(np.array(pro).mean())
        pros_std.append(np.array(pro).std())
        # fpr for pro-auc
        masks_neg = ~labeled_imgs
        fpr = np.logical_and(masks_neg, binary_score_maps).sum() / masks_neg.sum()
        fprs.append(fpr)
        threds.append(thred)

    # as array
    threds = np.array(threds)
    pros_mean = np.array(pros_mean)
    pros_std = np.array(pros_std)
    fprs = np.array(fprs)

    # default 30% fpr vs pro, pro_auc
    idx = fprs <= fpr_thresh  # find the indexs of fprs that is less than expect_fpr (default 0.3)
    fprs_selected = fprs[idx]
    fprs_selected = rescale(fprs_selected)  # rescale fpr [0,0.3] -> [0, 1]
    pros_mean_selected = pros_mean[idx]
    pro_auc_score = auc(fprs_selected, pros_mean_selected)
    # print("pro auc ({}% FPR):".format(int(expect_fpr * 100)), pro_auc_score)
    return pro_auc_score

def calculate_max_f1_region(labeled_imgs, score_imgs, pro_thresh=0.6, max_steps=200):
    labeled_imgs = np.array(labeled_imgs)
    # labeled_imgs[labeled_imgs <= 0.1] = 0
    # labeled_imgs[labeled_imgs > 0.1] = 1
    labeled_imgs = labeled_imgs.astype(bool)

    max_th = score_imgs.max()
    min_th = score_imgs.min()
    delta = (max_th - min_th) / max_steps

    f1_list = []
    recall_list = []
    precision_list = []

    binary_score_maps = np.zeros_like(score_imgs, dtype=bool)
    for step in range(max_steps):
        thred = max_th - step * delta
        # segmentation
        binary_score_maps[score_imgs <= thred] = 0
        binary_score_maps[score_imgs > thred] = 1

        pro = []  # per region overlap

        predict_region_number = 0
        gt_region_number = 0

        # pro: find each connected gt region, compute the overlapped pixels between the gt region and predicted region
        # iou: for each image, compute the ratio, i.e. intersection/union between the gt and predicted binary map
        for i in range(len(binary_score_maps)):  # for i th image
            # pro (per region level)
            label_map = measure.label(labeled_imgs[i], connectivity=2)
            props = measure.regionprops(label_map)

            score_map = measure.label(binary_score_maps[i], connectivity=2)
            score_props = measure.regionprops(score_map)

            predict_region_number += len(score_props)
            gt_region_number += len(props)

            # if len(score_props) == 0 or len(props) == 0:
            #     pro.append(0)
            #     continue

            for score_prop in score_props:
                x_min_0, y_min_0, x_max_0, y_max_0 = score_prop.bbox
                cur_pros = [0]
                for prop in props:
                    x_min_1, y_min_1, x_max_1, y_max_1 = prop.bbox

                    x_min = min(x_min_0, x_min_1)
                    y_min = min(y_min_0, y_min_1)
                    x_max = max(x_max_0, x_max_1)
                    y_max = max(y_max_0, y_max_1)

                    cropped_pred_label = binary_score_maps[i][x_min:x_max, y_min:y_max]
                    cropped_gt_label = labeled_imgs[i][x_min:x_max, y_min:y_max]

                    # cropped_mask = masks[i][x_min:x_max, y_min:y_max]
                    # cropped_mask = prop.filled_image  # corrected!
                    intersection = np.logical_and(cropped_pred_label, cropped_gt_label).astype(np.float32).sum()
                    union = np.logical_or(cropped_pred_label, cropped_gt_label).astype(np.float32).sum()
                    cur_pros.append(intersection / union)

                pro.append(max(cur_pros))

        pro = np.array(pro)

        if gt_region_number == 0 or predict_region_number == 0:
            print(f'gt_number: {gt_region_number}, pred_number: {predict_region_number}')
            recall = 0
            precision = 0
            f1 = 0
        else:
            recall = np.array(pro >= pro_thresh).astype(np.float32).sum() / gt_region_number
            precision = np.array(pro >= pro_thresh).astype(np.float32).sum() / predict_region_number

            if recall == 0 or precision == 0:
                f1 = 0
            else:
                f1 = 2 * recall * precision / (recall + precision)


        f1_list.append(f1)
        recall_list.append(recall)
        precision_list.append(precision)

    # as array
    f1_list = np.array(f1_list)
    max_f1 = f1_list.max()
    cor_recall = recall_list[f1_list.argmax()]
    cor_precision = precision_list[f1_list.argmax()]
    print(f'cor recall: {cor_recall}, cor precision: {cor_precision}')
    return max_f1
