import glob
import os
import random

mvtec_classes = ['carpet', 'grid', 'leather', 'tile', 'wood',
                   'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut', 'pill',
                   'screw', 'toothbrush', 'transistor', 'zipper']


MVTEC2D_DIR = '/data2/zhangheyao/test_auro/data/mvtec'


def load_mvtec(category, k_shot, seed=0):
    def load_phase(root_path, gt_path):
        img_tot_paths = []
        gt_tot_paths = []
        tot_labels = []
        tot_types = []

        defect_types = os.listdir(root_path)

        for defect_type in defect_types:
            if defect_type == 'good':
                img_paths = glob.glob(os.path.join(root_path, defect_type) + "/*.png")
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend([0] * len(img_paths))
                tot_labels.extend([0] * len(img_paths))
                tot_types.extend(['good'] * len(img_paths))
            else:
                img_paths = glob.glob(os.path.join(root_path, defect_type) + "/*.png")
                gt_paths = [os.path.join(gt_path, defect_type, os.path.basename(s)[:-4] + '_mask.png') for s in
                            img_paths]
                img_paths.sort()
                gt_paths.sort()
                img_tot_paths.extend(img_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(img_paths))
                tot_types.extend([defect_type] * len(img_paths))

        assert len(img_tot_paths) == len(gt_tot_paths), "Something wrong with test and ground truth pair!"

        return img_tot_paths, gt_tot_paths, tot_labels, tot_types

    assert category in mvtec_classes

    test_img_path = os.path.join(MVTEC2D_DIR, category, 'test')
    train_img_path = os.path.join(MVTEC2D_DIR, category, 'train')
    ground_truth_path = os.path.join(MVTEC2D_DIR, category, 'ground_truth')

    train_img_tot_paths, train_gt_tot_paths, train_tot_labels, \
    train_tot_types = load_phase(train_img_path, ground_truth_path)

    test_img_tot_paths, test_gt_tot_paths, test_tot_labels, \
    test_tot_types = load_phase(test_img_path, ground_truth_path)

    # AnomalyDINO-style reference image selection: sorted slice by seed*k_shot
    # Sort training paths for deterministic selection
    combined = list(zip(train_img_tot_paths, train_gt_tot_paths, train_tot_labels, train_tot_types))
    combined.sort(key=lambda x: x[0])
    train_img_tot_paths = [c[0] for c in combined]
    train_gt_tot_paths = [c[1] for c in combined]
    train_tot_labels = [c[2] for c in combined]
    train_tot_types = [c[3] for c in combined]

    n_train = len(train_img_tot_paths)
    if k_shot == -1:
        # full-shot
        training_indx = list(range(n_train))
    else:
        # few-shot: take contiguous slice, with safe modulo to avoid out-of-bounds
        max_offset = max(1, n_train // k_shot)
        effective_seed = seed % max_offset
        start = effective_seed * k_shot
        end = min(start + k_shot, n_train)
        training_indx = list(range(start, end))

    selected_train_img_tot_paths = [train_img_tot_paths[k] for k in training_indx]
    selected_train_gt_tot_paths = [train_gt_tot_paths[k] for k in training_indx]
    selected_train_tot_labels = [train_tot_labels[k] for k in training_indx]
    selected_train_tot_types = [train_tot_types[k] for k in training_indx]
    print(f"[load_mvtec] {category}: k_shot={k_shot}, seed={seed}, selected indices={training_indx} ({n_train} total train images)")

    return (selected_train_img_tot_paths, selected_train_gt_tot_paths, selected_train_tot_labels, selected_train_tot_types), \
           (test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types)
