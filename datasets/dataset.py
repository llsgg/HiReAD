import os

import cv2
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class CLIPDataset(Dataset):
    def __init__(self, load_function, category, phase, k_shot, img_resize=240, img_cropsize=240, seed=0):

        self.load_function = load_function
        self.phase = phase

        self.category = category
        self.img_resize = img_resize
        self.img_cropsize = img_cropsize
        self.seed = seed

        # 定义图像转换（与模型中的transform一致）
        mean_train = [0.48145466, 0.4578275, 0.40821073]
        std_train = [0.26862954, 0.26130258, 0.27577711]
        
        def _convert_to_rgb(image):
            return image.convert('RGB')
        
        self.transform = transforms.Compose([
            transforms.Resize((img_resize, img_resize), Image.BICUBIC),
            transforms.CenterCrop(img_cropsize),
            _convert_to_rgb,
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_train, std=std_train)
        ])

        # load datasets
        self.img_paths, self.gt_paths, self.labels, self.types = self.load_dataset(k_shot, seed=seed)  # self.labels => good : 0, anomaly : 1

    def load_dataset(self, k_shot, seed=0):

        (train_img_tot_paths, train_gt_tot_paths, train_tot_labels, train_tot_types), \
        (test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types) = self.load_function(self.category,
                                                                                                      k_shot,
                                                                                                      seed=seed)
        if self.phase == 'train':

            return train_img_tot_paths, \
                   train_gt_tot_paths, \
                   train_tot_labels, \
                   train_tot_types
        else:
            return test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if gt == 0:
            # ensure ground-truth mask has consistent dtype/shape across samples
            gt = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        else:
            gt = cv2.imread(gt, cv2.IMREAD_GRAYSCALE)
            gt[gt > 0] = 255

        img = cv2.resize(img, (1024, 1024))
        gt = cv2.resize(gt, (1024, 1024), interpolation=cv2.INTER_NEAREST)

        # 在数据加载时完成图像转换，返回tensor
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tensor = self.transform(img_pil)

        img_name = f'{self.category}-{img_type}-{os.path.basename(img_path[:-4])}'

        return img_tensor, gt, label, img_name, img_type