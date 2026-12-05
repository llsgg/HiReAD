import numpy as np
from torch.utils.data import DataLoader
from loguru import logger

from .dataset import CLIPDataset
from .mvtec import load_mvtec, mvtec_classes
from .visa import load_visa, visa_classes


mean_train = [0.48145466, 0.4578275, 0.40821073]
std_train = [0.26862954, 0.26130258, 0.27577711]

load_function_dict = {
    'mvtec': load_mvtec,
    'visa': load_visa,
}

dataset_classes = {
    'mvtec': mvtec_classes,
    'visa': visa_classes,
}

def denormalization(x):
    x = (((x.transpose(1, 2, 0) * std_train) + mean_train) * 255.).astype(np.uint8)
    return x

def get_dataloader_from_args(phase, **kwargs):

    dataset_inst = CLIPDataset(
        load_function=load_function_dict[kwargs['dataset']],
        category=kwargs['class_name'],
        phase=phase,
        k_shot=kwargs['k_shot'],
        img_resize=kwargs.get('img_resize', 240),
        img_cropsize=kwargs.get('img_cropsize', 240),
        seed=kwargs.get('seed', 0)
    )

    # 使用多进程加载数据，并启用pin_memory加速GPU传输
    # Windows上使用spawn，需要设置num_workers，但persistent_workers可能有问题
    import sys
    is_windows = sys.platform == 'win32'
    num_workers = min(4, kwargs.get('num_workers', 4))  # 限制worker数量避免过度占用CPU
    
    # Windows上persistent_workers可能有问题，所以只在非Windows系统上使用
    use_persistent_workers = num_workers > 0 and not is_windows
    
    if phase == 'train':
        data_loader = DataLoader(
            dataset_inst, 
            batch_size=kwargs['batch_size'], 
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=use_persistent_workers,
            prefetch_factor=2 if num_workers > 0 else None
        )
    else:
        data_loader = DataLoader(
            dataset_inst, 
            batch_size=kwargs['batch_size'], 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=use_persistent_workers,
            prefetch_factor=2 if num_workers > 0 else None
        )


    # debug_str = f"===> datasets: {kwargs['dataset']}, class name/len: {kwargs['class_name']}/{len(dataset_inst)}, batch size: {kwargs['batch_size']}"
    # # logger.info(debug_str)

    return data_loader, dataset_inst