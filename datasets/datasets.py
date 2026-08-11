import os
import pickle
import logging
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.sampler import RandomSampler
from .utils import PseudoLabelDataset
from .cifar import get_cifar10, get_cifar100
from .svhn import get_svhn
from .tinyimagenet import get_tinyimagenet
from .imagenet100 import get_dataset224
from .oxfordflowers import get_flowers
from .oxfordpets import get_oxfordpets
from .stanfordcars import get_stanfordcars
from .cub import get_cub

def get_dataset(args):
    if args.dataset == 'cifar10':
        return get_cifar10(args)
    elif args.dataset == 'cifar100':
        return get_cifar100(args)
    elif args.dataset == 'svhn':
        return get_svhn(args)
    elif args.dataset == 'tinyimagenet':
        return get_tinyimagenet(args)
    elif args.dataset == 'oxfordflowers':
        return get_flowers(args)
    elif args.dataset == 'stanfordcars':
        return get_stanfordcars(args)
    elif args.dataset == 'oxfordpets':
        return get_oxfordpets(args)
    elif args.dataset == 'cub':
        return get_cub(args)
    elif args.dataset in ['aircraft', 'imagenet100', 'herbarium']:
        return get_dataset224(args)


def get_pseudo_labels(args, teacher_model, unlbl_loader, lbl_dataset):
    """
    为新类生成伪标签（教师零样本推理 + topk 置信度筛选），并缓存到
    datasets/{args.dataset}/ 下，避免重复生成（第一次训练时新建文件夹）。

    确定性说明：伪标签只依赖 (a) 教师冻结权重，(b) 无标签数据划分
    （split pkl，由 dataset/lbl_percent/novel_percent/split_id 决定），
    (c) origin view（Resize+CenterCrop，无随机）。所有样本的预测收集后
    按置信度排序取 topk，与 DataLoader 遍历顺序无关，因此与随机种子
    无关，可以安全缓存。

    注意：adapter_radio_full 的教师经 warmup 训练（依赖随机性），每次
    运行权重不同，伪标签也会不同，故该模式禁用缓存。删除缓存 pkl
    文件可强制重新生成（例如更新了教师权重后）。

    Returns:
        (pseudo_label_dataloader, correct, total)
        correct/total 用于打印伪标签精度
    """
    cache_dir = os.path.join(os.path.dirname(__file__), args.dataset)
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir,
        f'pseudo_labels_{args.model_type}_lbl{args.lbl_percent}_novel{args.novel_percent}_split{args.split_id}.pkl',
    )

    use_cache = args.model_type != 'adapter_radio_full'
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            cached = pickle.load(f)
        index_to_pseudo_label = cached['index_to_pseudo_label']
        correct, total = cached['correct'], cached['total']
        logging.info(f"[PseudoLabel] loaded from cache: {cache_path}")
    else:
        # 遍历无标签集，收集教师零样本预测
        all_predictions = {cls: [] for cls in range(args.no_class)}
        for batch_idx, data_unlbl in enumerate(unlbl_loader):
            (inputs_u, inputs_u_w, inputs_u_s), targets_u, index_u = data_unlbl
            inputs_u = inputs_u.cuda()
            true_labels = targets_u.numpy()
            with torch.no_grad():
                zs_logits = teacher_model(inputs_u, True)  # 与 gpt3 prompts 特征的相似度
                conf = F.softmax(zs_logits / args.temperature, dim=1)
                max_conf, pseudo_label = torch.max(conf, dim=1)
                max_conf = max_conf.cpu().numpy()
                pseudo_label = pseudo_label.cpu().numpy()
                index_u = index_u.numpy()
                conf = conf.cpu().numpy()
                # 按伪标签分类存储（同时记录真实标签，用于统计精度）
                for idx, pl, mc, tl, c in zip(index_u, pseudo_label, max_conf, true_labels, conf):
                    all_predictions[pl].append((-mc, idx, tl, c))

        # 每个新类取与已知类相同数量的最高置信度样本
        correct = 0
        total = 0
        topk_conf = int(len(lbl_dataset) / args.no_known)
        index_to_pseudo_label = {}
        for cls in range(args.no_known, args.no_class):
            all_predictions[cls].sort()  # 按置信度降序（并列时按样本索引）
            topk_samples = all_predictions[cls][:topk_conf]
            if len(topk_samples) != 0:
                correct += sum(1 for tl in [item[2] for item in topk_samples] if tl == cls)
                total += len(topk_samples)
                for item in topk_samples:
                    index_to_pseudo_label[item[1]] = cls  # 样本索引 → 新类伪标签

        if use_cache:
            with open(cache_path, 'wb') as f:
                pickle.dump(
                    {'index_to_pseudo_label': index_to_pseudo_label,
                     'correct': correct, 'total': total},
                    f,
                )
            logging.info(f"[PseudoLabel] saved to cache: {cache_path}")

    pseudo_label_dataset = PseudoLabelDataset(
        original_dataset=unlbl_loader.dataset,
        index_to_pseudo_label=index_to_pseudo_label,
    )
    
    return pseudo_label_dataset, correct, total


