import os
import pickle
import logging
import hashlib
import json
import numbers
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


_EXPLICIT_PSEUDO_CACHE_SCHEMA_VERSION = 2


def _sha256_file(path):
    if not path or not os.path.isfile(path):
        return None

    digest = hashlib.sha256()
    with open(path, 'rb') as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_index_signature(dataset):
    source_indices = None
    for attribute in ('index_list', 'indexs', 'indices'):
        source_indices = getattr(dataset, attribute, None)
        if source_indices is not None:
            break
    if source_indices is None:
        source_indices = range(len(dataset))

    digest = hashlib.sha256()
    for value in source_indices:
        digest.update(str(int(value)).encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def _dataset_manifest_signature(dataset):
    data = getattr(dataset, 'data', None)
    targets = getattr(dataset, 'targets', getattr(dataset, 'labels', None))
    if data is None or targets is None:
        raise ValueError('dataset must expose data and targets/labels for caching')
    if len(data) != len(dataset) or len(targets) != len(dataset):
        raise ValueError('dataset manifest length does not match dataset length')

    digest = hashlib.sha256()
    data_shape = getattr(data, 'shape', None)
    data_dtype = getattr(data, 'dtype', None)
    manifest_shape = tuple(data_shape) if data_shape is not None else len(data)
    digest.update(str(manifest_shape).encode('utf-8'))
    digest.update(str(data_dtype).encode('utf-8'))

    if all(isinstance(value, (str, os.PathLike)) for value in data):
        paths = [os.path.normpath(os.fspath(value)) for value in data]
        common_root = os.path.commonpath(paths) if paths else ''
        if common_root in paths:
            common_root = os.path.dirname(common_root)
        for path in paths:
            relative_path = (
                os.path.relpath(path, common_root) if common_root else path
            )
            digest.update(relative_path.replace(os.sep, '/').encode('utf-8'))
            digest.update(b'\0')

    for target in targets:
        digest.update(str(int(target)).encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def _tensor_signature(tensor):
    if tensor is None:
        return None

    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode('utf-8'))
    digest.update(str(tensor.dtype).encode('utf-8'))
    raw_value = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    chunk_size = 16 * 1024 * 1024
    for offset in range(0, raw_value.numel(), chunk_size):
        chunk = raw_value[offset:offset + chunk_size].to(device='cpu').numpy()
        digest.update(memoryview(chunk))
    return digest.hexdigest()


def _teacher_identity(teacher_model):
    base_model = getattr(teacher_model, 'clip_model', teacher_model)
    state_digest = hashlib.sha256()
    for name, value in base_model.state_dict().items():
        state_digest.update(name.encode('utf-8'))
        state_digest.update(_tensor_signature(value).encode('ascii'))

    teacher_class = type(teacher_model)
    base_class = type(base_model)
    return {
        'wrapper': f'{teacher_class.__module__}.{teacher_class.__qualname__}',
        'backbone': f'{base_class.__module__}.{base_class.__qualname__}',
        'state_signature': state_digest.hexdigest(),
        'text_features_signature': _tensor_signature(
            getattr(teacher_model, 'original_text_features', None)
        ),
        'input_mean_signature': _tensor_signature(getattr(teacher_model, '_in_mean', None)),
        'input_std_signature': _tensor_signature(getattr(teacher_model, '_in_std', None)),
    }


def _classname_signature(classnames):
    serialized = json.dumps(
        classnames,
        ensure_ascii=True,
        separators=(',', ':'),
        sort_keys=False,
    )
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def _explicit_cache_metadata(args, teacher_model, unlbl_loader, lbl_dataset, effective_topk):
    unlabeled_dataset = unlbl_loader.dataset
    return {
        'dataset': str(args.dataset),
        'split_id': str(args.split_id),
        'lbl_percent': int(args.lbl_percent),
        'novel_percent': int(args.novel_percent),
        'no_class': int(args.no_class),
        'no_known': int(args.no_known),
        'temperature': float(args.temperature),
        'effective_topk': int(effective_topk),
        'labeled_size': len(lbl_dataset),
        'unlabeled_size': len(unlabeled_dataset),
        'split_signature': _sha256_file(getattr(args, 'ssl_indexes', None)),
        'unlabeled_index_signature': _dataset_index_signature(
            unlabeled_dataset
        ),
        'unlabeled_manifest_signature': _dataset_manifest_signature(
            unlabeled_dataset
        ),
        'classname_signature': _classname_signature(args.classname),
        'teacher_identity': _teacher_identity(teacher_model),
        'selection': 'teacher_origin_per_novel_class_confidence_topk',
    }


def _load_explicit_pseudo_cache(cache_path, expected_metadata):
    with open(cache_path, 'rb') as file_handle:
        cached = pickle.load(file_handle)

    expected_keys = {
        'schema_version',
        'metadata',
        'index_to_pseudo_label',
        'correct',
        'total',
    }
    if not isinstance(cached, dict) or set(cached) != expected_keys:
        raise ValueError(
            f'Explicit pseudo-label cache has an invalid payload: {cache_path}'
        )
    if cached['schema_version'] != _EXPLICIT_PSEUDO_CACHE_SCHEMA_VERSION:
        raise ValueError(
            'Explicit pseudo-label cache schema mismatch: '
            f"expected {_EXPLICIT_PSEUDO_CACHE_SCHEMA_VERSION}, "
            f"found {cached['schema_version']} in {cache_path}"
        )
    if cached['metadata'] != expected_metadata:
        differing_fields = sorted(
            key
            for key in set(cached['metadata']) | set(expected_metadata)
            if cached['metadata'].get(key) != expected_metadata.get(key)
        ) if isinstance(cached['metadata'], dict) else ['metadata']
        raise ValueError(
            'Explicit pseudo-label cache metadata mismatch '
            f"for fields {differing_fields}: {cache_path}"
        )

    index_to_pseudo_label = cached['index_to_pseudo_label']
    correct = cached['correct']
    total = cached['total']
    if not isinstance(index_to_pseudo_label, dict):
        raise ValueError(f'Invalid pseudo-label mapping in cache: {cache_path}')
    if not isinstance(correct, numbers.Integral) or not isinstance(total, numbers.Integral):
        raise ValueError(f'Invalid pseudo-label statistics in cache: {cache_path}')
    if not 0 <= int(correct) <= int(total) == len(index_to_pseudo_label):
        raise ValueError(f'Inconsistent pseudo-label statistics in cache: {cache_path}')

    no_known = expected_metadata['no_known']
    no_class = expected_metadata['no_class']
    unlabeled_size = expected_metadata['unlabeled_size']
    if any(
        not isinstance(index, numbers.Integral)
        or isinstance(index, (bool, np.bool_))
        or not isinstance(label, numbers.Integral)
        or isinstance(label, (bool, np.bool_))
        or not 0 <= int(index) < unlabeled_size
        or not no_known <= int(label) < no_class
        for index, label in index_to_pseudo_label.items()
    ):
        raise ValueError(f'Invalid pseudo-label entries in cache: {cache_path}')

    class_counts = {}
    for label in index_to_pseudo_label.values():
        label = int(label)
        class_counts[label] = class_counts.get(label, 0) + 1
    effective_topk = expected_metadata['effective_topk']
    if any(count > effective_topk for count in class_counts.values()):
        raise ValueError(
            f'Pseudo-label cache exceeds effective top-k: {cache_path}'
        )

    return index_to_pseudo_label, int(correct), int(total)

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

    教师始终使用冻结的 OpenCLIP zero-shot 模型，因此在数据划分、提示词
    和温度不变时伪标签可以安全缓存。删除缓存 pkl 文件可强制重新生成。

    Returns:
        (pseudo_label_dataloader, correct, total)
        correct/total 用于打印伪标签精度
    """
    pseudo_topk = getattr(args, 'pseudo_topk', None)
    if pseudo_topk is not None:
        if isinstance(pseudo_topk, bool) or not isinstance(pseudo_topk, numbers.Integral):
            raise TypeError('pseudo_topk must be None or a positive integer')
        if pseudo_topk <= 0:
            raise ValueError('pseudo_topk must be a positive integer')

    effective_topk = (
        int(len(lbl_dataset) / args.no_known)
        if pseudo_topk is None
        else int(pseudo_topk)
    )
    cache_dir = os.path.join(os.path.dirname(__file__), args.dataset)
    os.makedirs(cache_dir, exist_ok=True)
    if pseudo_topk is None:
        cache_name = (
            f'pseudo_labels_lbl{args.lbl_percent}_novel{args.novel_percent}_'
            f'split{args.split_id}.pkl'
        )
        explicit_metadata = None
    else:
        cache_name = (
            f'pseudo_labels_schema{_EXPLICIT_PSEUDO_CACHE_SCHEMA_VERSION}_'
            f'topk{effective_topk}_lbl{args.lbl_percent}_novel{args.novel_percent}_'
            f'split{args.split_id}.pkl'
        )
        explicit_metadata = _explicit_cache_metadata(
            args,
            teacher_model,
            unlbl_loader,
            lbl_dataset,
            effective_topk,
        )
    cache_path = os.path.join(cache_dir, cache_name)

    if os.path.exists(cache_path):
        if pseudo_topk is None:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            index_to_pseudo_label = cached['index_to_pseudo_label']
            correct, total = cached['correct'], cached['total']
        else:
            index_to_pseudo_label, correct, total = _load_explicit_pseudo_cache(
                cache_path,
                explicit_metadata,
            )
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
        index_to_pseudo_label = {}
        for cls in range(args.no_known, args.no_class):
            all_predictions[cls].sort()  # 按置信度降序（并列时按样本索引）
            topk_samples = all_predictions[cls][:effective_topk]
            if len(topk_samples) != 0:
                correct += sum(1 for tl in [item[2] for item in topk_samples] if tl == cls)
                total += len(topk_samples)
                for item in topk_samples:
                    index_to_pseudo_label[item[1]] = cls  # 样本索引 → 新类伪标签

        with open(cache_path, 'wb') as f:
            if pseudo_topk is None:
                payload = {
                    'index_to_pseudo_label': index_to_pseudo_label,
                    'correct': correct,
                    'total': total,
                }
            else:
                payload = {
                    'schema_version': _EXPLICIT_PSEUDO_CACHE_SCHEMA_VERSION,
                    'metadata': explicit_metadata,
                    'index_to_pseudo_label': index_to_pseudo_label,
                    'correct': correct,
                    'total': total,
                }
            pickle.dump(payload, f)
        logging.info(f"[PseudoLabel] saved to cache: {cache_path}")

    pseudo_label_dataset = PseudoLabelDataset(
        original_dataset=unlbl_loader.dataset,
        index_to_pseudo_label=index_to_pseudo_label,
    )
    pseudo_label_dataset.effective_topk = effective_topk
    pseudo_label_dataset.cache_path = cache_path
    
    return pseudo_label_dataset, correct, total
