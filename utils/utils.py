import os
import torch
import numpy as np
import random
import shutil
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy

class EMA:
    def __init__(self, model, decay=0.999, device=None):
        """
        初始化EMA对象（支持CUDA）
        Args:
            model: 待更新的模型（已移至GPU）
            decay: 衰减系数（0.999/0.9999常用）
            device: 设备（如torch.device('cuda:0')，默认与model相同）
        """
        # 确定设备（默认与原始模型一致）
        self.device = device if device is not None else next(model.parameters()).device
        
        # 复制模型参数作为EMA初始参数，并移至目标设备
        self.ema_model = deepcopy(model).to(self.device)
        
        # 冻结EMA模型参数（不参与梯度更新）
        for param in self.ema_model.parameters():
            param.requires_grad_(False)
        
        self.decay = decay
        self.epoch = 0

    def update(self, model, step=None):
        """
        更新EMA模型参数（确保在CUDA上操作）
        Args:
            model: 最新的模型（需在同一GPU上）
            step: 当前训练步数（用于预热）
        """
        # 检查设备是否匹配（避免CPU/GPU混合使用）
        if next(model.parameters()).device != self.device:
            raise RuntimeError(f"EMA设备({self.device})与模型设备({next(model.parameters()).device})不匹配")

        # 预热策略（可选）
        if step is not None and step < 2000:
            current_decay = min(self.decay, (1 + step) / (10 + step))
        else:
            current_decay = self.decay

        # 遍历参数，在CUDA上更新EMA（使用in-place操作提升效率）
        for ema_param, model_param in zip(self.ema_model.parameters(), model.parameters()):
            # 公式：ema_param = decay * ema_param + (1 - decay) * model_param
            ema_param.data.mul_(current_decay).add_(model_param.data, alpha=1 - current_decay)

        # 同步缓冲区（如BN层的running_mean/running_var）
        for ema_buf, model_buf in zip(self.ema_model.buffers(), model.buffers()):
            ema_buf.data.copy_(model_buf.data.to(self.device))  # 确保缓冲区在同一设备

    def apply(self):
        """返回EMA模型（已在CUDA上）"""
        return self.ema_model

    def state_dict(self):
        """保存EMA模型的状态字典（包含CUDA参数）"""
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        """加载EMA模型的状态字典（自动匹配设备）"""
        self.ema_model.load_state_dict(state_dict)

# class WeightEMA(object):
#     def __init__(self, alpha, model, ema_model):
#         self.model = model
#         self.ema_model = ema_model
#         self.alpha = alpha
#         self.params = list(model.state_dict().values())
#         self.ema_params = list(ema_model.state_dict().values())
#         # self.wd = 0.02 * args.lr

#         for param, ema_param in zip(self.params, self.ema_params):
#             ema_param.data.copy_(param.data)

#     def step(self):
#         one_minus_alpha = 1.0 - self.alpha
#         for param, ema_param in zip(self.params, self.ema_params):
#             if ema_param.dtype==torch.float32:
#                 ema_param.mul_(self.alpha)
#                 ema_param.add_(param * one_minus_alpha)

def linear_rampup(current, start ,end):
    """Linear rampup"""
    assert current >= 0 and end >= 0
    if current <= start:
        return 0
    elif current >= end:
        return 1.0
    else:
        return (current-start) / (end-start)

class AverageMeter(object):
    """Computes and stores the average and current value
       Imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        # import pdb; pdb.set_trace()
        try:
            correct_k = correct[:k].view(-1).float().sum(0)
        except:
            correct_k = correct[:k].reshape(-1).float().sum(0)
        try:
            res.append(correct_k.mul_(100.0 / batch_size))
        except:
            res = (torch.tensor(0.0), torch.tensor(0.0))
    return res


def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)


def sim_matrix(a, b, args, eps=1e-8):
    """
    added eps for numerical stability
    """
    a_n, b_n = a.norm(dim=1)[:, None], b.norm(dim=1)[:, None]
    a_norm = a / torch.max(a_n, eps * torch.ones_like(a_n))
    b_norm = b / torch.max(b_n, eps * torch.ones_like(b_n))
    sim_mt = torch.mm(a_norm, b_norm.transpose(0, 1))
    return sim_mt


def interleave(x, size):
    s = list(x.shape)
    # import pdb; pdb.set_trace()
    return x.reshape([-1, size] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])


def de_interleave(x, size):
    s = list(x.shape)
    return x.reshape([size, -1] + s[1:]).transpose(0, 1).reshape([-1] + s[1:])

def interleave_offsets(batch, nu):
    groups = [batch // (nu + 1)] * (nu + 1)
    for x in range(batch - sum(groups)):
        groups[-x - 1] += 1
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + g)
    assert offsets[-1] == batch
    return offsets


def interleave_ssl(xy, batch):
    nu = len(xy) - 1
    offsets = interleave_offsets(batch, nu)
    xy = [[v[offsets[p]:offsets[p + 1]] for p in range(nu + 1)] for v in xy]
    for i in range(1, nu + 1):
        xy[0][i], xy[i][i] = xy[i][i], xy[0][i]
    return [torch.cat(v, dim=0) for v in xy]
def compute_tau(conf: torch.Tensor, alpha: float=0.9) -> float:
    """
    根据 alpha 分位数计算阈值 τ

    Args:
        conf (torch.Tensor): 形状为 [B, C] 的 softmax 置信度
        alpha (float): 分位数阈值，取值范围 [0, 1]，如 0.9 表示取前 90% 的最小值

    Returns:
        float: τ，softmax 最大值的 alpha 分位数
    """
    # 1. 每个样本的最大置信度
    max_conf = torch.max(conf, dim=1).values  # [B]

    # 2. 排序（升序）
    sorted_conf, _ = torch.sort(max_conf)

    # 3. 计算第 alpha 分位上的值
    idx = int(alpha * (len(sorted_conf) - 1))
    tau = sorted_conf[idx].item()

    return tau
def select_intra_candidate_labels(
    conf: torch.Tensor,
    alpha: float = 0.6,
) -> list[list[int]]:
    """
    根据置信度和 alpha 分位数，选出每个样本的候选伪标签集合。越模糊的样本，候选标签越多。

    Args:
        conf (torch.Tensor): [B, C] 的 softmax 概率
        alpha (float): 置信度分位数阈值，用于计算累计概率覆盖的 τ，默认 0.6

    Returns:
        List[List[int]]: 每个样本对应的候选标签索引列表
    """

    sorted_conf, sorted_indices = torch.sort(conf, dim=1, descending=True)

    max_conf = torch.max(conf, dim=1).values
    sorted_max_conf, _ = torch.sort(max_conf)
    idx = int(alpha * (len(sorted_max_conf) - 1))
    tau = sorted_max_conf[idx].item()

    batch_size, num_classes = sorted_conf.shape
    candidate_labels = []

    for i in range(batch_size):
        cumsum = 0.0
        selected = []

        for j in range(num_classes):
            cumsum += sorted_conf[i, j].item()
            selected.append(sorted_indices[i, j].item())
            if cumsum >= tau:
                break

        candidate_labels.append(selected)

    return candidate_labels

def select_inter_candidate_labels(conf: torch.Tensor, beta: float) -> list[list[int]]:
    """
    对每一类设置置信度阈值，并筛选每个样本的候选伪标签集合

    Args:
        conf (torch.Tensor): [B, C] 的 softmax 概率
        beta (float): 类别级别的分位数阈值 ∈ [0, 1]

    Returns:
        List[List[int]]: 每个样本对应的候选标签索引列表
    """
    batch_size, num_classes = conf.shape

    # 1~3. 为每一个类计算 β 分位置信度阈值 τ_c
    sorted_conf = torch.sort(conf, dim=0).values  # [B, C]，每列独立升序排列
    idx = int(beta * (batch_size - 1))
    conf_thresholds = sorted_conf[idx, :]  # [C]，每类的 beta 分位阈值

    # 4~5. 为每一个样本选出所有满足条件的类别
    mask = conf >= conf_thresholds # 广播比较: [B, C] >= [1， C] → [B, C]
    candidate_labels = [row.nonzero().squeeze(-1).tolist() for row in mask]

    return candidate_labels

def merge_candidate_labels(
    intra_candidates: list[list[int]],
    inter_candidates: list[list[int]]
) -> list[list[int]]:
    """
    合并两个候选伪标签集合，按样本逐一求交集

    Args:
        intra_candidates (List[List[int]]): 每个样本的 intra 伪标签集合
        inter_candidates (List[List[int]]): 每个样本的 inter 伪标签集合

    Returns:
        List[List[int]]: 每个样本最终伪标签集合（intra ∩ inter）
    """
    merged = []
    for intra, inter in zip(intra_candidates, inter_candidates):
        intersection = sorted(set(intra) & set(inter))
        merged.append(intersection)
    return merged


def select_student_weighted_pseudo_labels(
    conf: torch.Tensor,
    intra_candidates: list[list[int]],
    inter_candidates: list[list[int]],
    student_geometry: torch.Tensor,
    epoch: int,
    total_epochs: int,
    *,
    temperature: float = 0.07,
    novel_only: bool = False,
    no_known: int = 0,
    min_margin: float = 0.005,
):
    """Select legacy or supplemental labels from the shared candidate set.

    A singleton ``intra ∩ inter`` is kept as the legacy pseudo-label route.
    An intersection with at least two labels becomes a supplemental pool and
    is resolved with teacher probability and student geometry evidence.  An
    empty intersection is discarded; labels supported by only one generator
    are not introduced into the pool.
    """
    if conf.ndim != 2 or student_geometry.shape != conf.shape:
        raise ValueError("conf and student_geometry must both have shape [B, C]")
    if len(intra_candidates) != conf.shape[0] or len(inter_candidates) != conf.shape[0]:
        raise ValueError("candidate lists must match the batch size")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive")
    if min_margin < 0:
        raise ValueError("min_margin must be non-negative")

    batch_size, num_classes = conf.shape
    legacy_mask = torch.zeros(batch_size, dtype=torch.bool, device=conf.device)
    supplemental_mask = torch.zeros_like(legacy_mask)
    pseudo_targets = torch.full(
        (batch_size,), -1, dtype=torch.long, device=conf.device
    )
    # -1 means that no supplemental pool was available.  Non-negative values
    # are the fused top-1/top-2 margins for supplemental candidate pools.
    evidence_margin = torch.full(
        (batch_size,), -1.0, dtype=torch.float32, device=conf.device
    )

    def _valid_labels(labels):
        return {
            int(label)
            for label in labels
            if 0 <= int(label) < num_classes
        }

    student_weight = min(max(float(epoch) / max(total_epochs - 1, 1), 0.0), 1.0)

    for row, (intra, inter) in enumerate(zip(intra_candidates, inter_candidates)):
        intra_set = _valid_labels(intra)
        inter_set = _valid_labels(inter)
        intersection = sorted(intra_set & inter_set)
        if len(intersection) == 1:
            original_valid = True
            candidates = intersection
        elif len(intersection) >= 2:
            original_valid = False
            candidates = intersection
        else:
            # No label has support from both candidate generators.
            continue

        if novel_only:
            candidates = [label for label in candidates if label >= no_known]
        if not candidates:
            continue

        if original_valid:
            legacy_mask[row] = True
            pseudo_targets[row] = candidates[0]
            continue

        # Supplemental rows must retain at least two candidates so that the
        # requested top-1/top-2 ambiguity test remains meaningful after the
        # novel-class filter.
        if len(candidates) < 2:
            continue

        candidate_index = torch.tensor(
            candidates, dtype=torch.long, device=conf.device
        )
        teacher_scores = conf[row, candidate_index].float()
        teacher_mass = teacher_scores / teacher_scores.sum().clamp_min(1e-12)
        student_scores = student_geometry[row, candidate_index].float() / temperature
        student_mass = F.softmax(student_scores, dim=0)
        evidence = (
            (1.0 - student_weight) * teacher_mass
            + student_weight * student_mass
        )
        top_scores = torch.topk(evidence, k=2, largest=True).values
        margin = top_scores[0] - top_scores[1]
        evidence_margin[row] = margin
        if margin.item() <= min_margin:
            continue

        pseudo_targets[row] = candidate_index[evidence.argmax()]
        supplemental_mask[row] = True

    valid_mask = legacy_mask | supplemental_mask
    return (
        pseudo_targets,
        valid_mask,
        legacy_mask,
        supplemental_mask,
        evidence_margin,
    )


def convert_to_one_hot(candidate_labels: list[list[int]], num_classes: int) -> torch.Tensor:
    """
    将候选伪标签集合转换为 one-hot 多标签张量。

    Args:
        candidate_labels (List[List[int]]): 每个样本的候选类别索引列表
        num_classes (int): 总类别数

    Returns:
        torch.Tensor: [B, C] 的 multi-hot 向量，1 表示该类是伪标签
    """
    batch_size = len(candidate_labels)
    one_hot = torch.zeros(batch_size, num_classes)

    for i, labels in enumerate(candidate_labels):
        if labels:  # 有伪标签
            one_hot[i, labels] = 1.0

    return one_hot
