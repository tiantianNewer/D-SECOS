import os
import torch
import numpy as np
import random
import shutil
import torch.nn.functional as F
import torch.nn as nn
from copy import deepcopy


'''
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

class WeightEMA(object):
    def __init__(self, alpha, model, ema_model):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        # self.wd = 0.02 * args.lr

        for param, ema_param in zip(self.params, self.ema_params):
            ema_param.data.copy_(param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            if ema_param.dtype==torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param * one_minus_alpha)
'''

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

def select_student_weighted_pseudo_labels(
    conf: torch.Tensor,
    intra_candidates: list[list[int]],
    inter_candidates: list[list[int]],
    student_geometry: torch.Tensor,
    epoch: int,
    total_epochs: int,
    *,
    temperature: float = 0.07,
    # novel_only: bool = False,
    # no_known: int = 0,
    min_margin: float = 0.005,
):
    """Select singleton or supplemental labels from the shared candidate set.

    A singleton ``intra ∩ inter`` is kept as the singleton pseudo-label route.
    An intersection with at least two labels becomes a supplemental pool and
    is resolved with teacher probability and student geometry evidence.  An
    empty intersection is discarded; labels supported by only one generator
    are not introduced into the pool.
    """
    if conf.ndim != 2 or student_geometry.shape != conf.shape:
        raise ValueError("conf and student_geometry must both have shape [B, C]")

    batch_size = conf.shape[0]
    singleton_mask = torch.zeros(batch_size, dtype=torch.bool, device=conf.device)
    supplemental_mask = torch.zeros_like(singleton_mask)
    pseudo_targets = torch.full(
        (batch_size,), -1, dtype=torch.long, device=conf.device
    )

    # -1 means that no supplemental pool was available. 
    # the fused top-1 minus top-2 evidence margin before threshold gating.
    evidence_margin = torch.full((batch_size,), -1.0, dtype=torch.float32, device=conf.device)

    # student_weight = min(float(epoch) / (total_epochs - 1), 0.7)
    student_weight = float(epoch) / (total_epochs - 1)

    for row, (intra, inter) in enumerate(zip(intra_candidates, inter_candidates)):
        intra_set = set(intra)
        inter_set = set(inter)
        intersection = sorted(intra_set & inter_set)
        ori_len_intersection = len(intersection)

        # if novel_only:
        #     intersection = [label for label in intersection if label >= no_known]
        # if not intersection:
        #     continue

        if ori_len_intersection == 1:
            singleton_mask[row] = True
            pseudo_targets[row] = intersection[0]

        elif ori_len_intersection >= 2:
            candidate_index = torch.tensor(intersection, dtype=torch.long, device=conf.device)

            teacher_scores = conf[row, candidate_index].float()
            teacher_mass = teacher_scores / teacher_scores.sum()

            student_scores = student_geometry[row, candidate_index].float() / temperature
            student_mass = F.softmax(student_scores, dim=0)
            evidence = (1.0 - student_weight) * teacher_mass + student_weight * student_mass

            # if len(intersection) < 2: # top-2的输入要求
            #     continue
            top_scores = torch.topk(evidence, k=2, largest=True).values
            margin = top_scores[0] - top_scores[1]
            evidence_margin[row] = margin
            if margin.item() > min_margin:
                supplemental_mask[row] = True
                pseudo_targets[row] = candidate_index[evidence.argmax()]
            
        else:
            # No label has support from both candidate generators.
            continue

    valid_mask = singleton_mask | supplemental_mask
    return (
        pseudo_targets,
        valid_mask,
        singleton_mask,
        supplemental_mask,
        evidence_margin,
    )

'''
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
'''