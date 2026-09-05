import torch
import torch.nn.functional as F
import torch.nn as nn

def uda_loss(outputs_x, targets_x, outputs_u, targets_u):
    probs_u = torch.softmax(outputs_u, dim=1)
    Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
    Lu = torch.mean((probs_u - targets_u)**2)
    return Lx,Lu

def entropy(x, input_as_probabilities, q):
    """ 
    Helper function to compute the entropy over the batch 

    input: batch w/ shape [b, num_classes]
    output: entropy value [is ideally -log(num_classes)]
    """

    if input_as_probabilities:
        x_ =  torch.clamp(x, min = 1e-8)
        b =  x_ * torch.log(x_/q)
    else:
        b = F.softmax(x, dim = 1) * F.log_softmax(x, dim = 1)

    if len(b.size()) == 2: # Sample-wise entropy
        return -b.sum(dim = 1).mean()
    elif len(b.size()) == 1: # Distribution-wise entropy
        return - b.sum()
    else:
        raise ValueError('Input tensor is %d-Dimensional' %(len(b.size())))


def symmetric_mse_loss(input1, input2):
    """Like F.mse_loss but sends gradients to both directions

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to both input1 and input2.
    """
    assert input1.size() == input2.size()
    return torch.sum((input1 - input2)**2)


class SupConLoss(nn.Module):
    """Supervised Contrastive Learning from https://arxiv.org/pdf/2004.11362.pdf.

    This follows the official SupContrast implementation. ``features`` must
    have shape ``[batch_size, n_views, feature_dim]`` and are expected to be
    L2-normalized by the caller.
    """

    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        if self.temperature <= 0 or self.base_temperature <= 0:
            raise ValueError("temperature and base_temperature must be positive")
        if features.ndim < 3:
            raise ValueError("features must have shape [batch_size, n_views, ...]")
        if features.ndim > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        device = features.device
        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError("Cannot define both labels and mask")
        if labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=features.dtype, device=device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError("Num of labels does not match num of features")
            mask = torch.eq(labels, labels.T).to(device=device, dtype=features.dtype)
        else:
            if mask.shape != (batch_size, batch_size):
                raise ValueError("mask must have shape [batch_size, batch_size]")
            mask = mask.to(device=device, dtype=features.dtype)

        contrast_count = features.shape[1]
        contrast_feature = features.transpose(0, 1).contiguous().view(batch_size * contrast_count, -1)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError(f"Unknown contrast mode: {self.contrast_mode}")

        logits = torch.matmul(anchor_feature, contrast_feature.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.ones_like(mask)
        logits_mask.scatter_(
            1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(torch.finfo(features.dtype).eps))

        positives_per_anchor = mask.sum(dim=1)
        valid_anchors = positives_per_anchor > 0
        if not valid_anchors.any():
            return features.sum() * 0.0
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / positives_per_anchor.clamp_min(1.0)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss[valid_anchors].mean()


def info_nce_logits(features, n_views=2, temperature=1.0, device=None):
    """Build InfoNCE logits for features ordered as ``[view_1, ..., view_n]``.

    The returned targets are all zero because the first logit in every row is
    the matching view of the same image. ``device`` remains optional for
    backward compatibility; feature.device is always the source of truth.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if n_views != 2:
        raise ValueError("info_nce_logits currently requires exactly two views")
    if features.ndim != 2 or features.shape[0] % n_views != 0:
        raise ValueError("features must have shape [n_views * batch_size, feature_dim]")

    batch_size = features.shape[0] // n_views
    if batch_size < 2:
        raise ValueError("InfoNCE requires at least two images per view")

    device = features.device
    instance_ids = torch.arange(batch_size, device=device).repeat(n_views)
    same_instance = instance_ids.unsqueeze(0).eq(instance_ids.unsqueeze(1))
    features = F.normalize(features, dim=1)
    similarity_matrix = torch.matmul(features, features.T)

    # discard the main diagonal from both: labels and similarities matrix
    diagonal = torch.eye(features.shape[0], dtype=torch.bool, device=device)
    same_instance = same_instance[~diagonal].view(features.shape[0], -1)
    similarity_matrix = similarity_matrix[~diagonal].view(features.shape[0], -1)

    positives = similarity_matrix[same_instance].view(features.shape[0], 1)
    negatives = similarity_matrix[~same_instance].view(features.shape[0], -1)
    logits = torch.cat([positives, negatives], dim=1) / temperature
    labels = torch.zeros(features.shape[0], dtype=torch.long, device=device)
    return logits, labels


def masked_teacher_kl_loss(
        student_logits,
        teacher_logits,
        sample_mask,
        temperature=1.0,
):
    """Confidence-weighted teacher-to-student KL distillation on a subset.

    ``teacher_logits`` are treated as a detached soft target.  The mask selects
    the samples that should contribute (for example, the samples not accepted
    for hard pseudo-label training).  An empty selection returns a differentiable
    zero scalar so callers can use the result unconditionally.
    """
    if student_logits.ndim != 2 or teacher_logits.ndim != 2:
        raise ValueError("student_logits and teacher_logits must be 2-D tensors")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student_logits and teacher_logits must have the same shape")
    if sample_mask.ndim != 1 or sample_mask.shape[0] != student_logits.shape[0]:
        raise ValueError("sample_mask must have shape [batch_size]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    sample_mask = sample_mask.to(device=student_logits.device, dtype=torch.bool)
    if not sample_mask.any():
        return student_logits.sum() * 0.0

    selected_student = student_logits[sample_mask]
    selected_teacher = teacher_logits.detach()[sample_mask]
    teacher_prob = F.softmax(selected_teacher / temperature, dim=1)
    student_log_prob = F.log_softmax(selected_student / temperature, dim=1)
    per_sample_kl = F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction='none',
    ).sum(dim=1)
    confidence = teacher_prob.max(dim=1).values.detach()
    return (per_sample_kl * confidence).sum() / selected_student.shape[0]


def loss_entropy_w(input_, weight):
    epsilon = 1e-5
    entropy = torch.sum(-input_ * torch.log(input_ + epsilon), dim=1)
    entropy = torch.sum(entropy * weight) / torch.sum(weight)
    return entropy 

def loss_entropy(input_, average=True):
    epsilon = 1e-5
    entropy = -input_ * torch.log(input_ + epsilon)
    if entropy.dim() == 1:
        entropy = torch.sum(entropy)
        return entropy

    if average:
        entropy = torch.sum(entropy, dim=1).mean()
    else:
        entropy = torch.sum(entropy, dim=1)
    return entropy 
