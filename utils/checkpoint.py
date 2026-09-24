import os
import torch


CHECKPOINT_SCHEMA_VERSION = 3

_CHECKPOINT_KEYS = frozenset({
    'schema_version',
    'epoch',
    'state_dict',
    'acc',
    'best_acc_trans',
    'best_acc_novel_trans',
    'optimizer',
    'scheduler',
    'training_runtime_config',
})


def _training_runtime_config(args):
    return {
        'model_type': args.model_type,
        'epochs': args.epochs,
        'iteration': args.iteration,
        'approx_batch_size': args.approx_batch_size,
        'test_batch_size': args.test_batch_size,
        'num_workers': args.num_workers,
        'lr': args.lr,
        'warmup': args.warmup,
        'weight_decay': args.weight_decay,
        'temperature': args.temperature,
        'low_dim': args.low_dim,
        'seed': args.seed,
        'pseudo_topk': getattr(args, 'pseudo_topk', None),
        'supplemental_margin': getattr(args, 'supplemental_margin', 0.005),
    }


def _trainable_state_dict(model):
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in dict(model.named_parameters())
        and dict(model.named_parameters())[name].requires_grad
    }


def load_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    args,
):
    training_runtime_config = _training_runtime_config(args)
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint, dict) or set(checkpoint) != _CHECKPOINT_KEYS:
        raise ValueError('checkpoint payload schema does not match this training code')
    if checkpoint['schema_version'] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError('checkpoint schema does not match this training code')
    if checkpoint['training_runtime_config'] != training_runtime_config:
        raise ValueError(
            'checkpoint training runtime configuration does not match'
        )

    model_to_load = model.module if hasattr(model, 'module') else model
    expected_trainable_keys = {
        name
        for name, parameter in model_to_load.named_parameters()
        if parameter.requires_grad
    }
    checkpoint_trainable_keys = set(checkpoint['state_dict'])
    if checkpoint_trainable_keys != expected_trainable_keys:
        missing = sorted(expected_trainable_keys - checkpoint_trainable_keys)
        unexpected = sorted(checkpoint_trainable_keys - expected_trainable_keys)
        raise ValueError(
            'checkpoint trainable parameter keys do not match: '
            f'missing={missing}, unexpected={unexpected}'
        )

    state_dict = model_to_load.state_dict()
    state_dict.update(checkpoint['state_dict'])
    model_to_load.load_state_dict(state_dict)
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    return checkpoint


def save_training_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    accuracy,
    best_accuracy,
    best_novel_accuracy,
    args,
    is_best,
    tag='base',
):
    training_runtime_config = _training_runtime_config(args)
    model_to_save = model.module if hasattr(model, 'module') else model
    state = {
        'schema_version': CHECKPOINT_SCHEMA_VERSION,
        'epoch': epoch,
        'state_dict': _trainable_state_dict(model_to_save),
        'acc': accuracy,
        'best_acc_trans': best_accuracy,
        'best_acc_novel_trans': best_novel_accuracy,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'training_runtime_config': training_runtime_config,
    }
    filename = f'checkpoint_{tag}.pth.tar'
    filepath = os.path.join(save_path, filename)
    torch.save(state, filepath)
    if is_best:
        torch.save(state, os.path.join(save_path, f'model_best_{tag}.pth.tar'))
