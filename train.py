import argparse
import os
import logging
import sys
import random
import time
import math
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, SequentialSampler, Subset
from torch.optim.lr_scheduler import LambdaLR
from tensorboardX import SummaryWriter
from tqdm import tqdm
from datetime import datetime
from models.build_model import build_model
from datasets.datasets import get_dataset, get_pseudo_labels
from datasets.utils import make_fixed_iteration_loader
from utils.evaluate_utils import hungarian_evaluate
from utils.losses import *
from utils.utils import *

def main():
    parser = argparse.ArgumentParser(description='Base Training')
    parser.add_argument('--data-root', default=f'/home/dell/ltl/Data/dataset', help='directory to store data')
    parser.add_argument('--split-root', default=f'random_splits', help='directory to store datasets')
    parser.add_argument('--out', default=f'outputs', help='directory to output the result')
    parser.add_argument('--num-workers', type=int, default=4, help='number of workers')
    parser.add_argument('--dataset', default='cifar10', type=str,
                        choices=['cifar10', 'cifar100', 'svhn', 'tinyimagenet', 'oxfordpets', 'oxfordflowers', 
                                 'aircraft', 'stanfordcars', 'imagenet100', 'herbarium', 'cub'], help='dataset name')
    parser.add_argument('--lbl-percent', type=int, default=50, help='percent of labeled data')
    parser.add_argument('--novel-percent', default=50, type=int, help='percentage of novel classes, default 50')
    parser.add_argument('--epochs', default=100, type=int, help='number of total epochs to run, deafult 100')
    parser.add_argument('--approx-batch-size', default=32, type=int, help='approximate total training batch size (the old --batch-size is an alias)')
    parser.add_argument('--test-batch-size', default=512, type=int, help='test batchsize')
    parser.add_argument('--lr', default=0.0001, type=float, help='learning rate, default 1e-4')
    parser.add_argument('--resume', default='', type=str, help='path to latest checkpoint (default: none)')
    parser.add_argument('--seed', type=int, default=-1, help="random seed (-1: don't use random seed)")
    parser.add_argument('--split-id', default='44007', type=str, help='random data split number')
    # parser.add_argument('--ssl-indexes', default='random_splits/cifar100_50_50_split_70058.pkl', type=str, help='path to random data split')
    parser.add_argument('--warmup', default=0, type=int, help='warmup epoch')
    parser.add_argument('--weight-decay', default=1e-5, type=float, help='weight decay')
    parser.add_argument('--no-progress', action='store_true', help="don't use progress bar")
    parser.add_argument('--temperature', default=0.07, type=float, help='temperature for clip zero-shot')
    parser.add_argument('--low-dim', default=10, type=int, help='low dimension for adapter')
    # RADIO model options
    parser.add_argument('--model-type', default='adapter_openai', type=str,
                        choices=['adapter_openai', 'adapter_radio'],
                        help='model architecture type')
    # radio-version-student: c-radio_v3-b
    parser.add_argument('--supcon-temperature', default=0.07, type=float,
                        help='temperature for supervised contrastive loss')
    # parser.add_argument('--mixup-alpha', default=0.2, type=float)
    # parser.add_argument('--consistency-weight', type=float, default=1.0, help='Weight for consistency regularization loss')
    args = parser.parse_args()
    run_started = datetime.today().strftime('%y-%m-%d_%H%M%S')
    if args.split_id == "":
        split_id = f'{random.randint(1, 100000)}'
        args.split_id = split_id
        
    args.ssl_indexes = f'{args.split_root}/{args.dataset}_{args.lbl_percent}_{args.novel_percent}_{args.split_id}.pkl'
    args.exp_name = f'{args.dataset}_lbl_{args.lbl_percent}_novel_{args.novel_percent}_{run_started}'
    args.img_size = 224

    if args.resume:
        args.out = os.path.dirname(os.path.abspath(args.resume))
    else:
        args.out = os.path.join(args.out, args.exp_name)
    os.makedirs(args.out, exist_ok=True)

    best_acc_trans = 0
    best_acc_novel_trans = 0
    
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(message)s',
        handlers=[
            logging.FileHandler(f'{args.out}/score_logger_base.txt', mode='a+'),     # 写入文件
            logging.StreamHandler(sys.stdout)             # 输出到控制台
        ]
    )
    
    writer = SummaryWriter(logdir=args.out)
    
    args.n_gpu = torch.cuda.device_count()
    args.dtype = torch.float32
    if args.seed != -1:
        set_seed(args)

    # set dataset specific parameters
    if args.dataset == 'cifar10':
        args.no_class = 10
    elif args.dataset == 'cifar100':
        args.no_class = 100
    elif args.dataset == 'imagenet100':
        args.no_class = 100
    elif args.dataset == 'oxfordflowers':
        args.no_class = 102
    elif args.dataset == 'oxfordpets':
        args.no_class = 37
    elif args.dataset == 'stanfordcars':
        args.no_class = 196
    elif args.dataset == 'cub':
        args.no_class = 200

    os.makedirs(args.split_root, exist_ok=True)

    # Load dataset
    args.no_known = args.no_class - math.floor((args.novel_percent * args.no_class) / 100)
    lbl_dataset, unlbl_dataset, test_dataset_known, test_dataset_novel, test_dataset_all, classname = get_dataset(args)
    args.classname = classname
    
    # Create loaders with one shared update count.  Each stream is partitioned
    # independently and will provide exactly that many training updates.
    args.iteration = math.ceil((len(lbl_dataset) + len(unlbl_dataset)) / args.approx_batch_size)
    args.lbl_approx_batch_size = math.ceil(len(lbl_dataset) / args.iteration)
    args.unlbl_approx_batch_size = math.ceil(len(unlbl_dataset) / args.iteration)
    lbl_loader = make_fixed_iteration_loader(
        lbl_dataset, args.iteration, args.num_workers, 'labeled'
    )
    unlbl_loader = make_fixed_iteration_loader(
        unlbl_dataset, args.iteration, args.num_workers, 'unlabeled'
    )
    # Transductive setting
    test_loader_known_trans = DataLoader(test_dataset_known, sampler=SequentialSampler(test_dataset_known), batch_size=args.test_batch_size, num_workers=args.num_workers, drop_last=False)
    test_loader_novel_trans = DataLoader(test_dataset_novel, sampler=SequentialSampler(test_dataset_novel), batch_size=args.test_batch_size, num_workers=args.num_workers, drop_last=False)
    test_loader_all_trans = DataLoader(test_dataset_all, sampler=SequentialSampler(test_dataset_all), batch_size=args.test_batch_size, num_workers=args.num_workers, drop_last=False)
    torch.cuda.set_device(0)
    logging.info(f"using device: {torch.cuda.current_device()}")
    # [args.rho_start, args.rho_end] = [float(item) for item in args.rho.split(',')]
    model, teacher_model = build_model(args)
    # ema = EMA(model, decay=0.999)
    # ema_model = build_model(args,ema=True)

    logging.info(' | '.join(f'{k}={v}' for k, v in vars(args).items() if k != "classname"))
    
    # ema_model = ema_model.cuda()
    # ema_optimizer= WeightEMA(0.95, model, ema_model)
    # sinkhorn = SinkhornKnopp(num_iters_sk=3, epsilon_sk=0.05, imb_factor=1)

    # optimizer
    # if torch.cuda.device_count() > 1:
    #     optimizer = torch.optim.Adam(model.module.parameters(), lr=args.lr)
    # else:
    #     optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # 设置warmup学习率调度器
    def get_lr_lambda(current_step: int):
        if current_step < args.warmup * args.iteration:
            return float(current_step) / float(max(1, args.warmup * args.iteration))
        return max(
            0.0, float(args.epochs * args.iteration - current_step) / float(max(1, args.epochs * args.iteration - args.warmup * args.iteration))
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = LambdaLR(optimizer, lr_lambda=get_lr_lambda)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.01 * args.lr)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    start_epoch = 0

    if args.resume:
        checkpoint = torch.load(args.resume)
        # Keep old checkpoints resumable; new checkpoints use best_acc_trans.
        best_acc_trans = checkpoint.get('best_acc_trans', 0)
        best_acc_novel_trans = checkpoint.get('best_acc_novel_trans', 0)
        start_epoch = checkpoint['epoch']
        # checkpoint 只保存当前模型的可训练参数（如 linear projection / AdaptFormer），
        # 冻结的 RADIO/CLIP 主干由 build_model 加载预训练权重（内容一致），
        # 因此把 checkpoint 参数合并进当前模型 state_dict 后再整体加载
        state_dict = model.state_dict()
        state_dict.update(checkpoint['state_dict'])
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])

    model.zero_grad()
    model.eval()
    # 伪标签生成（确定性，结果缓存于 datasets/{dataset}/）
    # The training stream may repeat a short unlabeled dataset to reach the
    # global update count.  Pseudo-label generation must remain one-pass, or
    # those repeated indices would be counted multiple times in top-k ranking.
    pseudo_generation_loader = make_fixed_iteration_loader(
        unlbl_dataset,
        min(args.iteration, len(unlbl_dataset)),
        args.num_workers,
        'pseudo-generation',
    )
    pseudo_label_dataset, pl_correct, pl_total = get_pseudo_labels(
        args, teacher_model, pseudo_generation_loader, lbl_dataset
    )
    pseudo_label_dataloader = make_fixed_iteration_loader(
        pseudo_label_dataset, args.iteration, args.num_workers, 'pseudo-label'
    )
    args.pseudo_approx_batch_size = math.ceil(len(pseudo_label_dataset) / args.iteration)
    logging.info(
        'loader updates=%d, approximate batch sizes: labeled=%d, '
        'unlabeled=%d, pseudo-label=%d',
        args.iteration, args.lbl_approx_batch_size,
        args.unlbl_approx_batch_size, args.pseudo_approx_batch_size,
    )
    pseudo_label_accuracy = pl_correct / pl_total if pl_total else 0.0
    logging.info(
        f"伪标签精度: {pseudo_label_accuracy:.4f} "
        f"({pl_correct}/{pl_total})"
    )

    for epoch in range(start_epoch, args.epochs):
        #training
        train(args, lbl_loader, unlbl_loader, pseudo_label_dataloader, model, optimizer, scheduler, epoch, teacher_model)

        #test
        test_acc_known_trans = test_known(args, test_loader_known_trans, model, epoch)
        test_acc_novel_trans = test_known(args, test_loader_novel_trans, model, epoch)
        test_acc_trans = test_known(args, test_loader_all_trans, model, epoch)

        is_best_trans = test_acc_trans > best_acc_trans
        best_acc_trans = max(test_acc_trans, best_acc_trans)
        best_acc_novel_trans = max(test_acc_novel_trans,best_acc_novel_trans)

        logging.info(f'epoch: {epoch + 1}, acc-known-trans: {test_acc_known_trans}')
        logging.info(f'epoch: {epoch + 1}, acc-novel-trans: {test_acc_novel_trans}')
        logging.info(f'epoch: {epoch + 1}, acc-all-trans: {test_acc_trans}, best-acc: {best_acc_trans}, best-acc-novel: {best_acc_novel_trans}')

        model_to_save = model.module if hasattr(model, "module") else model

        trainable_state_dict = {
            k: v.detach().cpu()
            for k, v in model_to_save.state_dict().items()
            if k in dict(model_to_save.named_parameters()) and dict(model_to_save.named_parameters())[k].requires_grad
        }

        save_checkpoint({
            'epoch': epoch + 1, # complete, so save the next epoch index for resume.
            'state_dict': trainable_state_dict,
            'acc': test_acc_trans,
            'best_acc_trans': best_acc_trans,
            'best_acc_novel_trans': best_acc_novel_trans,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict()
        }, is_best_trans, args.out, tag='base')

    writer.close()


# thre_sum = 0.0
# thre_count = 0
def train(args, lbl_loader, unlbl_loader, pseudo_label_dataloader, model, optimizer, scheduler, epoch, teacher_model):
    batch_time = AverageMeter()
    losses = AverageMeter()
    end = time.time()

    if not args.no_progress:
        p_bar = tqdm(range(args.iteration))

    loader_iters = {
        'labeled': iter(lbl_loader),
        'unlabeled': iter(unlbl_loader),
        'pseudo-label': iter(pseudo_label_dataloader),
    }
    #For normalization of PU classifier 
    msg = ""
    train_start_time = time.time()
    model.train()
    
    text_features_all = model.original_text_features  # (num_classes, dim)
    text_features_all = text_features_all.cuda()
    
    for batch_idx in range(args.iteration):
        try:
            data_lbl = next(loader_iters['labeled'])
            data_unlbl = next(loader_iters['unlabeled'])
            data_pseudo = next(loader_iters['pseudo-label'])
        except StopIteration as error:
            raise RuntimeError(
                'a fixed-iteration loader ended before the expected update count'
            ) from error
        (inputs_l, inputs_l_w, inputs_l_s), targets_l, index_l = data_lbl 
        (inputs_u, inputs_u_w, inputs_u_s), targets_u, index_u = data_unlbl 
        (inputs_p, inputs_p_w, inputs_p_s), targets_p, index_p = data_pseudo
        
        inputs_l = inputs_l.cuda()
        inputs_l_w = inputs_l_w.cuda()
        inputs_l_s = inputs_l_s.cuda()
        targets_l = targets_l.cuda()
        
        inputs_u = inputs_u.cuda()
        inputs_u_w = inputs_u_w.cuda()
        inputs_u_s = inputs_u_s.cuda()
        targets_u = targets_u.cuda()
        
        inputs_p = inputs_p.cuda()
        inputs_p_w = inputs_p_w.cuda()
        inputs_p_s = inputs_p_s.cuda()
        targets_p = targets_p.cuda()

        batch_l = index_l.shape[0]
        batch_u = index_u.shape[0]
        batch_p = index_p.shape[0]
        
        with torch.no_grad():
            output = teacher_model(inputs_u, True)
            conf = F.softmax(output / args.temperature, dim=1)
            intra_candidate_labels = select_intra_candidate_labels(conf, alpha=0.6)
            inter_candidate_labels = select_inter_candidate_labels(conf, beta=0.95)
            candidate_labels = merge_candidate_labels(intra_candidate_labels, inter_candidate_labels)
            pseudo_label = convert_to_one_hot(candidate_labels, num_classes=args.no_class).cuda()
            count_mask = (pseudo_label.sum(dim=1) > 0) & (pseudo_label.sum(dim=1) < 2) # 只保留类别清晰的样本
            novel_classes = list(range(args.no_known, args.no_class))
            novel_mask = pseudo_label[:, novel_classes].sum(dim=1) > 0
            if args.dataset in ["cifar10", "cifar100", "imagenet100"]:
                mask = count_mask & novel_mask
            else:
                mask = count_mask
            # tea_u_prob = F.softmax(output / 3, dim=1)[~mask]
            
            # correct = 0
            # correct_filter = 0
            # total = 0
            # total_filter = 0
            # for i in range(len(targets_u)):
            #     if len(candidate_labels[i]) == 0:
            #         continue  # 无伪标签，不参与统计
            #     total += 1
            #     if args.dataset in ["cifar10", "cifar100", "imagenet100"]:
            #         if 0 < len(candidate_labels[i]) < 2 and candidate_labels[i][0] in novel_classes:
            #             total_filter += 1
            #             if targets_u[i].item() in candidate_labels[i]:
            #                 correct_filter += 1
            #     else:
            #         if 0 < len(candidate_labels[i]) < 2:
            #             total_filter += 1
            #             if targets_u[i].item() in candidate_labels[i]:
            #                 correct_filter += 1
            #     if targets_u[i].item() in candidate_labels[i]:
            #         correct += 1

            # pseudo_accuracy = correct / total if total > 0 else 0.0
            # logging.info(f"[Batch {batch_idx}] Pseudo-label Accuracy: {pseudo_accuracy:.4f} ({correct}/{total})")
            # pseudo_accuracy = correct_filter / total_filter if total_filter > 0 else 0.0
            # logging.info(f"[Batch {batch_idx}] Pseudo-label Accuracy Filter: {pseudo_accuracy:.4f} ({correct_filter}/{total_filter})")

        if mask.sum() > 0:
            img_concat = torch.cat([inputs_l_w, inputs_p_w, inputs_u_w, inputs_l_s, inputs_p_s, inputs_u_s], dim=0)
            # img_feat_concat = model.get_image_feature(img_concat)  # (batch_l+batch_p+batch_u, dim)
            # img_feat_l, img_feat_p, img_feat_u, img_feat_l_s, img_feat_p_s, img_feat_u_s = torch.split(img_feat_concat, [batch_l, batch_p, batch_u, batch_l, batch_p, batch_u], dim=0)
            logits_concat = model(img_concat)
            logits_l, logits_p, logits_u, logits_l_s, logits_p_s, logits_u_s = torch.split(logits_concat, [batch_l, batch_p, batch_u, batch_l, batch_p, batch_u], dim=0)
        else:
            img_concat = torch.cat([inputs_l_w, inputs_p_w, inputs_l_s, inputs_p_s], dim=0)
            # img_feat_concat = model.get_image_feature(img_concat)  # (batch_l+batch_p, dim)
            # img_feat_l, img_feat_p, img_feat_l_s, img_feat_p_s = torch.split(img_feat_concat, [batch_l, batch_p, batch_l, batch_p], dim=0)
            logits_concat = model(img_concat)
            logits_l, logits_p, logits_l_s, logits_p_s = torch.split(logits_concat, [batch_l, batch_p, batch_l, batch_p], dim=0)
        
        # logit_scale = model.logit_scale.exp()
        # logits_l = logit_scale * (img_feat_l @ text_features_all.T)
        # logits_p = logit_scale * (img_feat_p @ text_features_all.T)
        # if mask.sum() > 0:
        #     logits_u = logit_scale * (img_feat_u[mask] @ text_features_all.T)
        
        # logits_l_s = logit_scale * (img_feat_l_s @ text_features_all.T)
        # logits_p_s = logit_scale * (img_feat_p_s @ text_features_all.T)
        # if mask.sum() > 0:
        #     logits_u_s = logit_scale * (img_feat_u_s[mask] @ text_features_all.T)
        
        l_ce_loss = F.cross_entropy(logits_l, targets_l)
        p_ce_loss = F.cross_entropy(logits_p, targets_p)
        l_ce_loss_s = F.cross_entropy(logits_l_s, targets_l)
        p_ce_loss_s = F.cross_entropy(logits_p_s, targets_p)
        
        loss = l_ce_loss + p_ce_loss + l_ce_loss_s + p_ce_loss_s
        # loss = l_ce_loss + l_ce_loss_s
        
        if mask.sum() > 0:
            u_ce_loss = F.cross_entropy(logits_u[mask], pseudo_label[mask])
            u_ce_loss_s = F.cross_entropy(logits_u_s[mask], pseudo_label[mask])
            loss += u_ce_loss + u_ce_loss_s

        # 损失更新（原逻辑不变）
        losses.update(loss.item(), batch_l + batch_p + (mask.sum().item() if mask.sum() > 0 else 0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        # ema.update(model)
        
        if batch_idx == 0 and epoch == 0:
            updated_param = []
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    if torch.any(param.grad != 0):
                        updated_param.append(name)
            logging.info(f"updated params: {updated_param}")

        batch_time.update(time.time() - end)
        end = time.time()

        if not args.no_progress:
            msg = "train epoch: {epoch}/{epochs:4}. itr: {batch:4}/{iter:4}. btime: {bt:.3f}s. loss: {loss:.4f}. lr: {lr:.6f}".format(
                epoch=epoch + 1,
                epochs=args.epochs,
                batch=batch_idx + 1,
                iter=args.iteration,
                bt=batch_time.avg,
                loss=losses.avg,
                lr=optimizer.param_groups[0]['lr'],
            )
            p_bar.set_description(msg)
            p_bar.update()
            if batch_idx % 5 == 0:
                logging.info(msg)
                    
    total_train_time = time.time() - train_start_time
    logging.info(f"Total train time: {total_train_time:.3f}s")
    if not args.no_progress:
        p_bar.close()


def test_known(args, test_loader, model, epoch):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    end = time.time()
    # ema_model = ema.apply()
    model.eval()

    if not args.no_progress:
        test_loader = tqdm(test_loader)
    msg = ""
    test_start_time = time.time()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs = inputs.cuda()
            targets = targets.cuda()
            outputs = model(inputs)
            # outputs = ema_model(inputs)
            loss = F.cross_entropy(outputs, targets)
            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.shape[0])
            top1.update(prec1.item(), inputs.shape[0])
            top5.update(prec5.item(), inputs.shape[0])
            batch_time.update(time.time() - end)
            end = time.time()
            if not args.no_progress:
                msg = "test known epoch: {epoch}/{epochs:4}. itr: {batch:4}/{iter:4}. btime: {bt:.3f}s.".format(
                    epoch=epoch + 1,
                    epochs=args.epochs,
                    batch=batch_idx + 1,
                    iter=len(test_loader),
                    bt=batch_time.avg,
                )
                test_loader.set_description(msg)
        if not args.no_progress:
            test_loader.close()
    total_test_time = time.time() - test_start_time
    logging.info(f"Total test time: {total_test_time:.3f}s")
    return top1.avg


def test_cluster(args, test_loader, model, epoch, offset=0):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    end = time.time()
    gt_targets = []
    predictions = []
    # ema_model = ema.apply()
    model.eval()
    if not args.no_progress:
        test_loader = tqdm(test_loader)
    msg = ""
    test_start_time = time.time()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            data_time.update(time.time() - end)
            inputs = inputs.cuda()
            targets = targets.cuda()
            outputs = model(inputs)
            # outputs = ema_model(inputs)
            _, max_idx = torch.max(outputs, dim=1)
            predictions.extend(max_idx.cpu().numpy().tolist())
            gt_targets.extend(targets.cpu().numpy().tolist())
            batch_time.update(time.time() - end)
            end = time.time()
            if not args.no_progress:
                msg = "test cluster epoch: {epoch}/{epochs:4}. itr: {batch:4}/{iter:4}. btime: {bt:.3f}s.".format(
                    epoch=epoch + 1,
                    epochs=args.epochs,
                    batch=batch_idx + 1,
                    iter=len(test_loader),
                    bt=batch_time.avg,
                )
                test_loader.set_description(msg)
        if not args.no_progress:
            test_loader.close()
    total_test_time = time.time() - test_start_time
    logging.info(f"Total test time: {total_test_time:.3f}s")
    predictions = np.array(predictions)
    gt_targets = np.array(gt_targets)

    predictions = torch.from_numpy(predictions)
    gt_targets = torch.from_numpy(gt_targets)
    eval_output = hungarian_evaluate(predictions, gt_targets, offset)
    return eval_output


if __name__ == '__main__':
    cudnn.benchmark = True
    main()
