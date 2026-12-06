import argparse
import datetime
import os

import numpy as np
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, ConcatDataset

from optimizers import StableAdamW
from utils import evaluation_batch, WarmCosineScheduler, global_cosine_hm_adaptive, setup_seed, get_logger

# Dataset-Related Modules
from dataset import MVTecDataset, RealIADDataset
from dataset import get_data_transforms

# Model-Related Modules
from models.mpad import get_model
from models.vit_encoder import ENCODERS


def main(args):
    # Fixing the Random Seed
    setup_seed(args.seed)
    if "file_system" in torch.multiprocessing.get_all_sharing_strategies():
        torch.multiprocessing.set_sharing_strategy("file_system")

    total_epochs = args.epochs
    batch_size = args.batch_size
    device = torch.device(args.device)
    experiment_dir = os.path.join(args.save_dir, args.save_name)
    log_dir = experiment_dir if args.phase == 'train' else os.path.join(experiment_dir, 'test')
    logger = get_logger(args.save_name, log_dir)
    print_fn = logger.info

    # Data Preparation
    data_transform, gt_transform = get_data_transforms(args.input_size, args.crop_size)

    train_data_list = []
    test_data_list = []
    if args.dataset == 'MVTec-AD' or args.dataset == 'VisA':
        for i, item in enumerate(args.item_list):
            if args.phase == 'train':
                train_path = os.path.join(args.data_path, item, 'train')
                train_data = ImageFolder(root=train_path, transform=data_transform)
                train_data.classes = item
                train_data.class_to_idx = {item: i}
                train_data.samples = [(sample[0], i) for sample in train_data.samples]
                train_data_list.append(train_data)
            else:
                test_path = os.path.join(args.data_path, item)
                test_data = MVTecDataset(root=test_path, transform=data_transform,
                                         gt_transform=gt_transform, phase='test')
                test_data_list.append(test_data)
    elif args.dataset == 'Real-IAD':
        for item in args.item_list:
            split = RealIADDataset(root=args.data_path, category=item, transform=data_transform,
                                   gt_transform=gt_transform, phase=args.phase)
            if args.phase == 'train':
                train_data_list.append(split)
            else:
                test_data_list.append(split)

    model, trainable = get_model(args, device)

    if args.phase == 'train':
        train_data = ConcatDataset(train_data_list)
        train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                                      num_workers=args.num_workers, drop_last=True)
        if len(train_dataloader) == 0:
            raise ValueError('The training split must contain at least one full batch.')

        total_iters = total_epochs * len(train_dataloader)

        # Define optimizer
        optimizer = StableAdamW([{'params': trainable.parameters()}],
                                lr=args.lr_init, betas=(0.9, 0.999), weight_decay=1e-4,
                                amsgrad=True, eps=1e-10)
        lr_scheduler = WarmCosineScheduler(optimizer, base_value=args.lr_init, final_value=args.lr_final,
                                           total_iters=total_iters, warmup_iters=min(100, total_iters))

        print_fn('inp_mask:{}'.format(args.inp_mask))
        print_fn('train image number:{}'.format(len(train_data)))
        print_fn('batchsize:{}'.format(batch_size))
        print_fn('imagesize:{}'.format(args.input_size))
        print_fn('crop_size:{}'.format(args.crop_size))
        print_fn('initial lr:{}'.format(args.lr_init))
        print_fn('final lr:{}'.format(args.lr_final))
        print_fn('total_iters:{}'.format(total_iters))
        print_fn(f'Save dir: {experiment_dir}')

        # Train
        start_time = datetime.datetime.now()
        for epoch in range(total_epochs):
            model.train()
            loss_rec_list = []
            for img, _ in train_dataloader:
                img = img.to(device)
                en, de = model(img)
                loss_rec = global_cosine_hm_adaptive(en, de, y=3)

                optimizer.zero_grad()
                loss_rec.backward()
                nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
                optimizer.step()

                loss_rec_list.append(loss_rec.item())
                lr_scheduler.step()

            elapsed_time = datetime.datetime.now() - start_time
            elapsed_time_str = str(elapsed_time).split('.')[0]
            remaining_time = elapsed_time / (epoch + 1) * (total_epochs - epoch - 1)
            remaining_time_str = str(remaining_time).split('.')[0]
            current_lr = optimizer.param_groups[0]['lr']
            mean_loss_rec = np.mean(loss_rec_list)

            print_fn(
                f'Epoch [{epoch + 1}/{total_epochs}], loss_rec:{mean_loss_rec:.4f}, loss:{mean_loss_rec:.4f}, '
                f'Time elapsed: {elapsed_time_str}, remaining time: {remaining_time_str}, '
                f'learning rate: {current_lr:.6f}')

        checkpoint = os.path.join(experiment_dir, 'model.pth')
        torch.save(model.state_dict(), checkpoint)
        print_fn(f'Saved final checkpoint to {checkpoint}')

    elif args.phase == 'test':
        # Test
        print_fn(f'Test data root: {args.data_path}')
        print_fn(f'Test image number: {sum(len(data) for data in test_data_list)}')
        print_fn(f'Checkpoint: {args.checkpoint}')
        model.load_state_dict(
            torch.load(args.checkpoint, map_location='cpu', weights_only=True),
            strict=True,
        )

        auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
        auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []
        model.eval()
        with torch.cuda.device(device):
            for item, test_data in zip(args.item_list, test_data_list):
                test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                                             num_workers=args.num_workers)
                results = evaluation_batch(model, test_dataloader, device, max_ratio=0, resize_mask=256)
                auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
                auroc_sp_list.append(auroc_sp)
                ap_sp_list.append(ap_sp)
                f1_sp_list.append(f1_sp)
                auroc_px_list.append(auroc_px)
                ap_px_list.append(ap_px)
                f1_px_list.append(f1_px)
                aupro_px_list.append(aupro_px)
                print_fn(
                    '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                        item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))

        mean_scores = (np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                       np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list))
        print_fn(
            'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                *mean_scores))
        print_fn('mAD: {:.4f}'.format(np.mean(mean_scores)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train and evaluate MPAD.')

    # Dataset info
    parser.add_argument('--dataset', type=str, choices=('MVTec-AD', 'VisA', 'Real-IAD'), default='MVTec-AD')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--categories', nargs='+', help='Use selected categories from the dataset.')

    # Save info
    parser.add_argument('--save_dir', type=str, default='./runs')
    parser.add_argument('--save_name', type=str, default='MPAD')
    parser.add_argument('--checkpoint', type=str, help='Full MPAD checkpoint for testing. Defaults to the run model.pth.')

    # Model info
    parser.add_argument('--encoder', type=str, choices=ENCODERS, default='dinov2reg_vit_base_14')
    parser.add_argument('--input_size', type=int, default=448)
    parser.add_argument('--crop_size', type=int, choices=(392,), default=392)
    parser.add_argument('--INP_num', type=int, default=32)
    parser.add_argument('--lr_init', type=float, default=1e-3)
    parser.add_argument('--lr_final', type=float, default=1e-4)
    parser.add_argument('--inp_mask', type=float, default=0.2)
    parser.add_argument('--phase', type=str, choices=('train', 'test'), default='train')

    # Runtime info
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)

    args = parser.parse_args()

    # Category info
    if args.dataset == 'MVTec-AD':
        args.item_list = ['carpet', 'grid', 'leather', 'tile', 'wood', 'bottle', 'cable', 'capsule',
                          'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper']
    elif args.dataset == 'VisA':
        args.item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                          'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif args.dataset == 'Real-IAD':
        args.item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                          'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                          'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                          'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                          'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']

    if args.categories is not None:
        if set(args.categories) - set(args.item_list) or len(set(args.categories)) != len(args.categories):
            parser.error(f'--categories must contain distinct categories from {args.dataset}')
        args.item_list = args.categories

    args.data_path = os.path.expanduser(args.data_path)
    if not os.path.isdir(args.data_path):
        parser.error(f'Dataset directory not found: {args.data_path}')
    if args.batch_size < 1 or args.epochs < 1 or args.num_workers < 0:
        parser.error('batch_size and epochs must be positive and num_workers must be non-negative')
    if not 0 <= args.inp_mask < 1:
        parser.error('--inp_mask must be in [0, 1)')

    # Resolve experiment paths relative to the project directory.
    args.save_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                os.path.expanduser(args.save_dir)))
    args.save_name = args.save_name + (
        f'_dataset={args.dataset}_Encoder={args.encoder}_Resize={args.input_size}_Crop={args.crop_size}'
        f'_INP_num={args.INP_num}_lr_init={args.lr_init}_inp_mask={args.inp_mask}')

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if args.phase == 'test':
        if device.type != 'cuda':
            parser.error('Official benchmark evaluation uses ADEval on CUDA')
        if args.checkpoint is None:
            args.checkpoint = os.path.join(args.save_dir, args.save_name, 'model.pth')
        else:
            args.checkpoint = os.path.expanduser(args.checkpoint)
        if not os.path.isfile(args.checkpoint):
            parser.error(f'Checkpoint not found: {args.checkpoint}')

    main(args)
