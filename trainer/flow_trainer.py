import os
import time
import math
import glob
import shutil
import importlib
import datetime
import numpy as np
from PIL import Image
from math import log10
import h5py  # 新增：用于读取HDF
import random

from functools import partial
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset  # 修改：导入Dataset基类
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from model.FlowInterp import Backwarp
from tensorboardX import SummaryWriter
import torch.distributed as dist
import torchvision.utils as vutils
from taming.modules.losses.lpips import LPIPS

import sys
# from utils.dataset import Dataset # 删除：不再使用旧的Dataset
from utils.tools import set_seed, set_device, Progbar, postprocess
from utils.loss import MS_SSIM
import time
import torchvision.transforms as transforms

#2026/1/15 15:02修改
# --- 新增：专门适配 HDF 和 Step 1 结果的数据加载器 ---
# class HDFDataset(Dataset):
#     def __init__(self, args):
#         self.args = args
#         # 1. HDF 文件路径 (从 args 获取)
#         self.hdf_path = os.path.join(args.file_root, args.file_name)
#
#         # 2. Step 1 生成的插值图片路径 (根据你的Step 1代码硬编码路径，确保对齐)
#         # 你的Step1保存路径是: Prediction/train/sample_A_20160501/get_interpolated_results
#         # 假设 file_name 是 sample_A_20160501.hdf，去掉后缀就是文件夹名
#         file_id = os.path.splitext(args.file_name)[0]
#         self.interp_root = os.path.join("Prediction/train", file_id, "get_interpolated_results")
#
#         if not os.path.exists(self.interp_root):
#             print(f"警告: 找不到Step 1的插值结果目录: {self.interp_root}")
#
#         # 3. 读取 HDF 长度
#         with h5py.File(self.hdf_path, 'r') as f:
#             self.data_len = f['volumes/raw'].shape[0]
#
#         # 4. 定义图像预处理 (转Tensor并归一化到 [-1, 1])
#         self.transform = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5], std=[0.5])  # 单通道灰度图归一化
#         ])
#
#     def __len__(self):
#         # 减2是因为我们需要 z, z+1, z+2 三帧
#         return self.data_len - 2
#
#     def create_random_mask(self, height, width):
#         # 创建一个随机遮挡 Mask (模拟需要修复的区域)
#         mask = np.zeros((height, width, 1), dtype=np.float32)
#         # 这里简单模拟一个随机矩形遮挡，或者你可以根据论文逻辑修改
#         # 默认全0表示不需要修复，1表示需要修复(Hole)
#         # 在FlowInterp中，mask通常用于指示未知区域。
#         # 简单起见，这里返回全0 mask，或者你可以实现随机box mask
#         return torch.from_numpy(mask).permute(2, 0, 1)
#
#     def __getitem__(self, index):
#         # 映射逻辑: index -> z (img1), z+1 (img2/target), z+2 (img3)
#         z = index
#
#         with h5py.File(self.hdf_path, 'r') as f:
#             # 读取原始三帧 (Z, Y, X)
#             img1_raw = f['volumes/raw'][z]
#             img2_raw = f['volumes/raw'][z + 1]  # Ground Truth
#             img3_raw = f['volumes/raw'][z + 2]
#
#         # 读取 Step 1 生成的插值帧 (文件名 slice_XXX_inter.png)
#         # 注意：Step 1 代码生成的索引是 z+1 (从1开始还是0开始需核对，Step1代码中是 z+1)
#         interp_name = f'slice_{str(z + 1).zfill(3)}_inter.png'
#         interp_path = os.path.join(self.interp_root, interp_name)
#
#         if os.path.exists(interp_path):
#             img_inter_raw = Image.open(interp_path).convert('RGB')  # 转灰度
#             img_inter_raw = np.array(img_inter_raw)
#         else:
#             # 如果找不到插值图，为了不报错，临时用img1代替(仅用于调试)
#             img_inter_raw = img1_raw
#
#             # 转换为 Tensor 并归一化
#
#         # 增加裁剪或缩放逻辑 (例如裁剪到 1024x1024)
#         # 或者是 Padding 到 1280x1280
#         crop_size = 256
#
#         # 简单的中心裁剪示例
#         h, w = img1_raw.shape
#         start_h = (h - crop_size) // 2
#         start_w = (w - crop_size) // 2
#
#         img1_raw = img1_raw[start_h:start_h + crop_size, start_w:start_w + crop_size]
#         img2_raw = img2_raw[start_h:start_h + crop_size, start_w:start_w + crop_size]
#         img3_raw = img3_raw[start_h:start_h + crop_size, start_w:start_w + crop_size]
#         img_inter_raw = img_inter_raw[start_h:start_h + crop_size, start_w:start_w + crop_size]
#
#         # 注意：HDF数据通常是 Numpy 数组，需转为 PIL 或直接处理
#         img1 = self.transform(Image.fromarray(img1_raw))
#         img2 = self.transform(Image.fromarray(img2_raw))
#         img3 = self.transform(Image.fromarray(img3_raw))
#         img_inter = self.transform(Image.fromarray(img_inter_raw))
#
#         # 生成 Mask (Flow训练有时不需要复杂Mask，只要Input和Target)
#         # 这里生成一个全0的dummy mask，形状与img1一致
#         mask = torch.zeros_like(img1)
#
#         name = f"slice_{z}"
#
#         return img1, img2, img3, img_inter, mask, name

class HDFDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.split = args.split  # 'train' or 'valid'
        self.crop_size = 256  # 通常是 256

        # 1. HDF 文件路径
        self.hdf_path = os.path.join(args.file_root, args.file_name)

        # 2. Step 1 生成的插值图片路径
        file_id = os.path.splitext(args.file_name)[0]
        self.interp_root = os.path.join("Prediction/train", file_id, "get_interpolated_results")

        if not os.path.exists(self.interp_root):
            print(f"警告: 找不到Step 1的插值结果目录: {self.interp_root}")

        # 3. 读取 HDF 获取真实的物理切片总数
        with h5py.File(self.hdf_path, 'r') as f:
            self.real_z_dim = f['volumes/raw'].shape[0]

        # 4. 构建虚拟索引列表
        valid_indices = list(range(self.real_z_dim - 2))

        self.data_indices = []
        if self.split == 'train':
            num_traindata = getattr(args, 'num_traindata', 2000)
            repeat_times = num_traindata // len(valid_indices)
            remainder = num_traindata % len(valid_indices)
            self.data_indices = valid_indices * repeat_times + valid_indices[:remainder]
            random.shuffle(self.data_indices)
        else:
            self.data_indices = valid_indices

        # [修改点 1] 定义 RGB 图像预处理 (3通道归一化)
        # 将 mean=[0.5] 改为 mean=[0.5, 0.5, 0.5]
        # 将 std=[0.5] 改为 std=[0.5, 0.5, 0.5]
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.data_indices)

    def _generate_mask(self):
        """生成随机矩形 Mask"""
        mask = np.zeros([self.crop_size, self.crop_size], dtype=np.float32)
        mask_area_size = 0.5 * self.crop_size * self.crop_size

        h_ = random.randint(int(0.65 * self.crop_size), int(0.75 * self.crop_size))
        w_ = int(mask_area_size // h_)

        c_h, c_w = self.crop_size // 2, self.crop_size // 2
        mask[c_h - h_ // 2: c_h + h_ // 2, c_w - w_ // 2: c_w + w_ // 2] = 1

        # [修改点 2] Mask 也需要扩充为 3 通道吗？
        # 通常 Mask 保持单通道 (1, H, W) 即可，用于广播乘法。
        # 如果你的网络要求 Mask 也是 3 通道，可以在这里 repeat。
        # 这里暂时保持单通道 (1, H, W)，绝大多数 Inpainting 网络都支持 mask 广播。
        mask = mask[np.newaxis, :, :]
        return mask

    def __getitem__(self, index):
        # 1. 获取真实的 Z 轴索引
        z = self.data_indices[index]

        # 2. 读取数据 (Img1, Img2, Img3)
        with h5py.File(self.hdf_path, 'r') as f:
            img1_raw = f['volumes/raw'][z]
            img2_raw = f['volumes/raw'][z + 1]  # Ground Truth
            img3_raw = f['volumes/raw'][z + 2]

        # 3. 读取插值图 (Img_Inter)
        interp_name = f'slice_{str(z + 1).zfill(3)}_inter.png'
        interp_path = os.path.join(self.interp_root, interp_name)

        if os.path.exists(interp_path):
            # [修改点 3] 确保插值图读取后转为 RGB
            img_inter_pil = Image.open(interp_path).convert('RGB')
            img_inter_raw = np.array(img_inter_pil)
        else:
            # 如果缺图，暂时用 img1_raw 替代，注意维度匹配
            # 这里先不转 RGB，下面统一转
            img_inter_raw = img1_raw

            # 4. 数据一致性转换 (Numpy -> PIL -> RGB)
        # [修改点 4] 核心修改：在这里强制转换为 'RGB'
        # HDF 读取出来的通常是灰度 (H, W)，转换后变成 (H, W, 3)
        img1_pil = Image.fromarray(img1_raw).convert('RGB')
        img2_pil = Image.fromarray(img2_raw).convert('RGB')
        img3_pil = Image.fromarray(img3_raw).convert('RGB')

        # 针对 img_inter_raw 可能是 RGB 也可能是灰度的情况，重新转 PIL 再转 RGB 确保万无一失
        img_inter_pil = Image.fromarray(img_inter_raw).convert('RGB')

        # 确保插值图大小和原图一致
        if img_inter_pil.size != img1_pil.size:
            img_inter_pil = img_inter_pil.resize(img1_pil.size, Image.BILINEAR)

        # 5. 随机裁剪 (Random Crop)
        if self.split == 'train':
            W, H = img1_pil.size
            if H > self.crop_size and W > self.crop_size:
                top = random.randint(0, H - self.crop_size)
                left = random.randint(0, W - self.crop_size)
            else:
                top, left = 0, 0

            region = (left, top, left + self.crop_size, top + self.crop_size)

            img1_pil = img1_pil.crop(region)
            img2_pil = img2_pil.crop(region)
            img3_pil = img3_pil.crop(region)
            img_inter_pil = img_inter_pil.crop(region)

            mask = self._generate_mask()

        else:
            # Valid 模式
            mask = np.zeros((1, img1_pil.height, img1_pil.width), dtype=np.float32)

        # 6. 转 Tensor 并归一化
        # 此时 PIL Image 已经是 RGB 模式，ToTensor 会自动生成 (3, H, W)
        img1 = self.to_tensor_norm(img1_pil)
        img2 = self.to_tensor_norm(img2_pil)
        img3 = self.to_tensor_norm(img3_pil)
        img_inter = self.to_tensor_norm(img_inter_pil)

        # Mask 转 Tensor
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask)

        img1_name = f"slice_{z}_patch"
        return img1, img2, img3, img_inter, mask, img1_name
# -----------------------------------------------------------

def disabled_train(self, mode=True):
    return self


class Trainer():

    def __init__(self, args):
        self.args = args
        self.epoch = 0
        self.iteration = 0

        # --- 修改：使用我们自定义的 HDFDataset ---
        print(f"正在加载 HDF 数据集: {args.file_name} ...")
        self.train_dataset = HDFDataset(args)
        # ---------------------------------------

        worker_init_fn = partial(set_seed, base=args.seed)
        self.train_sampler = None
        if self.args.distributed:
            self.train_sampler = DistributedSampler(self.train_dataset, num_replicas=self.args.world_size,
                                                    rank=self.args.global_rank)

        # 计算每个进程的 Batch Size
        self.batch_size = self.args.batch_size // self.args.world_size

        self.train_loader = DataLoader(self.train_dataset,
                                       batch_size=self.batch_size,
                                       shuffle=(self.train_sampler is None), num_workers=self.args.num_workers,
                                       pin_memory=True, sampler=self.train_sampler, worker_init_fn=worker_init_fn)

        print('self.batch_size per GPU is', self.batch_size)

        # set up losses and metrics
        self.SSIM = set_device(MS_SSIM())
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = set_device(LPIPS().eval())
        self.flow_writer = None
        self.warp = Backwarp()
        self.step = args.step
        self.summary = {}
        if self.args.global_rank == 0 or (not self.args.distributed):
            # 确保日志目录存在
            if not os.path.exists(os.path.join(self.args.save_dir, 'flow')):
                os.makedirs(os.path.join(self.args.save_dir, 'flow'))
            self.flow_writer = SummaryWriter(os.path.join(self.args.save_dir, 'flow'))

        # 动态加载模型
        net = importlib.import_module('model.' + args.model_name)
        self.net = set_device(net.FlowInterpNet())
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.args.lr, betas=(self.args.beta1, self.args.beta2))

        self.load()
        self.multiscale_weights = [1, 0.64, 0.32, 0.16]
        if self.args.distributed:
            print('distributed is true')
            self.net = DDP(self.net, device_ids=[self.args.local_rank], output_device=self.args.local_rank,
                           broadcast_buffers=True, find_unused_parameters=True)

    def get_lr(self):
        return self.optim.param_groups[0]['lr']

    def adjust_learning_rate(self):
        baselr = self.args.lr
        total_epoch = self.epoch
        lr = baselr
        if total_epoch < 500:
            lr = baselr
        elif total_epoch < 800:
            lr = baselr / 2.
        elif total_epoch < 1200:
            lr = baselr / 4.
        elif total_epoch < 1400:
            lr = baselr / 8.

        new_lr = lr
        if new_lr != self.get_lr():
            print('new_lr is', new_lr)
            for param_group in self.optim.param_groups:
                param_group['lr'] = new_lr

    def tv_loss(self, x, epsilon=1e-6):
        loss = torch.mean(torch.sqrt(
            (x[:, :, :-1, :-1] - x[:, :, 1:, :-1]) ** 2 +
            (x[:, :, :-1, :-1] - x[:, :, :-1, 1:]) ** 2 + epsilon * epsilon
        )
        )
        return loss

    def load(self):
        model_path = self.args.save_dir
        # 检查目录是否存在
        if not os.path.exists(model_path):
            os.makedirs(model_path)

        if os.path.isfile(os.path.join(model_path, 'latest.ckpt')):
            latest_epoch = open(os.path.join(model_path, 'latest.ckpt'), 'r').read().splitlines()[-1]
        else:
            ckpts = [os.path.basename(i).split('.pth')[0] for i in glob.glob(os.path.join(model_path, '*.pth'))]
            ckpts.sort()
            latest_epoch = ckpts[-1] if len(ckpts) > 0 else None
        if latest_epoch is not None:
            flow_path = os.path.join(model_path, 'flow_{}.pth'.format(str(latest_epoch).zfill(5)))
            opt_path = os.path.join(model_path, 'opt_{}.pth'.format(str(latest_epoch).zfill(5)))
            if self.args.global_rank == 0:
                print('Loading model from {}...'.format(flow_path))

            data = torch.load(flow_path, map_location=lambda storage, loc: set_device(storage))
            self.net.load_state_dict(data['net'])
            data = torch.load(opt_path, map_location=lambda storage, loc: set_device(storage))
            self.optim.load_state_dict(data['optim'])
            self.epoch = data['epoch']
            print('self.epoch is', self.epoch)
            self.iteration = data['iteration']
        else:
            if self.args.global_rank == 0:
                print('Warnning: There is no trained model found. An initialized model will be used.')

    def save(self, it):
        if self.args.global_rank == 0:
            flow_path = os.path.join(self.args.save_dir, 'flow_{}.pth'.format(str(it).zfill(5)))
            opt_path = os.path.join(self.args.save_dir, 'opt_{}.pth'.format(str(it).zfill(5)))
            print('\nsaving model to {} ...'.format(flow_path))
            if isinstance(self.net, torch.nn.DataParallel) or isinstance(self.net, DDP):
                net = self.net.module
            else:
                net = self.net
            torch.save({'net': net.state_dict()}, flow_path)
            torch.save({'epoch': self.epoch,
                        'iteration': self.iteration,
                        'optim': self.optim.state_dict()}, opt_path)
            os.system('echo {} > {}'.format(str(it).zfill(5), os.path.join(self.args.save_dir, 'latest.ckpt')))

    def add_summary(self, writer, name, val):
        if name not in self.summary:
            self.summary[name] = 0
        self.summary[name] += val
        if writer is not None and self.epoch % 1 == 0:
            writer.add_scalar(name, self.summary[name], self.epoch)
        self.summary[name] = 0

    def _train_epoch(self):

        progbar = Progbar(len(self.train_dataset), width=20, stateful_metrics=['epoch', 'iter'])
        mae = 0

        record_hole_recon_loss = 0
        record_valid_recon_loss = 0
        record_SSIM_loss = 0
        record_perceptual_loss = 0
        record_gen_loss = 0

        for i, (img1, img2, img3, img_inter, mask, name) in enumerate(self.train_loader):
            self.iteration += 1
            end = time.time()

            img1, img2, img3, img_inter, mask = set_device([img1, img2, img3, img_inter, mask])
            mask_img = img2 * (1 - mask) + mask

            pyramid_flow = self.net(img_inter, mask_img, mask)

            if self.flow_writer is not None:
                self.add_summary(self.flow_writer, 'lr/flow_lr', self.get_lr())

            gen_loss = 0

            for f, weight in zip(pyramid_flow, self.multiscale_weights):
                f = F.interpolate(f, scale_factor=2, mode='bilinear', align_corners=True)
                resize_img_inter = F.interpolate(img_inter, size=f.size()[2:4], mode='bilinear', align_corners=True)
                resize_img2 = F.interpolate(img2, size=f.size()[2:4], mode='bilinear', align_corners=True)
                resize_mask = F.interpolate(mask, size=f.size()[2:4], mode='bilinear', align_corners=True)

                locate_mask = torch.ones_like(f)[:, :1, :, :]

                map_img = self.warp(resize_img_inter, f)
                map_mask = torch.where(self.warp(locate_mask, f) > 0.7, 1, 0)

                # 防止除以0
                mean_mask = torch.mean(resize_mask) + 1e-8
                mean_valid_mask = torch.mean(map_mask.float() * (1 - resize_mask)) + 1e-8

                hole_loss = self.l1_loss(resize_img2 * resize_mask, map_img * resize_mask) / mean_mask
                valid_loss = self.l1_loss(resize_img2 * map_mask * (1 - resize_mask),
                                          map_img * map_mask * (1 - resize_mask)) / mean_valid_mask
                SSIM_loss = (1 - self.SSIM((resize_img2 * map_mask + 1) / 2 * 255,
                                           (map_img * map_mask + 1) / 2 * 255)) / (torch.mean(map_mask.float()) + 1e-8)

                # Perceptual Loss 需要注意输入维度
                p_loss = self.perceptual_loss(resize_img2 * map_mask.contiguous(), map_img * map_mask.contiguous())
                perceptual_loss = torch.mean(torch.squeeze(p_loss)) / (torch.mean(map_mask.float()) + 1e-8)

                resize_gen_loss = 5 * hole_loss + 1 * valid_loss + SSIM_loss + perceptual_loss

                record_hole_recon_loss += hole_loss * 5 * weight
                record_valid_recon_loss += valid_loss * 1 * weight
                record_SSIM_loss += SSIM_loss * 1 * weight
                record_perceptual_loss += perceptual_loss * 1 * weight
                record_gen_loss += resize_gen_loss * weight
                gen_loss += resize_gen_loss

            # generator backward
            self.optim.zero_grad()
            gen_loss.backward()
            self.optim.step()

            # logs
            speed = img1.size(0) / (time.time() - end) * self.args.world_size
            logs = [("epoch", self.epoch), ("iter", self.iteration), ("lr", self.get_lr()),
                    ('mae', mae), ('samples/s', speed)]
            if self.args.global_rank == 0:
                progbar.add(len(img1) * self.args.world_size, values=logs \
                    if self.args.verbosity else [x for x in logs if not x[0].startswith('l_')])

            # saving and evaluating
            if self.iteration % self.args.save_freq == 0:
                self.save(int(self.iteration // self.args.save_freq))
            if self.iteration > self.args.iterations:
                break

            # save_image (预览图)
            if self.epoch % int(self.args.img_save_freq) == 0 and self.args.global_rank == 0 and i == 0:
                inpaint_file_name = 'epoch_{}/'.format(str(self.epoch).zfill(5))
                if not os.path.exists(self.args.img_save_dir):
                    os.makedirs(self.args.img_save_dir)
                inpaint_save_path = os.path.join(self.args.img_save_dir, inpaint_file_name)
                if not os.path.exists(inpaint_save_path):
                    os.makedirs(inpaint_save_path)

                # 保存第一张样本用于观察
                vutils.save_image((img1 + 1) / 2, os.path.join(inpaint_save_path, 'img1.png'))
                vutils.save_image((img3 + 1) / 2, os.path.join(inpaint_save_path, 'img3.png'))
                vutils.save_image((map_img + 1) / 2, os.path.join(inpaint_save_path, 'flow_pred.png'))

        if self.flow_writer is not None:
            self.add_summary(self.flow_writer, 'loss/record_valid_recon_loss',
                             record_valid_recon_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.flow_writer, 'loss/record_hole_recon_loss',
                             record_hole_recon_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.flow_writer, 'loss/record_SSIM_loss',
                             record_SSIM_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.flow_writer, 'loss/record_perceptual_loss',
                             record_perceptual_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.flow_writer, 'loss/record_gen_loss',
                             record_gen_loss.item() * self.args.batch_size / len(self.train_dataset))

    def train(self):
        print('start training')
        if self.args.split == 'train':
            while True:
                self.epoch += 1
                start_time = time.time()
                if self.args.distributed:
                    self.train_sampler.set_epoch(self.epoch)
                self._train_epoch()
                print('time is', time.time() - start_time)
                print('train epoch is', self.epoch)
                if self.epoch > self.args.epoch:
                    break
            print('\nEnd training....')
        elif self.args.split == 'valid':
            # self._test_epoch() # 需要确保有test逻辑，暂略
            pass