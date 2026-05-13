import argparse
import os
import random
import importlib

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.utils as vutils

from model.FlowInterp import Backwarp
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# 尝试导入 piq
try:
    import piq
    HAS_PIQ = True
except ImportError:
    HAS_PIQ = False
    print("[Info] 未检测到 'piq' 库。SSIM / FSIM / FID 将不会被计算。")
    print("       如需安装: pip install piq")


# =========================================================
# 0. 指标工具
# =========================================================
class Metrics:
    def __init__(self, device, enable_fid=False):
        self.device = device
        # self.enable_fid = enable_fid and HAS_PIQ
        self.enable_fid = True

        self.psnr_scores = []
        self.ssim_scores = []
        self.fsim_scores = []

        self.fake_images = []
        self.real_images = []
        self.fid_score = None

    def update(self, pred, target):
        """
        pred, target: (B, 3, H, W), range [-1, 1]
        """
        pred_01 = torch.clamp((pred + 1.0) / 2.0, 0.0, 1.0)
        target_01 = torch.clamp((target + 1.0) / 2.0, 0.0, 1.0)

        # PSNR
        if HAS_PIQ:
            try:
                batch_psnr = piq.psnr(pred_01, target_01, data_range=1.0, reduction='none')
                self.psnr_scores.extend(batch_psnr.detach().cpu().tolist())
            except Exception as e:
                print(f"PSNR error: {e}")
                mse = torch.mean((pred_01 - target_01) ** 2, dim=[1, 2, 3])
                batch_psnr = -10.0 * torch.log10(mse + 1e-8)
                self.psnr_scores.extend(batch_psnr.detach().cpu().tolist())
        else:
            mse = torch.mean((pred_01 - target_01) ** 2, dim=[1, 2, 3])
            batch_psnr = -10.0 * torch.log10(mse + 1e-8)
            self.psnr_scores.extend(batch_psnr.detach().cpu().tolist())

        # SSIM
        if HAS_PIQ:
            try:
                batch_ssim = piq.ssim(pred_01, target_01, data_range=1.0, reduction='none')
                self.ssim_scores.extend(batch_ssim.detach().cpu().tolist())
            except Exception as e:
                print(f"SSIM error: {e}")

        # FSIM
        if HAS_PIQ:
            try:
                batch_fsim = piq.fsim(pred_01, target_01, data_range=1.0, reduction='none')
                self.fsim_scores.extend(batch_fsim.detach().cpu().tolist())
            except Exception as e:
                print(f"FSIM error: {e}")

        # FID 收集
        if self.enable_fid:
            self.fake_images.append(pred_01.detach().cpu())
            self.real_images.append(target_01.detach().cpu())

    def _compute_fid_formula(self):
        """
        FID = ||mu1 - mu2||^2 + Tr(C1 + C2 - 2 * sqrt(C1 * C2))
        """
        if not self.enable_fid:
            return None

        if len(self.fake_images) == 0 or len(self.real_images) == 0:
            return None

        try:
            fake = torch.cat(self.fake_images, dim=0).to(self.device)
            real = torch.cat(self.real_images, dim=0).to(self.device)

            feature_extractor = piq.feature_extractors.InceptionV3(
                resize_input=True,
                normalize_input=True
            ).to(self.device)
            feature_extractor.eval()

            with torch.no_grad():
                fake_feats = feature_extractor(fake)
                real_feats = feature_extractor(real)

            if isinstance(fake_feats, (list, tuple)):
                fake_feats = fake_feats[0]
            if isinstance(real_feats, (list, tuple)):
                real_feats = real_feats[0]

            fake_feats = fake_feats.detach().cpu().numpy().reshape(fake_feats.shape[0], -1)
            real_feats = real_feats.detach().cpu().numpy().reshape(real_feats.shape[0], -1)

            mu_fake = np.mean(fake_feats, axis=0)
            mu_real = np.mean(real_feats, axis=0)

            sigma_fake = np.cov(fake_feats, rowvar=False)
            sigma_real = np.cov(real_feats, rowvar=False)

            eps = 1e-6
            sigma_fake += np.eye(sigma_fake.shape[0]) * eps
            sigma_real += np.eye(sigma_real.shape[0]) * eps

            diff = mu_fake - mu_real
            covmean, _ = linalg.sqrtm(sigma_fake @ sigma_real, disp=False)

            if np.iscomplexobj(covmean):
                covmean = covmean.real

            fid = diff.dot(diff) + np.trace(sigma_fake + sigma_real - 2.0 * covmean)

            if np.isnan(fid) or np.isinf(fid):
                return None

            return float(fid)

        except Exception as e:
            print(f"FID error: {e}")
            return None

    def report(self):
        avg_psnr = np.mean(self.psnr_scores) if len(self.psnr_scores) > 0 else 0.0
        avg_ssim = np.mean(self.ssim_scores) if len(self.ssim_scores) > 0 else 0.0
        avg_fsim = np.mean(self.fsim_scores) if len(self.fsim_scores) > 0 else 0.0

        if self.enable_fid:
            self.fid_score = self._compute_fid_formula()

        print("\n" + "=" * 42)
        print("              Test Metrics Report")
        print("=" * 42)
        print(f"PSNR: {avg_psnr:.4f}")
        print(f"SSIM: {avg_ssim:.4f}")
        print(f"FSIM: {avg_fsim:.4f}")
        print(f"FID : {self.fid_score:.4f}")
        # if HAS_PIQ:
        #     print(f"SSIM: {avg_ssim:.4f}")
        #     print(f"FSIM: {avg_fsim:.4f}")
        #     if self.enable_fid:
        #         if self.fid_score is not None:
        #             print(f"FID : {self.fid_score:.4f}")
        #         else:
        #             print("FID : Failed")
        # else:
        #     print("SSIM / FSIM / FID: Skipped (install 'piq')")
        print("=" * 42 + "\n")


# =========================================================
# 1. 数据集
#    - 使用 test volume
#    - 随机裁 100 个 256x256 patch
#    - 中心矩形 mask
#    - 只有一个 mask 超参数: mask_ratio
# =========================================================
class CREMITestDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.crop_size = args.crop_size
        self.num_samples = args.num_samples
        self.seed = args.seed

        self.hdf_path = os.path.join(args.file_root, args.file_name)
        if not os.path.exists(self.hdf_path):
            raise FileNotFoundError(f"HDF file not found: {self.hdf_path}")

        with h5py.File(self.hdf_path, 'r') as f:
            self.raw_shape = f['volumes/raw'].shape
            self.total_z = self.raw_shape[0]
            self.h = self.raw_shape[1]
            self.w = self.raw_shape[2]

        if self.h < self.crop_size or self.w < self.crop_size:
            raise ValueError(
                f"Crop size {self.crop_size} is larger than image size ({self.h}, {self.w})"
            )

        file_id = os.path.splitext(args.file_name)[0]
        self.interp_root = os.path.join(args.interp_root, file_id, "get_interpolated_results")

        rng = random.Random(self.seed)
        valid_z_indices = list(range(1, self.total_z - 1))

        self.samples = []
        for _ in range(self.num_samples):
            z = rng.choice(valid_z_indices)
            top = rng.randint(0, self.h - self.crop_size)
            left = rng.randint(0, self.w - self.crop_size)
            self.samples.append((z, top, left))

        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return self.num_samples

    def _load_interpolated_image(self, z, fallback_img):
        """
        读取中间帧预插值结果。
        如果不存在，则退化为上一帧。
        """
        interp_name = f"slice_{str(z).zfill(3)}_inter.png"
        interp_path = os.path.join(self.interp_root, interp_name)

        if os.path.exists(interp_path):
            img = Image.open(interp_path).convert("RGB")
            if img.size != fallback_img.size:
                img = img.resize(fallback_img.size, Image.BILINEAR)
            return img
        return fallback_img.copy()

    def _generate_rect_mask(self):
        """
        生成中心矩形 mask
        输出:
            mask: [1, H, W], 0=已知区域, 1=待修复区域
        只有一个超参数:
            mask_ratio 表示 mask 面积占整张 patch 的比例
        """
        size = self.crop_size
        ratio = self.args.mask_ratio

        mask = np.zeros((size, size), dtype=np.float32)

        rect_area = ratio * size * size

        # 近似正方形矩形
        rect_h = int(np.sqrt(rect_area))
        rect_w = int(np.sqrt(rect_area))

        rect_h = max(1, min(rect_h, size))
        rect_w = max(1, min(rect_w, size))

        center_y = size // 2
        center_x = size // 2

        top = max(0, center_y - rect_h // 2)
        bottom = min(size, top + rect_h)

        left = max(0, center_x - rect_w // 2)
        right = min(size, left + rect_w)

        mask[top:bottom, left:right] = 1.0
        mask = mask[np.newaxis, :, :]

        return torch.from_numpy(mask)

    def __getitem__(self, index):
        z, top, left = self.samples[index]

        with h5py.File(self.hdf_path, 'r') as f:
            img_prev_raw = f['volumes/raw'][z - 1]
            img_gt_raw = f['volumes/raw'][z]
            img_next_raw = f['volumes/raw'][z + 1]

        img_prev_pil = Image.fromarray(img_prev_raw).convert("RGB")
        img_gt_pil = Image.fromarray(img_gt_raw).convert("RGB")
        img_next_pil = Image.fromarray(img_next_raw).convert("RGB")

        img_inter_pil = self._load_interpolated_image(z, img_prev_pil)

        box = (left, top, left + self.crop_size, top + self.crop_size)
        img_prev_crop = img_prev_pil.crop(box)
        img_gt_crop = img_gt_pil.crop(box)
        img_next_crop = img_next_pil.crop(box)
        img_inter_crop = img_inter_pil.crop(box)

        mask = self._generate_rect_mask()

        sample_name = f"slice_{z:03d}_y{top}_x{left}"

        return (
            self.to_tensor_norm(img_prev_crop),   # img1
            self.to_tensor_norm(img_gt_crop),     # img2 (GT)
            self.to_tensor_norm(img_next_crop),   # img3
            self.to_tensor_norm(img_inter_crop),  # img_inter
            mask,
            sample_name
        )


# =========================================================
# 2. Tester
# =========================================================
class Tester:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(">>> Loading CREMI test dataset...")
        self.dataset = CREMITestDataset(args)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        self.metrics = Metrics(self.device, enable_fid=args.enable_fid)
        self.warp = Backwarp()
        self._load_models()

    def _load_models(self):
        print(">>> Loading models...")

        try:
            flow_module = importlib.import_module('model.' + self.args.flow_model_name)
            self.net_flow = flow_module.FlowInterpNet().to(self.device)
            self._load_checkpoint(self.net_flow, self.args.flow_checkpoint)
        except Exception as e:
            print(f"[Error] Load Flow model failed: {e}")
            raise

        # try:
        #     fuse_module = importlib.import_module('model.' + self.args.fuse_model_name)
        #     self.net_fuse = fuse_module.FlowFuseNet().to(self.device)
        #     self._load_checkpoint(self.net_fuse, self.args.fuse_checkpoint)
        # except Exception as e:
        #     print(f"[Error] Load Fuse model failed: {e}")
        #     raise

        try:
            fuse_module = importlib.import_module('model.' + self.args.fuse_model_name)
            self.net_fuse = fuse_module.InpaintGenerator().to(self.device)
            self._load_checkpoint(self.net_fuse, self.args.fuse_checkpoint)
        except Exception as e:
            print(f"[Error] Load Fuse model failed: {e}")
            raise

        # try:
        #     fuse_module = importlib.import_module('model.' + self.args.fuse_model_name)
        #     self.net_fuse = fuse_module.FusionNet().to(self.device)
        #     self._load_checkpoint(self.net_fuse, self.args.fuse_checkpoint)
        # except Exception as e:
        #     print(f"[Error] Load Fuse model failed: {e}")
        #     raise

        # try:
        #     fuse_module = importlib.import_module('model.' + self.args.fuse_model_name)
        #     self.net_fuse = fuse_module.FSAANet().to(self.device)
        #     self._load_checkpoint(self.net_fuse, self.args.fuse_checkpoint)
        # except Exception as e:
        #     print(f"[Error] Load Fuse model failed: {e}")
        #     raise

    def _load_checkpoint(self, model, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict):
            if 'netG' in checkpoint:
                state_dict = checkpoint['netG']
            elif 'net' in checkpoint:
                state_dict = checkpoint['net']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict, strict=False)
        model.eval()

        print(f"    Loaded: {path}")

    @staticmethod
    def denorm(x):
        return torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)

    def test(self):
        print(">>> Start testing...")

        save_root = self.args.save_dir
        vis_dir = os.path.join(save_root, 'vis')
        pred_dir = os.path.join(save_root, 'pred')
        gt_dir = os.path.join(save_root, 'gt')
        mask_dir = os.path.join(save_root, 'mask')

        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(pred_dir, exist_ok=True)
        os.makedirs(gt_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        print(f"Results will be saved to: {save_root}")
        print(f"mask_ratio = {self.args.mask_ratio}")

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.dataloader):
                img1, img2, img3, img_inter, mask, names = batch

                img1 = img1.to(self.device, non_blocking=True)
                img2 = img2.to(self.device, non_blocking=True)
                img3 = img3.to(self.device, non_blocking=True)
                img_inter = img_inter.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)

                # damaged image:
                # I = I_gt * (1 - m) + m
                # 因为像素范围在 [-1, 1]，白色损坏区域取 +1
                mask_img = img2 * (1.0 - mask) + mask

                # 1) Flow inference
                pyramid_flow = self.net_flow(img_inter, mask_img, mask)
                if isinstance(pyramid_flow, (list, tuple)):
                    flow = pyramid_flow[0]
                else:
                    flow = pyramid_flow

                if flow.size(2) != img_inter.size(2) or flow.size(3) != img_inter.size(3):
                    flow = F.interpolate(
                        flow,
                        size=img_inter.size()[2:],
                        mode='bilinear',
                        align_corners=False
                    )

                warped_inter = self.warp(img_inter, flow)

                # 2) Fuse inference
                pred_result = self.net_fuse(
                    torch.cat([img1, warped_inter, img3], dim=1),
                    mask_img,
                    mask
                )

                # 只在 mask 区域修复，其他区域保留 GT
                comp_img = pred_result * mask + img2 * (1.0 - mask)

                if self.args.debug_identity:
                    self.metrics.update(img2, img2)
                else:
                    self.metrics.update(comp_img, img2)

                self.save_batch(
                    img1, img3, img_inter, mask_img, warped_inter, comp_img, img2, mask, names,
                    vis_dir, pred_dir, gt_dir, mask_dir
                )

                if batch_idx % 5 == 0:
                    print(f"Processed batch {batch_idx}/{len(self.dataloader)}")

        self.metrics.report()

    def save_batch(self, img1, img3, inter, mask_img, warped, comp, gt, mask, names,
                   vis_dir, pred_dir, gt_dir, mask_dir):
        for idx in range(len(names)):
            name = names[idx]

            vis = torch.cat([
                self.denorm(img1[idx]),
                self.denorm(img3[idx]),
                self.denorm(inter[idx]),
                self.denorm(mask_img[idx]),
                self.denorm(warped[idx]),
                self.denorm(comp[idx]),
                self.denorm(gt[idx]),
            ], dim=2)

            vutils.save_image(vis, os.path.join(vis_dir, f"{name}_vis.png"))
            vutils.save_image(self.denorm(comp[idx]), os.path.join(pred_dir, f"{name}.png"))
            vutils.save_image(self.denorm(gt[idx]), os.path.join(gt_dir, f"{name}.png"))
            vutils.save_image(mask[idx], os.path.join(mask_dir, f"{name}_mask.png"))


# =========================================================
# 3. 参数
# =========================================================
def build_parser():
    parser = argparse.ArgumentParser()

    # 数据
    parser.add_argument('--file_root', type=str, default='Dataset/CREMI/test/C/')
    parser.add_argument('--file_name', type=str, default='sample_C+_20160601.hdf')

    # 插值图根目录
    parser.add_argument('--interp_root', type=str, default='Prediction/test')

    # 保存目录
    parser.add_argument('--save_dir', type=str, default='./results_cremi_test_protocol')

    # 采样设置
    parser.add_argument('--crop_size', type=int, default=256)
    parser.add_argument('--num_samples', type=int, default=100,
                        help='test patch 数量，默认 100')
    parser.add_argument('--seed', type=int, default=2024)

    # dataloader
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)

    # 模型
    parser.add_argument(
        '--flow_checkpoint',
        type=str,
        default='./Prediction/train/sample_C_20160501/flow_model_store/FlowInterp_sample_C_20160501.hdf_1250/flow_00356.pth'
    )
    parser.add_argument(
        '--fuse_checkpoint',
        type=str,
        # default='./APTH/A_fuse_store_model/FSAAnet_sample_A_20160501.hdf_256/gen_00090.pth'
        default='../FlowFuse_result/C_fuse_store_model_AOTGAN/aotgan_sample_C_20160501.hdf_256/gen_00100.pth'
    )
    parser.add_argument('--flow_model_name', type=str, default='FlowInterp')
    parser.add_argument('--fuse_model_name', type=str, default='aotgan')
    # parser.add_argument('--model_name', type=str, default='aotgan',
    #                     help='FlowFuse,pennet,SSFnet,aotgan,FSAANet')
    # 指标
    parser.add_argument('--enable_fid', action='store_true',
                        help='是否启用 FID')
    parser.add_argument('--debug_identity', action='store_true',
                        help='调试指标用：强制 pred=gt，正常情况下 FID 应接近 0')

    # 矩形 mask：只有一个超参数
    parser.add_argument('--mask_ratio', type=float, default=0.1,
                        help='矩形mask面积占整张patch的比例，例如0.25表示25%%')

    return parser


# =========================================================
# 4. main
# =========================================================
if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    Tester(args).test()