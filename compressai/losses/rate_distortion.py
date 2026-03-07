# Copyright (c) 2021-2024, InterDigital Communications, Inc
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import math

import torch
import torch.nn as nn

from pytorch_msssim import ms_ssim

from compressai.registry import register_criterion
import torch.nn.functional as F
import kornia
@register_criterion("RateDistortionLoss")
# class RateDistortionLoss(nn.Module):
#     """Custom rate distortion loss with a Lagrangian parameter."""
#
#     def __init__(self, lmbda, n_block=4, metric="mse", return_type="all"):
#         super().__init__()
#         self.n_block = n_block
#         if metric == "mse":
#             self.metric = nn.MSELoss(reduction='none')
#         elif metric == "ms-ssim":
#             self.metric = ms_ssim
#         else:
#             raise NotImplementedError(f"{metric} is not implemented!")
#         self.lmbda = lmbda
#         self.return_type = return_type
#
#     def forward(self, output, target):
#         N, _, H, W = target.size()
#         out = {}
#         num_pixels = N * H * W
#
#         out["bpp_loss"] = sum(
#             (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
#             for likelihoods in output["likelihoods"].values()
#         )
#         if self.metric == ms_ssim:
#             out["ms_ssim_loss"] = self.metric(output["x_hat"], target, data_range=1)
#             distortion = 1 - out["ms_ssim_loss"]
#             out["mse_loss"] = None
#         else:
#             out["mse_loss"] = self.metric(output["x_hat"], target)
#             distortion = 255**2 * out["mse_loss"]
#             out["ms_ssim_loss"] = None
#
#         if not torch.is_tensor(self.lmbda):
#             lmbda = torch.tensor(self.lmbda).expand(N).cuda()
#         else:
#             lmbda = self.lmbda
#         distortion = distortion.view(N, -1, self.n_block, H//self.n_block, self.n_block, W//self.n_block)
#         lmbda = lmbda.view(N, 1, self.n_block, 1, self.n_block, 1).expand_as(distortion)
#         # lmbda = lmbda.view(-1, 1, 1, 1).expand_as(distortion)
#         out["loss"] = torch.mean(lmbda * distortion) + out["bpp_loss"]
#         if self.return_type == "all":
#             return out
#         else:
#             return out[self.return_type]

def rgb_to_hed(rgb_tensor):
    """将RGB张量转换为HED空间（输入范围[0, 1]，形状[B, C, H, W]）"""
    # 定义H&E染色矩阵（参考Macenko方法）
    stain_matrix = torch.tensor(
        [[0.65, 0.70, 0.29],
         [0.07, 0.99, 0.11],
         [0.27, 0.57, 0.78]],
        device=rgb_tensor.device,
        dtype=rgb_tensor.dtype
    )

    # 计算染色矩阵的逆（确保可逆）
    inv_stain_matrix = torch.linalg.inv(stain_matrix.T)  # 形状 [3, 3]

    # 计算光密度（Optical Density）
    od = -torch.log(rgb_tensor + 1e-6)  # 避免log(0)

    # 调整形状为 [B*H*W, 3]
    B, C, H, W = od.shape
    od_reshaped = od.permute(0, 2, 3, 1).reshape(-1, 3)  # [B*H*W, 3]

    # 矩阵乘法求解HED分量
    hed_reshaped = torch.mm(od_reshaped, inv_stain_matrix)  # [B*H*W, 3]

    # 恢复形状为 [B, C, H, W]
    hed_tensor = hed_reshaped.reshape(B, H, W, 3).permute(0, 3, 1, 2)
    return hed_tensor


class RateDistortionLoss(nn.Module):
    """Custom rate distortion loss with a Lagrangian parameter."""

    def __init__(self, lmbda, beta=1, n_block=4, metric="mse", return_type="all", args=None):
        super().__init__()
        self.n_block = n_block
        if metric == "mse":
            self.metric = nn.MSELoss(reduction='none')
        elif metric == "ms-ssim":
            self.metric = ms_ssim
        else:
            raise NotImplementedError(f"{metric} is not implemented!")
        self.lmbda = lmbda
        self.beta = beta  # 新增特征损失的权重
        self.return_type = return_type
        self.use_hed_loss = args.hed_loss
        self.rgb_to_lab = kornia.color.rgb_to_lab
        self.use_brightness = args.brightness_loss
        self.lambda_brightness = args.lambda_brightness
        # print('brightness loss use', self.use_brightness)
        # print('brightness loss lambda', self.lambda_brightness)


    def _safe_lab_conversion(self, x):
        x_clamped = torch.clamp(x, 1e-3, 0.999)
        x_linear = torch.where(x_clamped <= 0.04045,
                               x_clamped / 12.92,
                               ((x_clamped + 0.055) / 1.055) ** 2.4)
        lab = self.rgb_to_lab(x_linear)
        # 使用非in-place clamp
        lab = torch.cat([
            torch.clamp(lab[:, 0:1, :, :], 0, 100),
            torch.clamp(lab[:, 1:, :, :], -128, 127)
        ], dim=1)
        return lab

    def forward(self, output, image, feature=None):
        N, _, H, W = image.size()
        if feature is not None:
            _, _, H_feature, W_feature = feature.size()
        out = {}
        num_pixels = N * H * W
        if not torch.is_tensor(self.lmbda):
            lmbda = torch.tensor(self.lmbda).expand(N).cuda()
        else:
            lmbda = self.lmbda

        # 计算bpp损失
        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        # print(output["x_hat"].shape)
        # print(image.shape)

        # 计算图像重建损失（MSE或MS-SSIM）
        if self.metric == ms_ssim:
            out["ms_ssim_loss"] = self.metric(output["x_hat"], image, data_range=1)
            distortion = 1 - out["ms_ssim_loss"]
            out["mse_loss"] = None

        else:
            out["mse_loss"] = self.metric(output["x_hat"], image)
            distortion = 255**2 * out["mse_loss"]
            out["ms_ssim_loss"] = None

        # 计算特征重建损失（如果提供了特征）
        if feature is not None:
            out["feature_loss"] = 1 - F.cosine_similarity(output["feature_hat"], feature.to(torch.float32), dim=1)
            feature_loss = out["feature_loss"]
            feature_loss = feature_loss.view(N, -1, self.n_block, H_feature // self.n_block, self.n_block,
                                             W_feature // self.n_block)
            feature_lmbda = lmbda.view(N, 1, self.n_block, 1, self.n_block, 1).expand_as(feature_loss)
        else:
            out["feature_loss"] = None
            feature_loss = torch.zeros_like(distortion, dtype=torch.float32)
            feature_lmbda = torch.zeros_like(distortion, dtype=torch.float32) # 如果没有特征，设置为0

        # 更新distortion以适应特征损失
        distortion = distortion.view(N, -1, self.n_block, H//self.n_block, self.n_block, W//self.n_block)
        # img_lmbda = lmbda.view(N, 1, self.n_block, 1, self.n_block, 1).expand_as(distortion)
        img_lmbda = (lmbda.view(N, 1, 1, 1, 1, 1) if len(lmbda.shape) == 1 or lmbda.shape[1] == 1 else lmbda.view(N, 1,
                                                                                                                  int(
                                                                                                                      lmbda.shape[
                                                                                                                          1] ** 0.5),
                                                                                                                  1,
                                                                                                                  int(
                                                                                                                      lmbda.shape[
                                                                                                                          1] ** 0.5),
                                                                                                                  1) if int(
            lmbda.shape[1] ** 0.5) ** 2 == lmbda.shape[1] else (_ for _ in ()).throw(ValueError(
            f"Unsupported lambda shape: {lmbda.shape}. The second dimension must be a perfect square."))).expand_as(
            distortion)

        brightness_loss = F.mse_loss(output["x_hat"].mean(dim=[1,2,3]), image.mean(dim=[1,2,3]))
        out["brightness_loss"] = brightness_loss

        # # HED Loss
        if self.use_hed_loss:
            # ==== 修正后的Lab转换 ====
            lab_output = self._safe_lab_conversion(output["x_hat"])
            lab_target = self._safe_lab_conversion(image)

            ab_output = lab_output[:, 1:, :, :]
            ab_target = lab_target[:, 1:, :, :]

            # ==== 数值稳定化处理 ====
            SCALE_AB = 128.0  # 扩大缩放系数
            ab_output = ab_output / SCALE_AB
            ab_target = ab_target / SCALE_AB

            # 计算MSE时考虑缩放补偿
            loss_ab = self.metric(ab_output, ab_target) * (SCALE_AB / 127.0) ** 2

            # ==== 梯度保护 ====
            loss_ab = torch.clamp(loss_ab, max=1e4).view(N, -1, self.n_block, H//self.n_block, self.n_block, W//self.n_block)
            ab_lmbda = lmbda.view(N, 1, self.n_block, 1, self.n_block, 1).expand_as(loss_ab)

            out["loss"] = torch.mean(img_lmbda * distortion) + 0.1 * torch.mean(ab_lmbda * loss_ab) + out["bpp_loss"] + torch.mean(
                self.beta * feature_lmbda * feature_loss)

            # hed_output = rgb_to_hed(output["x_hat"])
            # hed_target = rgb_to_hed(image)
            # loss_hed = F.l1_loss(hed_output, hed_target, reduction='none').view(N, -1, self.n_block, H//self.n_block, self.n_block, W//self.n_block)
            # out["loss"] = torch.mean(img_lmbda * distortion) + 0.1 * torch.mean(img_lmbda * loss_hed) + out["bpp_loss"] + torch.mean(
            #     self.beta * feature_lmbda * feature_loss)
        else:
            if self.use_brightness:
                out["loss"] = torch.mean(img_lmbda * distortion) + out["bpp_loss"] + torch.mean(self.beta * feature_lmbda * feature_loss) + self.lambda_brightness * brightness_loss
            else:
                out["loss"] = torch.mean(img_lmbda * distortion) + out["bpp_loss"] + torch.mean(self.beta * feature_lmbda * feature_loss)

        # out["loss"] = torch.mean(img_lmbda * distortion) + torch.mean(self.beta * feature_lmbda * feature_loss)
        # print(torch.mean(img_lmbda * distortion).item(), out['bpp_loss'].item(), torch.mean(self.beta * feature_lmbda * feature_loss).item())
        if self.return_type == "all":
            return out
        else:
            return out[self.return_type]
