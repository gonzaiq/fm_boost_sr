import torch
import torch.nn as nn
from typing import Dict, Tuple
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchmetrics.image.fid import FrechetInceptionDistance as FID
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from torchmetrics.image import PeakSignalNoiseRatio as PSNR
from torchmetrics import MeanSquaredError as MSE

def sample_patches(img1: torch.Tensor, img2: torch.Tensor, n_patches: int = 4, patch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples random squared patches of a given size from two images with the same shape.

    Args:
        img1 (torch.Tensor): image tensor of shape [batch, channels, height, width].
        img2 (torch.Tensor): image tensor of shape [batch, channels, height, width].
        n_patches (int, optional): number of patches to sample from each image. Defaults to 4.
        patch_size (int, optional): size of each sampled patch. Defaults to 128.

    Raises:
        AssertionError: if the two image tensors do not have the same shape.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: two tensors containing the cropped patches from `img1` and `img2`, 
                                            each with shape [n_patches * batch_size, channels, patch_size, patch_size].
    """
    # Ensure the images have the same shape
    assert img1.shape == img2.shape, "The two image tensors must have the same shape"
    
    # Get batch size
    batch_size = img1.shape[0]
    
    # Sample random crop parameters for each image in the batch
    crop_params = []
    for _ in range(n_patches):
        crop_params.append(transforms.RandomCrop.get_params(img1[0], output_size=(patch_size, patch_size)))
    
    # Initialize lists for the cropped patches
    croped_img1 = []
    croped_img2 = []

    for i in range(batch_size):
        for anchor in crop_params:
            croped_img1.append(TF.crop(img1[i], *anchor))
            croped_img2.append(TF.crop(img2[i], *anchor))
    
    return torch.stack(croped_img1), torch.stack(croped_img2)

class MetricTracker(nn.Module):
    """
    A module for tracking multiple image quality metrics during model evaluation.
    
    Supports:
    - Frechet Inception Distance (FID)
    - Patch-based Frechet Inception Distance (p-FID)
    - Structural Similarity Index Measure (SSIM)
    - Peak Signal-to-Noise Ratio (PSNR)
    - Mean Squared Error (MSE)
    
    Args:
        fid_flag (bool): Whether to compute FID. Defaults to False.
        patch_fid_flag (bool): Whether to compute p-FID using image patches. Defaults to False.
        ssim_flag (bool): Whether to compute SSIM. Defaults to False.
        psnr_flag (bool): Whether to compute PSNR. Defaults to False.
        mse_flag (bool): Whether to compute MSE. Defaults to False.
        n_patches (int): Number of patches per image for p-FID computation. Defaults to 4.
        patch_size (int): Size of each patch for p-FID computation. Defaults to 512.
    """
    def __init__(self, 
                 fid_flag: bool = False, 
                 patch_fid_flag: bool = False, 
                 ssim_flag: bool = False, 
                 psnr_flag: bool = False, 
                 mse_flag: bool = False, 
                 n_patches: int = 4, 
                 patch_size: int = 512
                 ):
        super().__init__()

        self.patch_fid_flag = patch_fid_flag
        self.fid_flag = fid_flag
        self.ssim_flag = ssim_flag
        self.psnr_flag = psnr_flag
        self.mse_flag = mse_flag
        
        self.patch_fid = FID(
            feature=2048,
            reset_real_features=True,
            normalize=False,
            sync_on_compute=True
        )
        self.fid = FID(
            feature=2048,
            reset_real_features=True,
            normalize=False,
            sync_on_compute=True
        )
        self.ssim = SSIM()
        self.psnr = PSNR()
        self.mse = MSE()

        self.n_patches = n_patches
        self.patch_size = patch_size

    def __call__(self, hr_ims: torch.Tensor, hr_pred: torch.Tensor):
        """
        Updates the selected metrics with the given images.
        
        Args:
            hr_ims (torch.Tensor): High-resolution ground truth images.
            hr_pred (torch.Tensor): High-resolution predicted images.
        """
        
        real_ims = ((hr_ims * 127.5) + 127.5).to(torch.uint8)
        pred_ims = ((hr_pred * 127.5) + 127.5).clip(0, 255).to(torch.uint8)

        # FID
        if self.fid_flag:
            self.fid.update(real_ims, real=True)
            self.fid.update(pred_ims, real=False)
        # p-FID
        if self.patch_fid_flag:
            patches_real, patches_pred = sample_patches(real_ims, pred_ims, self.n_patches, self.patch_size)
            self.patch_fid.update(patches_real, real=True)
            self.patch_fid.update(patches_pred, real=False)
        # SSIM
        if self.ssim_flag:
            self.ssim.update(pred_ims.to(torch.float32), real_ims.to(torch.float32))
        # PSNR
        if self.psnr_flag:
            self.psnr.update(pred_ims, real_ims)
        # MSE
        if self.mse_flag:
            self.mse.update(pred_ims, real_ims)

    def reset(self):
        """Resets all stored metric computations."""
        self.fid.reset()
        self.patch_fid.reset()
        self.ssim.reset()
        self.psnr.reset()
        self.mse.reset()

    def aggregate(self) -> Dict[str, torch.Tensor]:
        """
        Computes and returns the selected metric values.
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing computed metric values.
        """
        out = {}
        if self.fid_flag:
            out["fid"] = self.fid.compute()
        if self.patch_fid_flag:
            out["patch_fid"] = self.patch_fid.compute()
        if self.ssim_flag:
            out["ssim"] = self.ssim.compute()
        if self.psnr_flag:
            out["psnr"] = self.psnr.compute()
        if self.mse_flag:
            out["mse"] = self.mse.compute()
        return out