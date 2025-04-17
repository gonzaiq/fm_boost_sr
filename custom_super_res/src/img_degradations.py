
import torch
import torch.nn.functional as F
import random
import math
from basicsr.data.degradations import random_generate_poisson_noise_pt, circular_lowpass_kernel, random_mixed_kernels, random_generate_gaussian_noise_pt
from typing import List, Tuple
import numpy as np
import cv2
from fmboost.helpers import resize_ims

def blur_image(
    x: torch.Tensor, 
    psinc: float = 0.2,  # Probability of using a sinc kernel
    min_kernel_size: int = 7, 
    max_kernel_size: int = 21
) -> torch.Tensor:
    """
    Applies a random blur to an input image tensor using either a sinc or mixed kernel.

    This function selects a blur kernel of random size within a given range and 
    applies it to the input image via a 2D convolution. With probability `psinc`, 
    the kernel is a sinc low-pass filter; otherwise, it is sampled from various 
    isotropic and anisotropic kernels. The blurred image is normalized back to 
    the range [-1, 1].

    Args:
        x (torch.Tensor): input image tensor with shape [batch, channels, height, width] and values in the range [-1, 1].
        psinc (float, optional): Probability of using a sinc kernel instead of a mixed kernel. Defaults to 0.2.
        min_kernel_size (int, optional): Minimum kernel size (must be an odd number). Defaults to 7.
        max_kernel_size (int, optional): Maximum kernel size (must be an odd number). Defaults to 21.

    Returns:
        torch.Tensor: Blurred image tensor with the same shape as input, normalized back to [-1, 1].
    """

    # general kernel parameters
    kernel_range = [2 * v + 1 for v in range(min_kernel_size//2, max_kernel_size // 2+1)]  # kernel size must be an odd number (basicsr package)

    # sample kernel
    kernel_size = random.choice(kernel_range)

    if random.random() < psinc:
        # sinc kernel
        if kernel_size < 13:
            omega_c = random.uniform(math.pi / 3, math.pi)    
        else:
            omega_c = random.uniform(math.pi / 5, math.pi)   
        kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
    else:
        # other kernels
        kernel = random_mixed_kernels(
            kernel_list=['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso'],
            kernel_prob=[0.35, 0.35, 0.075, 0.075, 0.075, 0.075],
            kernel_size=kernel_size,
            sigma_x_range=[0.2, 3], # [0.2/255, 3/255],
            sigma_y_range=[0.2, 3], # [0.2/255, 3/255]
            betag_range=[0.5, 4], # beta of the generalized kernels
            betap_range=[1, 2], # beta of the plateau kernels
            noise_range=None)
        
    # pad kernel to match a final size of 21
    pad_size = (max_kernel_size - kernel_size) // 2
    kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

    # convert to tensor
    kernel = torch.tensor(kernel, dtype=x.dtype)
    
    # reshape kernel for convolution: (out_channels, in_channels, height, width)
    kernel = kernel.view(1, 1, *kernel.shape)  
    
    # replicate kernel through output channel dimension and send to device
    kernel = kernel.repeat(x.shape[1], 1, 1, 1).to(x.device)

    # apply kernel using convolution (assumes `x` has shape [batch, channels, height, width])
    x_filtered = F.conv2d(x, kernel, padding=kernel.shape[-1] // 2, groups=x.shape[1]).to(x.dtype)

    # normalize to range
    x_min = x_filtered.min()
    x_max = x_filtered.max()

    x_filtered = 2 * (x_filtered - x_min) / (x_max - x_min) - 1
    
    return x_filtered

def add_noise(
    x: torch.Tensor, 
    prob_gaussian: float = 0.5,
    gaussian_sigma_range: Tuple[float, float] = (1, 30), 
    poisson_scale: Tuple[float, float] = (0.05, 3),
    gray_prob: float = 0.4
) -> torch.Tensor:
    """
    Adds either Gaussian or Poisson noise to an input tensor. The image is assumed to be in the range 
    [-1, 1], and the noisy output is normalized back to this range.

    Args:
        x (torch.Tensor): input image tensor with shape [batch, channels, height, width] and values in the range [-1, 1].
        prob_gaussian (float, optional): probability of applying Gaussian noise instead of Poisson noise. Defaults to 0.5.
        gaussian_sigma_range (Tuple[float, float], optional): range for standard deviation of Gaussian noise.Defaults to (1, 30).
        poisson_scale (Tuple[float, float], optional): Range for scaling factor of Poisson noise. Defaults to (0.05, 3).
        gray_prob (float, optional): Probability of applying grayscale noise instead of colored noise. Defaults to 0.4.

    Returns:
        torch.Tensor: Noisy image tensor, normalized back to the range [-1, 1].
    """
        
    # sample noise
    if random.random() < prob_gaussian:
        # add gaussian noise with random std
        noise = random_generate_gaussian_noise_pt((x+1)/2, sigma_range=gaussian_sigma_range, gray_prob=gray_prob)
    else:        
        # add poisson noise with random scale
        noise = random_generate_poisson_noise_pt((x+1)/2, scale_range=poisson_scale, gray_prob=gray_prob)
        
    # get back to [-1, 1]
    noise = (noise * 2) - 1
    noise = noise.to(x.device)
    
    # add noise
    x_noisy = x + noise
    
    # normalize to range
    x_min = x_noisy.min()
    x_max = x_noisy.max()

    x_noisy = 2 * (x_noisy - x_min) / (x_max - x_min) - 1
        
    return x_noisy

def add_jpg_compression(img: np.ndarray, quality: int):
    """
    Applies JPEG compression to an image and returns the decompressed result.

    This function simulates the effect of JPEG compression by encoding the 
    input image using OpenCV's JPEG encoder with a specified quality level 
    and then decoding it back. The image is assumed to have pixel values 
    normalized in the range [-1, 1] and is returned in the same format.

    Args:
        img (np.ndarray): Input image with shape [channels, height, width] and with pixel values in the range [-1, 1].
        quality (int): JPEG compression quality (1 to 100, higher means better quality).

    Raises:
        ValueError: If the JPEG encoding process fails.

    Returns:
        np.ndarray: Compressed and decompressed image in the same format as input (C, H, W), 
                    with pixel values normalized in the range [-1, 1].
    """
    
    img = img.transpose(1, 2, 0)  # convert (C, H, W) → (H, W, C)

    # convert to [0, 255]
    img = (img * 127.5) + 127.5
    
    # encode with the quality parameter
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, encimg = cv2.imencode('.jpg', img, encode_param)
    
    # check if encoding was successful
    if not success or encimg is None or len(encimg) == 0:
        raise ValueError("Encoding failed: The encoded image buffer is empty.")
    
    # decode back and normalize to [-1, 1]
    img = np.float32(cv2.imdecode(encimg, 1))
    img = img / 127.5 - 1
    
    # convert back (H, W, C) → (C, H, W)
    img = img.transpose(2, 0, 1)
        
    return img

def jpeg_compression(
    x: torch.Tensor, 
    quality_range: Tuple[int, int] = (30, 95)
    ) -> torch.Tensor:
    """
    Apply jpeg compression to a batch of images, with random quality. Different qualities are applied to each image of the batch.

    Args:
        x (torch.Tensor): input image tensor with shape [batch, channels, height, width]
        quality_range (Tuple[int, int], optional): range from which the random quality is sampled. Defaults to (30, 95).

    Returns:
        torch.Tensor: images are after compression
    """
        
    x_comp = []
    # iterate across batch
    # TODO: parallelize through the batch dimension for improved efficiency
    for i, x_i in enumerate(x):
        # sample quality
        quality = random.randint(quality_range[0], quality_range[1])
            
        # compress image
        _x = add_jpg_compression(x_i.cpu().numpy(), quality)
        _x = torch.from_numpy(_x).to(x.device)
        
        x_comp.append(_x)
    
    x_comp = torch.stack(x_comp)

    return x_comp

def perturbate_and_resize_image(
    x: torch.Tensor, 
    low_res_size: int, 
    pblur: float = 1.0, 
    pnoise: float = 1.0, 
    fjpeg: float = 1.0)-> torch.Tensor:
    """
    Apply three perturbations (blur, noise, and jpeg compression) to the image, and then resize.
    Resize strategy is randomly chosen between 'bilinear', 'bicubic', 'area' with equal probability.
    This follows the first order pipeline proposed in https://arxiv.org/abs/2107.10833 (see Figure 2).

    Args:
        x (torch.Tensor): input image tensor with shape [batch, channels, height, width]
        low_res_size (int): new size of the images
        pblur (float, optional): probability of applying blur. Defaults to 1.0.
        pnoise (float, optional): probability of applying additive (Gaussian/Poisson) noise. Defaults to 1.0.
        fjpeg (float, optional): probability of applying jpeg compression. Defaults to 1.0.

    Returns:
        torch.Tensor: perturbated and resized images
    """
    
    # blur
    if random.random() < pblur:
        x = blur_image(x)    
        
    # resize images
    resize_modes = ["bilinear", "bicubic", "area"]
    x = resize_ims(x, low_res_size, mode=np.random.choice(resize_modes))

    # additive noise
    if random.random() < pnoise:
        x = add_noise(x)
        
    # jpeg compression
    if random.random() < fjpeg:
        x = jpeg_compression(x)
    
    return x