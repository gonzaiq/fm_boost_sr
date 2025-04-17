import os
from PIL import Image
import torch
from typing import Dict, Optional
from torch.utils.data import Dataset
from torchvision import transforms
import random
from fm_boost.fmboost.kl_autoencoder import AutoencoderKL
from fmboost.helpers import resize_ims, instantiate_from_config
import os
import pandas as pd
from omegaconf import OmegaConf

class CustomDataset(Dataset):
    def __init__(self, image_dir: str, image_size: int = 512, subset_percentage: float = 1.0, image_names_fname: Optional[str] = None):
        """
        A custom dataset class for loading and transforming images. 
        Standard transformations are used: resize with bilinear interpolation, transform to tensor, and normalization
        
        Args:
            image_dir (str): path to the directory containing the images.
            image_size (int, optional): size to which images are resized. Default to 512.
            subset_percentage (float, optional): percentage of the dataset to be used. Default to 1.0 (100%).
            image_names_fname (Optional[str], optional): path to a CSV file containing the filenames of images in the dataset split (train, valid, test). If None, loads all images from `image_dir`.
        
        Attributes:
            image_dir (str): Stores the directory path of images.
            transform (torchvision.transforms.Compose): Transformations applied to images.
            image_paths (List[str]): List of image file paths.
        """
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),  # Upsample
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        
        if image_names_fname is not None:
            # if available, use csv with image filenames
            df = pd.read_csv(image_names_fname)
            self.image_paths = df.values.flatten().tolist()
            self.image_paths = [os.path.join(image_dir, fname) for fname in self.image_paths]
        else:
            # use all images in the image_dir
            self.image_paths = [os.path.join(image_dir, fname) for fname in os.listdir(image_dir) if fname.endswith('webp')]

        # downsample dataset
        if subset_percentage < 1.0:
            subset_size = int(len(self.image_paths) * subset_percentage)        
            self.image_paths = random.sample(self.image_paths, subset_size)

    def __len__(self) -> int:
        """Returns the number of images in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Loads and transforms an image.
        
        Args:
            idx (int): index of the image to retrieve.
        
        Returns:
            Dict[str, torch.Tensor]: a dictionary containing the transformed image tensor.
        """
        
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        return {"image": image}
    
class CustomDatasetPrecomputeLatent(Dataset):
    def __init__(self, 
                 image_dir: str, 
                 latent_high_res_dir: str, 
                 latent_low_res_dir: str, 
                 low_res_size: int, 
                 image_size: int = 512, 
                 subset_percentage: float = 1.0, 
                 autoencoder_cfg: Optional[OmegaConf] = None,
                 generate_latents: bool = True # wether to generate the latents or use already generated ones
                 ):
        """
    
        A custom dataset class for loading images and pre-computing their latent representations (both in high and low resolution)
        to speed up training. Latents are generated and stored during the initialization, and are directly accessed when calling 
        __getitem__. The generate_latents argument enables to re-compute the latent during init, or used pre-computed latents directly.
        Standard transformations are used: resize with bilinear interpolation, transform to tensor, and normalization
        
        Args:
            image_dir (str): path to the directory containing the images.
            latent_high_res_dir (str): directory to store high-resolution latent representations.
            latent_low_res_dir (str): directory to store low-resolution latent representations.
            low_res_size (int): size of the low-resolution images.
            image_size (int): size to which high-resolution images are resized. Defaults to 512.
            subset_percentage (float): percentage of the dataset to be used. Defaults to 1.0 (100%)
            autoencoder_cfg (Optional[OmegaConf]): Configuration for the autoencoder model. Defaults to None.
            generate_latents (bool): whether to generate latent representations during init or use precomputed ones. Defaults to True.

        Attributes:
            image_dir (str): stores the directory path of images.
            latent_high_res_dir (str): directory where to store the high-resolution latents
            latent_low_res_dir (str): directory where to store the low-resolution latents
            low_res_size (int): size of the low-resolution images.
            image_size (int): size to which high-resolution images are resized.
            transform (torchvision.transforms.Compose): transformations applied to images.
            autoencoder (fmboost.AutoencoderKL): autoencoder to get latents
            image_paths (List[str]): list of image file paths.
            lat_hr_paths (List[str]): list of high-resolution encoding paths
            lat_lr_paths (List[str]): list of low-resolution encoding paths
        """
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),  # Upsample
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        
        self.latent_high_res_dir = latent_high_res_dir
        self.latent_low_res_dir = latent_low_res_dir
        
        # make sure latent variables directories exist
        os.makedirs(latent_high_res_dir, exist_ok=True)
        os.makedirs(latent_low_res_dir, exist_ok=True)
        
        # image size
        self.image_size = image_size
        
        # low resolution encoding
        self.low_res_size = low_res_size
        
        # define and initialize autoencoder
        self.autoencoder = instantiate_from_config(autoencoder_cfg)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dataset using device: {self.device}")
        self.autoencoder = self.autoencoder#.to(self.device)

        
        # get a list of image file paths
        self.lat_hr_paths = []
        self.lat_lr_paths = []
        self.image_paths = []
        for fname in os.listdir(image_dir):
            if fname.endswith('webp'):
                
                #save paths
                low_res_lat_pth = os.path.join(self.latent_low_res_dir, fname.rstrip("webp")+".pt")
                high_res_lat_pth = os.path.join(self.latent_high_res_dir, fname.rstrip("webp")+".pt")
                img_pth = os.path.join(image_dir, fname)
                
                if generate_latents:
                
                    # load the image and apply transforms
                    image = Image.open(img_pth).convert('RGB')
                    hr_img_tensor = self.transform(image)#.to(self.device)
                    hr_img_tensor = hr_img_tensor.unsqueeze(0)  # Shape becomes (1, C, H, W)

                    # Encode and save hr latent
                    latent_hr = self.encode(hr_img_tensor)
                    torch.save(latent_hr, high_res_lat_pth)
                
                    # Encode and save lr latent 
                    lr_img_tensor = resize_ims(hr_img_tensor, self.low_res_size, mode="bilinear")
                    lr_img_tensor =lr_img_tensor#.to(self.device)
                    latent_lr = self.encode(lr_img_tensor)
                    torch.save(latent_lr, low_res_lat_pth)
                
                # Save paths
                self.lat_hr_paths.append(high_res_lat_pth)
                self.lat_lr_paths.append(low_res_lat_pth)
                self.image_paths.append(img_pth)                

        if subset_percentage < 1.0:
            # Calculate the subset size based on the percentage
            subset_size = int(len(self.image_paths) * subset_percentage)
            
            # Generate a list of indices for the paths
            indices = list(range(len(self.image_paths)))

            # Shuffle the indices
            random.shuffle(indices)

            # Select the subset of indices
            indices = indices[:subset_size]

            # Use the sampled indices to get the corresponding paths
            self.image_paths = [self.image_paths[i] for i in indices]
            self.lat_hr_paths = [self.lat_hr_paths[i] for i in indices]
            self.lat_lr_paths = [self.lat_lr_paths[i] for i in indices]
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encodes an input tensor using the autoencoder.
        
        Args:
            x (torch.Tensor): input image tensor.
        
        Returns:
            torch.Tensor: encoded latent representation.
        """
        x = self.autoencoder.encode(x)
        if not isinstance(x, torch.Tensor):  # hack for posterior of original VAE
            x = x.mode()
        return x

    def __len__(self) -> int:
        """Returns the number of images in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Retrieves an image and its corresponding latent representations.
        
        Args:
            idx (int): index of the image.
        
        Returns:
            Dict[str, torch.Tensor]: a dictionary containing the transformed image tensor.
        """
        img_path = self.image_paths[idx]
        hr_lat_path = self.lat_hr_paths[idx]
        lr_lat_path = self.lat_lr_paths[idx]
        
        # Load the image
        image = Image.open(img_path).convert('RGB')

        # Apply the transformations        
        image = self.transform(image)
        
        # load the latens
        lat_hr = torch.load(hr_lat_path)
        lat_lr = torch.load(lr_lat_path)
        
        return {"image": image, "latent": lat_hr, "latent_lowres": lat_lr}

