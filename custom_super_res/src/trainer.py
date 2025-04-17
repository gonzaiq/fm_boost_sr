import torch
import torch.nn as nn
from peft import LoraModel, LoraConfig
from fm_boost.fmboost.trainer import TrainerFMBoost, hres_lres_pred_grid
from fmboost.helpers import exists
from fmboost.ema import EMA
import torch
from img_degradations import perturbate_and_resize_image
from typing import Dict, Tuple, Optional

class CustomTrainerFMBoost(TrainerFMBoost):
    """
    A custom trainer class that extends the functionality of the TrainerFMBoost class, 
    adding support for LoRA (Low-Rank Adaptation) and adds perturbations to low-resolution images
    (blur, resize, noise, JPEG compression) during training.

    Args:
        use_lora (bool, optional): flag to enable LoRA. Default is False.
        lora_rank (int, optional): rank of LoRA. Default is 4.
        lora_alpha (int, optional): LoRA scaling factor. Default is 16.
        lora_dropout (float, optional): dropout rate for LoRA. Default is 0.1.
        pblur (float, optional): probability of applying blur during augmentation. Should be between 0 and 1. Default is 1.0.
        pnoise (float, optional): probability of adding noise during augmentation. Should be between 0 and 1. Default is 1.0.
        fjpeg (float, optional): probability of applying JPEG compression during augmentation. Should be between 0 and 1. Default is 1.0.
        **kwargs: Additional keyword arguments passed to the parent `TrainerFMBoost` class, such as model configurations 
                  and training hyperparameters.

    Raises:
        AssertionError: If `pblur`, `pnoise`, or `fjpeg` values are not between 0 and 1.

    Additional attributes:
        pblur (float): Probability of applying blur.
        pnoise (float): Probability of adding noise.
        fjpeg (float): Probability of applying JPEG compression.
        use_lora (bool): Flag indicating whether LoRA is enabled.
        lora_model (LoraModel, optional): LoRA-adapted model, used if `use_lora` is True.
        vis_test_samples (optional): placeholder for storing visualization samples during testing (default is None).
    """
    def __init__(
        self, 
        use_lora: bool = False, 
        lora_rank: int = 4, 
        lora_alpha: int = 16, 
        lora_dropout: float = 0.1, 
        pblur: float = 1.0,
        pnoise: float = 1.0,
        fjpeg: float = 1.0,
        **kwargs):

        super().__init__(**kwargs)
        
        assert 0 <= pblur <= 1, "Blur probability should be between 0 and 1"
        assert 0 <= pnoise <= 1, "Noise probability should be between 0 and 1"
        assert 0 <= fjpeg <= 1, "Jpeg compression probability should be between 0 and 1"
        
        self.pblur = pblur
        self.pnoise = pnoise
        self.fjpeg = fjpeg

        self.use_lora = use_lora
        if self.use_lora:
            
            target_modules = []
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv3d) or isinstance(module, nn.Linear) or isinstance(module, nn.Embedding) or isinstance(module, nn.Linear):
                    target_modules.append(name)
        
            config = LoraConfig(
                r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM"
            )
            
            self.lora_model = LoraModel(self.model, config, adapter_name="default")
            
            self.ema_model = EMA(
                self.lora_model,
                beta=kwargs["ema_rate"],
                update_after_step=kwargs["ema_update_after_step"],
                update_every=kwargs["ema_update_every"],
                power=3 / 4.0,  # recommended for trainings < 1M steps
                include_online_model=False,  # we have the online model stored here
            )
            
        self.vis_test_samples = None


    def forward(self, x_target: torch.Tensor, x_source: torch.Tensor, **kwargs):
        """
        Performs a forward pass through the model to compute the training losses between
        the target and source images.

        Args:
            x_target (torch.Tensor): The target tensor (high-resolution latent codes or images).
            x_source (torch.Tensor): The source tensor (low-resolution latent codes or images).
            **kwargs: Additional keyword arguments passed to the model's loss computation function.

        Returns:
            torch.Tensor: The computed loss for the given forward pass.
        """
        if self.use_lora:
            _base_model = self.lora_model
        else:
            _base_model = self.model
        return _base_model.training_losses(x1=x_target, x0=x_source, **kwargs)
    
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:

        """
        Performs a single training step: extracts high-resolution and low-resolution images,
        computes the context and conditioning information, calculates the loss, logs metrics,
        and handles various training-related actions such as updating the EMA model and learning rate.

        Args:
            batch (Dict[str, torch.Tensor]): The input batch containing image tensors and possibly latent codes.
                - Expected keys:
                    - 'image': High-resolution images.
                    - 'latent': High-resolution latent codes (optional).
                    - 'latent_lowres': Low-resolution latent codes (optional).
            batch_idx (int): The index of the current batch in the training loop.

        Returns:
            torch.Tensor: The computed loss for this training step.
        """

        hres_ims, hres_z, lres_ims, lres_z = self.extract_from_batch(batch)

        """ context & conditioning information """
        x_source, context, context_ca = self.get_source_and_context(
            lres_z=lres_z,
            z_size=hres_z.shape[-1],
            lres_ims=lres_ims,
            im_size=hres_ims.shape[-1],
        )

        """ loss """
        loss = self.forward(
            x_target=hres_z, x_source=x_source, context=context, context_ca=context_ca
        )
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            batch_size=x_source.shape[0],
        )

        """ misc """
        if self.use_lora:
            _base_model = self.lora_model
        else:
            _base_model = self.model
        self.ema_model.update()
        if exists(self.lr_scheduler_cfg):
            self.lr_schedulers().step()
        if self.stop_training:
            self.stop_training_method()
        if self.log_grad_norm:
            grad_norm = get_grad_norm(_base_model)
            self.log("train/grad_norm", grad_norm, on_step=True, on_epoch=False)

        return loss

    def predict_high_res_z(
        self,
        lres_z: torch.Tensor,
        z_hr_size: int,
        lres_ims: Optional[torch.Tensor] = None,
        im_size: Optional[int] = None,
        sample_kwargs = None
    ) -> torch.Tensor:
        """
        Decodes low-resolution latent codes into high-resolution latent codes using flow matching.
        This process involves up-sampling from the low-resolution latent space to a higher-resolution latent space.

        Args:
            lres_z (torch.Tensor): low-resolution latent codes representing the input data in the low-resolution space.
            z_hr_size (int): size of the high-resolution latent code that will be generated.
            lres_ims (torch.Tensor, optional): low-resolution images, used to compute additional context if provided.
            im_size (int, optional): size of the image, used in conjunction with `lres_ims` for generating context.
            sample_kwargs (dict, optional): additional arguments for the sampling process

        Returns:
            torch.Tensor: The high-resolution latent codes generated from the low-resolution latent codes.
        """
        z, context, context_ca = self.get_source_and_context(
            lres_z, z_hr_size, lres_ims=lres_ims, im_size=im_size
        )

        # up-sample with flow matching
        if not exists(sample_kwargs):
            # default during training
            sample_kwargs = dict(num_steps=40, method="rk4")
        
        # use LoRa wrapper or model
        if self.use_lora:
            _base_model = self.lora_model
        else:
            _base_model = self.model

        fn = (
            self.ema_model.model.generate
            if self.use_ema_for_sampling
            else _base_model.generate
        )
        hr_pred_z = fn(
            x=z, context=context, context_ca=context_ca, sample_kwargs=sample_kwargs
        )

        return hr_pred_z
    
    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):

        """
        Performs a single step of testing, processing a batch of images and computing the predicted high-resolution 
        images. Tracks metrics, stores samples for visualization, and stops training if specified.

        Args:
            batch (Dict[str, torch.Tensor]): A dictionary containing the batch data. Expected keys:
                                            - "image": High-resolution images.
                                            - "latent": Pre-computed latent codes for high-resolution images.
                                            - "latent_lowres": Pre-computed latent codes for low-resolution images.
            batch_idx (int): The index of the current batch.

        Returns:
            None

        Notes:
            - The function uses `extract_from_batch` to extract high-res and low-res images and their latent codes.
            - The predicted high-resolution images are computed using `predict_high_res_img`.
            - If a `metric_tracker` is provided, the function tracks metrics by comparing predicted high-res images with the ground truth.
            - Stores a sample of high-res, low-res, and predicted images for visualization during the testing phase.
            - If `stop_training` flag is set, the training process is halted.
        """
        
        hr_ims, hr_z, lr_ims, lr_z = self.extract_from_batch(batch)
        hr_pred = self.predict_high_res_img(
            lres_z=lr_z,
            z_hr_size=hr_z.shape[-1],
            lres_ims=lr_ims,
            im_size=hr_ims.shape[-1],
        )

        # track metrics
        if exists(self.metric_tracker):
            self.metric_tracker(hr_ims, hr_pred)

        if self.stop_training:
            self.stop_training_method()

        # store samples for visualization
        if self.vis_test_samples is None:
            self.vis_test_samples = {"hr": hr_ims, "lr": lr_ims, "pred": hr_pred}
        elif self.vis_test_samples["hr"].shape[0] < self.n_images_to_vis:
            self.vis_test_samples["hr"] = torch.cat([self.vis_test_samples["hr"], hr_ims], dim=0)
            self.vis_test_samples["lr"] = torch.cat([self.vis_test_samples["lr"], lr_ims], dim=0)
            self.vis_test_samples["pred"] = torch.cat(
                [self.vis_test_samples["pred"], hr_pred], dim=0
            )

    def on_test_epoch_end(self):
        """
        Executes at the end of each testing epoch. Logs and visualizes images (high-res, low-res, and predicted) 
        and computes aggregated metrics. Logs low-res images, high-res images, and up-sampled images.
        Last vis_test_samples are kept for retrieval
        """
        out_img = hres_lres_pred_grid(
            self.vis_test_samples["hr"], self.vis_test_samples["lr"], self.vis_test_samples["pred"]
        )
        self.log_image(out_img, "test")

        # compute metrics
        if exists(self.metric_tracker):
            metrics = self.metric_tracker.aggregate()
            for k, v in metrics.items():
                self.log(f"test/{k}", v, sync_dist=True)
            self.metric_tracker.reset()

        torch.cuda.empty_cache()

    def get_last_predicted_test_images(self) -> torch.Tensor:
        """
        Retrieves the most recent set of predicted test images, including high-resolution (hr), 
        low-resolution (lr), and predicted images, and returns them as a combined grid.

        Returns:
            torch.Tensor: A tensor representing a grid of images combining high-resolution, 
                        low-resolution, and predicted images for the last test batch.
        """
        out_img = hres_lres_pred_grid(
            self.vis_test_samples["hr"], self.vis_test_samples["lr"], self.vis_test_samples["pred"]
        )
        
        return out_img

    def extract_from_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extracts high-resolution and low-resolution images and their corresponding latent codes 
        from a batch of data. If pre-computed latent codes are available in the batch, they are 
        used; otherwise, the function encodes the images into latent space.
        The high-resolution image is perturbated (blur, noise addition, jpeg compression) and resized.

        Args:
            batch (Dict[str, torch.Tensor]): A dictionary containing the batch data, 
                                            which can include images and optionally pre-computed latent codes.
                                            Expected keys are:
                                            - "image": High-resolution image tensor.
                                            - "latent": (optional) Pre-computed latent code for high-resolution image.
                                            - "latent_lowres": (optional) Pre-computed latent code for low-resolution image.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - hres_ims (torch.Tensor): High-resolution images (after converting to float).
                - hres_z (torch.Tensor): High-resolution latent codes (scaled if pre-computed).
                - lres_ims (torch.Tensor): Low-resolution images (after perturbation and resizing).
                - lres_z (torch.Tensor): Low-resolution latent codes (scaled if pre-computed).

        Notes:
            - If `latent` is provided in the batch, it is scaled by a factor (`self.scale_factor`) before returning.
            - If `latent_lowres` is provided, the same scaling is applied to the low-res latent codes.
            - If no latent codes are provided, the function computes the latent codes by encoding the images using `encode_first_stage`.
            - Low-resolution images are generated by perturbing and resizing high-resolution images using `perturbate_and_resize_image` with optional augmentation factors (`pblur`, `pnoise`, `fjpeg`).
        """
        hres_ims = batch["image"]

        # check if we have a pre-computed latent code for the high-res image
        if "latent" in batch:
            hres_z = batch["latent"]
            hres_z = hres_z * self.scale_factor
        else:
            hres_z = self.encode_first_stage(hres_ims)

        lres_ims = perturbate_and_resize_image(
            hres_ims, 
            self.low_res_size,
            pblur=self.pblur,
            pnoise=self.pnoise,
            fjpeg=self.fjpeg
            )

        # check if we have a pre-computed latent code for the low-res image
        if "latent_lowres" in batch:
            lres_z = batch["latent_lowres"]
            lres_z = lres_z * self.scale_factor
        else:
            # encode to latent space (if no first stage, this is identity)
            lres_z = self.encode_first_stage(lres_ims)

        return hres_ims.float(), hres_z.float(), lres_ims.float(), lres_z.float()