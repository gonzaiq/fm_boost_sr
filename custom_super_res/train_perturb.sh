#!/bin/bash

export PYTHONPATH=$(dirname $(pwd)):$PYTHONPATH:$(pwd):/teamspace/studios/this_studio/jasper-research-rs-technical-challenge/fm_boost
echo $PYTHONPATH
python3 src/train.py --config configs/unet-base_psu_custom_perturb.yaml --name gonzalo-quintana --use_wandb --project_name "full_ft_perturb_bs_32" --name "full_ft_bs_32_ups_512" --load_weights "logs/full_ft_bs_16_ups_512_2025-02-09-04-33-14/checkpoints/best_model-step008714.ckpt"