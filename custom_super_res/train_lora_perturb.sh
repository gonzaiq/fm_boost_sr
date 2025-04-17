#!/bin/bash

export PYTHONPATH=$(dirname $(pwd)):$PYTHONPATH:$(pwd):/teamspace/studios/this_studio/jasper-research-rs-technical-challenge/fm_boost
echo $PYTHONPATH
python3 src/train.py --config configs/unet-base_psu_custom_lora_perturb.yaml --name gonzalo-quintana --use_wandb --project_name "lora_ft_perturb" --name "bs_16_ups_512"