#!/bin/bash
source ~/.bashrc
conda activate multihome
nohup python GAN_attempt_1.py 0 > GAN_attempt_1_log_1.log 2>&1 &
# nohup python -u GAN_attempt_1.py 0 > GAN_attempt_1_log.log 2>&1 &