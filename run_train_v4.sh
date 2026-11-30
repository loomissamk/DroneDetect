#!/bin/bash
cd /home/bat/DroneDetect-work
export CUDA_VISIBLE_DEVICES=1
docker run -d --name train_v4 --gpus device=1 -v /home/bat/DroneDetect-work:/work \
  -e CUDA_VISIBLE_DEVICES=0 remote-python-compute:cu128 python -u /work/train_v4.py
echo "container started"
