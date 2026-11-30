#!/bin/bash
docker run --rm --gpus device=1 -v /home/bat/DroneDetect-work:/work dronedetect:latest python /work/smoke_v4.py
