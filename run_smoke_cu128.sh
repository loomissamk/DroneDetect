#!/bin/bash
docker run --rm --gpus device=1 remote-python-compute:cu128 python /work/smoke_v4.py
