#!/bin/bash
# stop.sh — Stop and remove the DroneDetect container
docker rm -f dronedetect 2>/dev/null && echo "Stopped." || echo "Not running."
