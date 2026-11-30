#!/bin/bash
# start.sh — Build (if needed) and start the DroneDetect container
set -e
IMAGE=dronedetect:latest
CONTAINER=dronedetect

# Build if image doesn't exist
if ! docker image inspect $IMAGE > /dev/null 2>&1; then
    echo "Building $IMAGE..."
    docker build -t $IMAGE -f Dockerfile .
fi

# Remove old container if exists
docker rm -f $CONTAINER 2>/dev/null || true

# Start
docker run -d \
    --name $CONTAINER \
    --device /dev/bus/usb \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/signal_log.csv:/app/signal_log.csv \
    -v $(pwd)/tracks.csv:/app/tracks.csv \
    -v $(pwd)/intercede_log.txt:/app/intercede_log.txt \
    -p 8600:8501 \
    $IMAGE

echo "Started. Logs: docker logs -f $CONTAINER"
echo "Stop:   ./stop.sh"
