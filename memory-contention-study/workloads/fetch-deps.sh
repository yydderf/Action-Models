#!/usr/bin/env bash
# Unpack build-time headers without installing anything: NvBufSurfTransform (VIC) from
# nvidia-l4t-jetson-multimedia-api, and TensorRT from libnvinfer-headers-dev, pinned to the
# board's L4T (39.2.1) and the container's TensorRT (10.16). Also fetches the KITTI drive.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .deps/debs
( cd .deps/debs
  apt-get download nvidia-l4t-jetson-multimedia-api=39.2.1-20260806224157 libnvinfer-headers-dev=10.16.2.10-1+cuda13.2
  for d in *.deb; do dpkg-deb -x "$d" ../root; done )
if [ ! -d .deps/kitti ]; then
  curl -fL -o .deps/kitti_0005.zip \
    https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0005/2011_09_26_drive_0005_sync.zip
  unzip -q -o .deps/kitti_0005.zip '*/velodyne_points/*' -d .deps/kitti
fi
