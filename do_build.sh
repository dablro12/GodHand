#!/usr/bin/env bash

# Stop at first error
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# Get DOCKER_IMAGE_TAG from environment or generate one
if [ -z "$DOCKER_IMAGE_TAG" ]; then
    BUILD_ID=$(date +"%Y%m%d_%H%M%S")_$(openssl rand -hex 4)
    DOCKER_IMAGE_TAG="godhand_final_ver4_${BUILD_ID}"
    echo "Generated new build ID: $BUILD_ID"
else
    # Extract BUILD_ID from DOCKER_IMAGE_TAG
    BUILD_ID=$(echo "$DOCKER_IMAGE_TAG" | sed 's/.*_\([0-9_]*_[a-f0-9]*\)$/\1/')
    echo "Using provided build ID: $BUILD_ID"
fi

docker build \
  --platform=linux/amd64 \
  --build-arg BUILD_ID="$BUILD_ID" \
  --tag "$DOCKER_IMAGE_TAG"  \
  ${DOCKER_QUIET_BUILD:+--quiet} \
  "$SCRIPT_DIR" 2>&1