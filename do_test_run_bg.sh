#!/usr/bin/env bash

# 첫 번째 오류에서 스크립트 중단
set -e

# 현재 스크립트가 있는 디렉토리 경로를 가져옴
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# 도커 이미지 태그 설정
DOCKER_IMAGE_TAG="godhand_final_self_distillation"

# 임시 도커 볼륨 이름 설정
DOCKER_NOOP_VOLUME="${DOCKER_IMAGE_TAG}-volume"

# 입력 및 출력 디렉토리 경로 설정
INPUT_DIR="${SCRIPT_DIR}/test/input"
OUTPUT_DIR="${SCRIPT_DIR}/test/output"

echo "=+= Using existing container (skip rebuild)"
# 빌드 스크립트 실행 생략 (주석 처리됨)
# source "${SCRIPT_DIR}/do_build.sh"

# 종료 시 정리 작업을 수행하는 함수
cleanup() {
    echo "=+= Cleaning permissions ..."
    # 출력 파일들의 권한을 올바르게 설정
    # 호스트 사용자가 이 파일들에 접근하고 처리할 수 있도록 함
    docker run --rm \
      --platform=linux/amd64 \
      --quiet \
      --volume "$OUTPUT_DIR":/output \
      --entrypoint /bin/sh \
      $DOCKER_IMAGE_TAG \
      -c "chmod -R -f o+rwX /output/* || true"

    # 볼륨이 제거되도록 함
    docker volume rm "$DOCKER_NOOP_VOLUME" > /dev/null
}

# 도커 사용자가 읽을 수 있도록 입력 디렉토리 권한 설정
chmod -R -f o+rX "$INPUT_DIR" || true
# 참고: 모델 디렉토리 권한은 도커 볼륨 마운트로 처리됨


# 출력 디렉토리가 존재하는지 확인
if [ -d "${OUTPUT_DIR}/interf0" ]; then
  # 도커 사용자가 쓸 수 있도록 권한 설정
  chmod -f o+rwX "${OUTPUT_DIR}/interf0" || true

  echo "=+= Cleaning up any earlier output"
  # 소유권 문제를 피하기 위해 컨테이너 자체를 사용하여 이전 출력 정리
  docker run --rm \
      --platform=linux/amd64 \
      --quiet \
      --volume "${OUTPUT_DIR}/interf0":/output \
      --entrypoint /bin/sh \
      $DOCKER_IMAGE_TAG \
      -c "rm -rf /output/* || true"
else
  # 출력 디렉토리가 없으면 생성하고 권한 설정
  mkdir -p -m o+rwX "${OUTPUT_DIR}/interf0"
fi


# 임시 도커 볼륨 생성
docker volume create "$DOCKER_NOOP_VOLUME" > /dev/null

# 스크립트 종료 시 cleanup 함수 실행하도록 트랩 설정
trap cleanup EXIT

# 도커 컨테이너에서 추론을 실행하는 함수
run_docker_forward_pass() {
    local interface_dir="$1"

    echo "=+= Doing a forward pass on ${interface_dir}"

    ## 여기서 전달되는 추가 인수들에 대한 설명:
    # '--network none'
    #    인터넷 연결이 없음을 의미
    # 'gpus all'
    #    존재하는 모든 GPU에 대한 접근을 활성화
    # '--volume <NAME>:/tmp'
    #   Grand Challenge에서 이 디렉토리를 영구 파일 저장용으로 사용할 수 없기 때문에 추가됨
    # '-volume ../model:/opt/ml/model/":ro'
    #   (선택적) 타르볼 업로드에 로컬로 접근하기 위해 추가됨
    docker run --rm \
        --platform=linux/amd64 \
        --network none \
        --gpus all \
        --volume "${INPUT_DIR}/${interface_dir}":/input:ro \
        --volume "${OUTPUT_DIR}/${interface_dir}":/output \
        --volume "$DOCKER_NOOP_VOLUME":/tmp \
        --volume "${SCRIPT_DIR}/model":/opt/ml/model:ro \
        "$DOCKER_IMAGE_TAG"

  echo "=+= Wrote results to ${OUTPUT_DIR}/${interface_dir}"
}

# interf0 인터페이스에 대해 추론 실행
run_docker_forward_pass "interf0"


echo "=+= Save this image for uploading via ./do_save.sh"