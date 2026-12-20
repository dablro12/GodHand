# FROM godhand:250916
FROM --platform=linux/amd64 godhand_miniconda_settings
# pytorch를 로드하고 GPU를 사용하는 방법을 보여주기 위해 '큰' 베이스 컨테이너를 사용합니다 (GPU가 활성화된 경우)

# Python 출력이 stdout/stderr로 버퍼링되지 않도록 보장: 종료 시 정보 누락 방지
ENV PYTHONUNBUFFERED=1

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

COPY --chown=user:user requirements.txt /opt/app/
COPY --chown=user:user resources /opt/app/resources

# root 사용자로 전환
USER root
# apt로 opencv 종속성 설치
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* 
# user에게 Python 실행 파일 권한 부여
RUN chown user:user /root/.local/bin/python3.8 || true
RUN chown user:user /usr/local/bin/python || true
# 필요한 경우 비루트 사용자로 다시 전환an
USER user
# requirements.txt에 Python 종속성을 추가할 수 있음
RUN python -m pip install \
    --user \
    --no-cache-dir \
    --no-color \
    --requirement /opt/app/requirements.txt

COPY --chown=user:user inference.py /opt/app/

# Add unique build identifier to change SHA hash
ARG BUILD_ID
RUN echo "Build ID: $BUILD_ID" > /opt/app/build_info.txt && \
    echo "Build timestamp: $(date)" >> /opt/app/build_info.txt && \
    echo "Random ID: $(openssl rand -hex 16)" >> /opt/app/build_info.txt

ENTRYPOINT ["python", "inference.py"]