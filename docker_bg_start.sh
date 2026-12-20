# docker run -d --gpus '"device=0"' --shm-size=512g --name godhand_uv \
#     -v ./resources:/opt/app/resources \
#     -v ./inference.py:/opt/app/inference.py \
#     -v ./test/input:/input \
#     -v ./test/output:/output \
#     -v ./model:/opt/ml/model \
#     godhand_base_image:latest \
#     tail -f /dev/null


docker run -d --gpus '"device=0"' --shm-size=512g --name godhand_miniconda \
    -v ./model:/opt/ml/model \
    godhand:base \
    tail -f /dev/null

