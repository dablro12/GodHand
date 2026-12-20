

# 0. python 3.7
conda create -n codetr python==3.7 -y
/opt/conda/bin/conda init bash
exec bash
conda activate codetr

# 2. pytorch
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch -y

# 3. mmcv-full
mkdir -p settings && cd settings
wget https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/mmcv_full-1.7.0-cp37-cp37m-manylinux1_x86_64.whl --no-check-certificate
pip install mmcv_full-1.7.0-cp37-cp37m-manylinux1_x86_64.whl
cd ..

# 5. Others
pip install -e .