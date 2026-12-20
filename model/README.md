컨테이너 이미지와 별도로 Grand Challenge(Your algorithm > Models)에서 모델을 tarball(.tar.gz) 형태로 업로드할 수 있습니다. 또는 `resources/`에 추가하여 컨테이너 이미지 빌드에 포함시킬 수도 있습니다.

tarball은 전체 컨테이너 이미지보다 업데이트하기 쉽습니다.

제공된 경우, tarball은 런타임 시 `/opt/ml/model/`에 압축 해제됩니다.

a_tarball_subdirectory/
├── codetr.pth
├── sam2
│   └── sam2.1_hiera_tiny.pt
├── some_tarball_resource.txt
├── ssddet.pth
└── yolov11s_glove_color_cls.pt