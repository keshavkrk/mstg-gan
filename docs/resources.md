# Authorized local model files

The installer makes up to five attempts on transient connection failures. It can resume a partial file during the same invocation if the server confirms the requested byte range. A server returning the full file causes a clean restart. After a process exit rerun the command. Completed files are checked and reused. A checksum failure requires investigation.

The owner authorized local download and verification. This repository distributes no weights. Before installing elsewhere, confirm the intended research use and the relevant institutional and upstream permissions. Code licenses do not automatically license trained weights or their training data.

Run `python -m mstg weights` for explicit installation and `python -m mstg check` on CUDA. On CPU use `python -m mstg check --config configs/integration.yaml`. The [installer](../mstg/resources.py) contains the exact source URLs and SHA-256 values measured during this local setup. These are reproducibility pins, not independent publisher signatures. It verifies both archives before extracting only the expected members. It refuses to overwrite conflicting files. Offline installation uses these exact filenames in weights/.

| File | Upstream and use |
|---|---|
| sphere20a_20171020.pth | [clcarwin SphereFace model](https://github.com/clcarwin/sphereface_pytorch) from model/sphere20a_20171020.7z. Sphere20a fc5 embeddings. BGR, 112×96, subtract 127.5 and divide by 128. No broad redistribution license verified |
| vgg19-dcbb9e9d.pth | [Torchvision VGG19 ImageNet V1](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.vgg19.html). RGB [0,1] with mean .485/.456/.406 and std .229/.224/.225. Preserve spatial resolution |
| 2DFAN4-cd938726ad.zip | [face-alignment v1.4.1](https://github.com/1adrianb/face-alignment/blob/v1.4.1/face_alignment/api.py) TorchScript. Leave zipped. RGB 256² [0,1], 68 heatmaps. [Code license](https://github.com/1adrianb/face-alignment/blob/master/LICENSE) |
| w600k_r50.onnx | [InsightFace buffalo_l](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) from the v0.7 release. Non-commercial research terms. RGB 112² normalized to [-1,1], ONNX Runtime CPU, paired evaluation only |
| alexnet-owt-7be5be79.pth | [Torchvision AlexNet](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.alexnet.html) trunk for [LPIPS](https://github.com/richzhang/PerceptualSimilarity). RGB [-1,1]. Calibration is bundled in lpips 0.1.4 under weights/v0.1/alex.pth and separately hashed |

Review [Torchvision weight usage guidance](https://docs.pytorch.org/vision/main/models.html) and the [LPIPS license](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE). LPIPS construction suppresses automatic network downloads. The adapter immediately loads every pretrained trunk slice strictly before computing distances. No training feature adapters are needed for generator inference. Run only trusted checkpoints and TorchScript files.
