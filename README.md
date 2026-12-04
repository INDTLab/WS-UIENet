# WS-UIENet: A Wavelet-Decoupled Semantics-Guided Underwater Image Enhancement Network

This repository contains the official implementation of the following paper:
> **WS-UIENet: A Wavelet-Decoupled Semantics-Guided Underwater Image Enhancement Network**<br>
> Shixuan Xu; Xinghui Dong<sup>*</sup><br>
> Intelligent Marine Technology and System, 2026<br>

# Usage

### Train:

Use this line to train the model

```
    CUDA_VISIBLE_DEVICES=0 python3 -m torch.distributed.launch --nproc_per_node=1 --master_port=29500 --use_env train.py --exp ./config/xxx.yml
```

### Test:

Use this line to predict results

```
    python3 predict.py --cuda_id 0 --exp ./config/xxx.yml
```

### Citation
If you find our repo useful for your research, please cite us:
```
@article{xu2026ws,
  title={WS-UIENet: a wavelet-decoupled semantics-guided underwater image enhancement network},
  author={Xu, Shixuan and Dong, Xinghui},
  journal={Intelligent Marine Technology and Systems},
  volume={4},
  number={1},
  pages={21},
  year={2026},
  publisher={Springer}
}
```
