# OceanXL

Large-scale underwater 3D Gaussian Splatting via block partitioning and adaptive pruning.

## Installation

Requires a CUDA GPU, conda, and a CUDA toolkit matching your PyTorch build.

```bash
conda create -n oceanxl python=3.11
conda activate oceanxl
pip install torch torchvision
pip install plyfile tqdm opencv-python matplotlib scipy joblib easydict pytorch_msssim pyyaml
pip install ./submodules/diff-gaussian-rasterization
pip install ./submodules/diff-gaussian-rasterization_DoG
pip install ./submodules/simple-knn
pip install ./submodules/fused-ssim
```

## Data

Each scene is a COLMAP reconstruction with a train and a val split:

```
<datasets_root>/
└── KWAJ/
    ├── train/
    │   ├── images/
    │   └── sparse/0/   cameras.bin  images.bin  points3D.bin
    └── val/
        ├── images/
        └── sparse/0/
```

## Configuration

Edit `configs/scenes.yaml`:

- `datasets_root`: folder that contains the scenes
- `output_root`: where results are written
- `scenes`: per-scene `train_dir`, `val_dir` and partition settings

## Usage

Run the full pipeline (partition, export, train, fuse, eval) for one scene:

```bash
python run.py KWAJ
```

Run only some steps:

```bash
python run.py KWAJ --steps train fuse eval
```

Train only some blocks:

```bash
python run.py KWAJ --blocks 0 2
```

Run every scene in `configs/scenes.yaml`:

```bash
python run.py all
```

Reuse an earlier partition:

```bash
python run.py KWAJ --reuse_partition <earlier_output>/KWAJ
```

Save val renders during evaluation:

```bash
python run.py KWAJ --steps eval --save_renders
```

For scenes with `partition_mode: "2d"`, a window opens during partitioning: click a polygon around the region of interest, press Enter, then close the window.

## Output

```
<output_root>/KWAJ/
├── blocks_info.json
├── block_colmap/block_i/
├── block_gs/block_i/
├── point_cloud_merged.ply
└── eval_val/results.json   PSNR, SSIM, LPIPS
```
