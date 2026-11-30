# Data

Raw measurements behind the book's charts. Every file was produced by running the named notebook
or script; nothing here is typed in by hand.

| File | Produced by | Machine |
| --- | --- | --- |
| `lab-0-1/apple-m1.csv` | `notebooks/lab-0-1-setup.ipynb`, executed headless 2026-11-30 | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu + mps). The `machine` column was relabelled from `arm` (what `platform.processor()` returns) to a readable name. |
| `lab-0-1/rtx3060-vm.csv` | same notebook, 2026-11-30 | `ai` VM: NVIDIA GeForce RTX 3060 12 GB (driver 580.178.04), 10 vCPU, Python 3.12.3, PyTorch 2.15.0+cu132 |
| `lab-1-1/loss-curves.csv` | `train()` from `notebooks/src/lab-1-1-neuron.py` (start `(0,0,0)`, 3000 steps, lr 0.05 / 0.1 / 0.7), every step to 50 then every 25th | any machine (pure Python, deterministic) |
| `lab-1-2-backprop/step-time.csv` | `notebooks/lab-1-2-backprop.ipynb` (`run_benchmark()`, 64 examples, `n = 2, 8, 32, 128, 512`, numerical floats vs `Value` backprop), executed headless 2026-11-30 | Apple M1 laptop, macOS arm64, Python 3.12.10, matplotlib 3.11.2 |
| `lab-1-3-layers/hidden-size.csv` | `notebooks/lab-1-3-layers.ipynb`, executed headless 2026-11-30 (400-point interleaved spirals, `seed=42`, trained with `seed=5`, Adam `lr=0.03`, 2000 steps, hidden sizes 1/2/4/8/32) | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu) |
| `lab-1-3-layers/device-speed.csv` | `notebooks/lab-1-3-layers.ipynb`, executed headless 2026-11-30 (median of 30 training steps after 5 warm-up steps: `2→2→1` batch 8 and `512→2048→512` batch 256, SGD) | Apple M1 laptop, macOS arm64, Python 3.12.10, PyTorch 2.15.0 (cpu + mps) |
| `lab-1-3-layers/device-speed-rtx3060.csv` | same notebook, 2026-11-30 | `ai` VM, RTX 3060, Python 3.12.3, PyTorch 2.15.0+cu132 |
