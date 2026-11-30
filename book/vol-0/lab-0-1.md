# Lab 0.1 · Your Lab, and Why Language Models Need GPUs

**Goal:** get a working PyTorch notebook, find out which processors it can use, and measure the operation language models spend most of their time on: multiplying big matrices.

**Time:** about 1.5 hours. **Runs on:** your laptop (CPU, and the Apple GPU on an Apple-silicon Mac), and once more on Kaggle or Colab if you can, to see an NVIDIA GPU.

**Versions tested:** Python 3.12.10 and PyTorch 2.15.0 on an Apple M1 (cpu + mps); Python 3.12.3 and PyTorch 2.15.0+cu132 on an NVIDIA RTX 3060 12 GB (driver 580.178.04); both executed headless on 2026-11-30. Also run end to end on Google Colab (Tesla T4 15 GB, Python 3.13.16, PyTorch 2.14.1+cu130) on 2026-11-30: every cell ran; the T4 reached 3,085 GFLOP/s in float32 and 47,154 GFLOP/s in float16 at n = 4,096. Raw results: `data/lab-0-1/`.

{{diagram lab-0-1-01.jsx | What you will build}}

## Set up

| Where | Do this once |
| --- | --- |
| Your laptop | Install [uv](https://docs.astral.sh/uv/). In an empty folder: `uv venv --python 3.12`, then `uv pip install torch matplotlib jupyterlab`, then `uv run jupyter lab` and open the notebook. |
| Kaggle | Sign in, open the notebook with the button below, then *Settings → Accelerator → GPU*. Free: 30 GPU hours a week. |
| Google Colab | Open the notebook with the button below, then *Runtime → Change runtime type → GPU*. Free, with limits that change with demand. |

Kaggle and Colab already have PyTorch installed; on your laptop the install downloads about 100 MB to 1 GB depending on your system.

{{notebook notebooks/lab-0-1-setup.ipynb | Lab 0.1 · Your lab, and why language models need GPUs}}

## Steps

1. **Which processors do I have?** The first cell prints your Python and PyTorch versions and whether an NVIDIA GPU (`cuda`) or an Apple GPU (`mps`) is available.
2. **Predict.** Write down how long you think one 4096 × 4096 multiply takes on your CPU, and how much faster a GPU will be.
3. **A fair stopwatch.** Read `time_matmul`: why it runs once before timing (warm-up), why it calls `synchronize`, and why it reports the median.
4. **Measure** sizes 128 to 4096 on every processor, in 32-bit, and in 16-bit on a GPU. Save the CSV and look at the chart.
5. **How big is a model?** Compute the memory needed for models from 124 million to 70 billion parameters.

## Checkpoint

Your numbers depend on your machine; check the *shape*:

- GFLOP/s rises with `n` and then levels off, on every processor.
- On a GPU, `n = 128` is no faster than the CPU, often slower.
- At `n = 4096` a GPU is many times faster than the CPU, and 16-bit is faster again.

For comparison, this book measured at `n = 4096`: M1 CPU 838 GFLOP/s, M1 GPU 1,542 (32-bit) and 1,968 (16-bit), RTX 3060 7,634 (32-bit) and 25,843 (16-bit). Ch 0.1 has the full chart.

## Explore

The notebook's Explore table asks you to go to `n = 8192`, try `bfloat16`, compare a thousand tiny multiplies with one big one, and limit PyTorch to one CPU thread. Each knob has a question; answer it in one or two sentences.

## Failure playground

| | Break | Symptom | What you are learning |
| --- | --- | --- | --- |
| 8a | time the GPU without `synchronize` | a "measured" speed far above what the chip can do (2,609 TFLOP/s on the RTX 3060; 1,076 on the M1's GPU) | the CPU only queues work for the GPU; your stopwatch measured the queueing |
| 8b | ask for a 65,536 × 65,536 multiply | `OutOfMemoryError` on a GPU; a skip message on a laptop | read a memory error, and compute what fits before you allocate |

Write down symptom, cause, evidence and fix for both. Review 0.1 has hints.
