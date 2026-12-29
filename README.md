# PyTorch Deep Learning Practice & FoodVision Mini Deployment

A clean, standalone portfolio of PyTorch deep learning implementations—progressing from tensor fundamentals to custom Vision Transformers (ViT) and multi-model transfer learning—paired with a **Gradio** web application ready for **Hugging Face Spaces**.

## Project Structure

```text
my_pytorch_portfolio/
├── my_going_modular/           # Reusable PyTorch package (data, models, engine, CLI)
│   ├── data_setup.py           # ImageFolder -> DataLoaders helper
│   ├── model_builder.py        # TinyVGG + EfficientNet-B0/B2 & ViT-B/16 factories
│   ├── engine.py               # train_step, test_step, train, eval_model (sklearn metrics)
│   ├── utils.py                # Device selection, seeding, dataset download, checkpoints, plots
│   ├── train.py                # CLI training entry point
│   └── predict.py              # CLI single-image inference entry point
├── practice/                   # End-to-end cleaned practice scripts
│   ├── 01_fundamentals.py      # Tensors, devices, dtypes, math, reshaping, seeding
│   ├── 02_workflow.py          # Linear regression (nn.Parameter & nn.Linear), save/load
│   ├── 03_classification.py    # Binary circles (ReLU) + 4-class blobs (Tanh)
│   ├── 04_computer_vision.py   # FashionMNIST MLP vs. TinyVGG-style CNN
│   ├── 05_custom_datasets.py   # Custom Dataset, TrivialAugmentWide, TinyVGG, optional W&B
│   ├── 06_transfer_learning.py # EfficientNet-B0 feature extractor on Pizza/Steak/Sushi
│   ├── 07_vit_paper_replication.py # ViT implemented from scratch + pretrained ViT-B/16
│   └── 08_model_deployment.py  # Benchmarks EffNet-B0, EffNet-B2, and ViT-B/16 + Gradio hook
├── huggingface_space/          # Self-contained Hugging Face Spaces Gradio app
│   ├── app.py                  # Two-tab Gradio UI (Single Model + Compare All 3 Models)
│   ├── model.py                # Lazy-cached model registry (EffNet-B2, EffNet-B0, ViT-B/16)
│   ├── models/                 # Trained .pth checkpoints (tracked via Git LFS for HF Spaces)
│   ├── examples/               # 6 test images (pizza, steak, sushi)
│   ├── requirements.txt        # Minimal Space dependencies
│   ├── .gitattributes          # Git LFS tracking for *.pth / *.pt
│   └── README.md               # Hugging Face Space YAML metadata card
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
```

### Run Practice Scripts
Every script is device-agnostic (`cuda` -> `mps` -> `cpu`) and supports CLI flags (use `--no-plot` for headless runs):

```bash
python practice/01_fundamentals.py
python practice/02_workflow.py --epochs 300 --no-plot
python practice/03_classification.py --task both --no-plot
python practice/04_computer_vision.py --model cnn --epochs 5 --no-plot
python practice/05_custom_datasets.py --epochs 20 --no-plot
python practice/06_transfer_learning.py --epochs 5 --no-plot
python practice/07_vit_paper_replication.py --mode pretrained --epochs 10 --no-plot
python practice/08_model_deployment.py --no-plot
```

### Run the Modular CLI Pipeline
```bash
python -m my_going_modular.train --epochs 10 --hidden_units 32 --lr 0.001
python -m my_going_modular.predict --image huggingface_space/examples/pizza_1.jpg
```

### Run the Gradio App Locally
```bash
python huggingface_space/app.py
```

---

## Hosting on GitHub (Code Portfolio)

Large `.pth` checkpoints (including the 328 MB `vit_model.pth`) are ignored in `.gitignore` so your GitHub repository stays fast and never hits GitHub's 100 MB file limit.

```bash
cd my_pytorch_portfolio
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git branch -M main
git push -u origin main
```

---

## Deploying to Hugging Face Spaces (Live Demo + All 3 Models)

The `huggingface_space/` directory is completely self-contained and includes `.gitattributes` configured for **Git LFS** (required for the 328 MB `vit_model.pth` checkpoint).

1. Create a new **Gradio** Space on Hugging Face (or reuse your existing `EfficientNetB2-Pizza-Steak-Sushi-Classifier` Space).
2. Push `huggingface_space/` directly to your Space using Git + Git LFS:

```bash
cd my_pytorch_portfolio/huggingface_space

# Initialize a standalone repo inside huggingface_space/ (do this in a copy or separate temp folder if you prefer not to nest .git)
git init
git lfs install
git lfs track "*.pth"
git add .gitattributes README.md requirements.txt app.py model.py examples/ models/
git commit -m "Deploy multi-model FoodVision Mini (EffNet-B2, EffNet-B0, ViT-B/16)"
git remote add space https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<YOUR_SPACE_NAME>
git push --force space main
```

> **Tip:** If you prefer keeping `my_pytorch_portfolio/` free of nested `.git` directories, clone your empty Space outside this folder, copy the contents of `huggingface_space/` into it, and push with `git lfs install && git add . && git commit && git push`.
