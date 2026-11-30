
# 🎭 Face Generation Using GAN

A deep learning mini project that generates synthetic human face images using a pre-trained Progressive Growing Generative Adversarial Network (PGAN).

The project uses PyTorch for deep learning inference and Streamlit for its interactive web interface.

**No model training is required.** The application automatically downloads and loads the pre-trained PGAN model.

## ✨ Features

- Generate synthetic human faces.
- Pre-trained PGAN model.
- Generate 1–16 faces per request.
- 512 × 512 image resolution.
- Custom random seed.
- Interactive Streamlit interface.
- Generated face gallery.
- Individual image downloads.
- Download all generated images as ZIP.
- Automatic CPU/GPU detection.
- Save generated images locally.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| PGAN | Generative model |
| CelebA-HQ | Training dataset |
| Streamlit | UI and interactivity |
| NumPy | Numerical operations |
| Pillow | Image processing |

## 📁 Project Structure

```text
Face-Generation-Using-GAN/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── src/
│   ├── __init__.py
│   ├── model_loader.py
│   ├── generator.py
│   └── utils.py
│
├── outputs/
│   └── .gitkeep
│
└── assets/
    └── .gitkeep
```

## 🧠 Model Information

### Progressive Growing of GANs (PGAN)

Progressive Growing of GANs is a generative adversarial network architecture that progressively increases image resolution during training.

The model consists of two neural networks:

**1. Generator**

Receives random latent noise and produces synthetic images.

**2. Discriminator**

Learns to distinguish between real images and generated images.

During training, both networks compete to improve their performance.

This project uses an already-trained model. Only the generator is required during inference.

### Pre-trained Model Details

- Architecture: PGAN
- Model variant: celebAHQ-512
- Training dataset: CelebA-HQ
- Output resolution: 512 × 512
- Latent dimension: 512
- Training: Pre-trained

Official repository:

https://github.com/facebookresearch/pytorch_GAN_zoo

PyTorch documentation:

https://pytorch.org/hub/facebookresearch_pytorch-gan-zoo_pgan/

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/Face-Generation-Using-GAN.git

cd Face-Generation-Using-GAN
```

### 2. Create a virtual environment

Python 3.10 is recommended.

Windows:

```powershell
py -3.10 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Linux:

```bash
python3.10 -m venv .venv

source .venv/bin/activate
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

Open the following address:

http://localhost:8501

## 🚀 How It Works

The application follows this pipeline:

1. User opens the Streamlit application.
2. PyTorch detects the available computation device.
3. PyTorch Hub downloads or retrieves the cached PGAN model.
4. User selects the number of faces to generate.
5. Random latent noise vectors are created.
6. The pre-trained generator converts noise into synthetic faces.
7. Generated tensors are converted into RGB images.
8. Streamlit displays the generated faces.
9. Users can download individual images or the entire collection.

## 📊 Hardware Requirements

| Component | Requirement |
|---|---|
| Python | 3.10 |
| RAM | 8 GB recommended |
| GPU | NVIDIA CUDA GPU optional |
| Storage | 2–4 GB free recommended |
| Internet | Required for initial model download |

CPU-based generation is supported but may take longer.

## 📂 Output

Generated images are stored inside the `outputs/` directory.

The application also supports downloading:

- Individual PNG images.
- A ZIP archive containing all generated images.

## ⚠️ Limitations

- CPU generation may be relatively slow.
- The PGAN repository is archived.
- Generated images depend on the quality of the pre-trained model.
- The model may reproduce biases present in its training data.
- Initial model loading requires internet access.

## 🔮 Future Improvements

- Integrate StyleGAN2.
- Add image interpolation.
- Add latent vector manipulation.
- Add generation history.
- Add more advanced gallery layouts.
- Add adjustable generation parameters.
- Add image comparison functionality.

## 📚 References

1. Progressive Growing of GANs for Improved Quality, Stability, and Variation:
   https://arxiv.org/abs/1710.10196

2. PyTorch GAN Zoo:
   https://github.com/facebookresearch/pytorch_GAN_zoo

3. CelebA-HQ:
   https://github.com/tkarras/progressive_growing_of_gans

4. PyTorch Hub:
   https://pytorch.org/hub/facebookresearch_pytorch-gan-zoo_pgan/

## 📜 License

This project is intended for educational and research purposes.

Review the licenses of the underlying model implementation and dataset before redistribution or commercial use.

---

**Project Name:** Face Generation Using GAN

**Category:** Artificial Intelligence / Deep Learning

**Framework:** PyTorch + Streamlit

**Architecture:** Progressive Growing GAN

**Model:** Pre-trained CelebA-HQ PGAN
