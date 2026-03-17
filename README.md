# MLflow GAN Assignment

This project demonstrates MLOps practices using MLflow for experiment tracking with a GAN (Generative Adversarial Network) model built with PyTorch.

## Project Structure

- `student_b_gan.py` — GAN training script
- `student_b_gan_mlflow.py` — GAN training with MLflow experiment tracking
- `requirements.txt` — Python dependencies
- `Dockerfile` — Container definition
- `.github/workflows/ml-pipeline.yml` — CI/CD pipeline

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
python student_b_gan_mlflow.py
```

## CI/CD

The GitHub Actions pipeline validates the environment and runs linting on every push (except `main`).
