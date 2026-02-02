# XMed-ViT: Explainable Medical Vision Transformer

A clinically interpretable medical image classification framework
combining Vision Transformers, attention rollout, Grad-CAM,
and predictive uncertainty estimation.

## 🏥 Motivation
Deep learning models in healthcare must be:
- Accurate
- Explainable
- Calibrated

XMed-ViT focuses on all three.

## ✨ Features
- Vision Transformer backbone
- Attention rollout visualization
- CNN-style Grad-CAM comparison
- Monte-Carlo Dropout uncertainty
- Calibration-aware evaluation

## 📊 Tasks
- X-ray disease classification
- Medical image diagnosis
- Clinical decision support

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python demo.py
