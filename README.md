# Fashion & Clothing Image Classifier (PyTorch + Optuna + MLflow)

A deep learning web app that classifies real-world clothing and footwear images into 8 categories using a fine-tuned **PyTorch ResNet50** model, tuned with **Optuna**, tracked with **MLflow**, and deployed with **Streamlit**.

## Categories
- Bag, Dress, Jacket, Jeans, Sandal, Shirt, Shoes, T-shirt

## Tech Stack
- **Model:** PyTorch (Transfer Learning with ResNet50)
- **Dataset:** `ashraq/fashion-product-images-small` (RGB product photos)
- **Hyperparameter Tuning:** Optuna
- **Experiment Tracking:** MLflow
- **Web App:** Streamlit

## Results
Data split: 70% train (4,353), 15% validation (933), 15% test (933).

| Metric | Test set |
|---|---|
| Accuracy | 98.18% |
| Macro F1 | 0.971 |

- Best Optuna trial: learning rate 0.000147, dropout 0.34, batch size 64
- Weakest class: Jacket (30 of 38 correct, 8 predicted as Shirt)

## Project Structure
- `Fashion_Training_MLflow.ipynb` — Google Colab training, Optuna tuning, and MLflow tracking
- `best_fashion_resnet50.pth` — Best trained ResNet50 model weights (in GitHub Releases, v3.0)
- `app.py` — Streamlit web application
- `requirements.txt` — Python dependencies

- ## Contributors
- [Abdullah Tariq](https://github.com/AbdullahTariq2718)
- [Hassan Ahmad](https://github.com/HassanAhmad9959)
- [Zumair Ahmed Qureshi](https://github.com/zumairahmedqureshi)

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
