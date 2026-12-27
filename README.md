# Fashion & Clothing Image Classifier (PyTorch + Optuna + MLflow)

A deep learning web app that classifies real-world clothing and footwear images into 10 categories using a fine-tuned **PyTorch ResNet50** model, tuned with **Optuna**, tracked with **MLflow**, and deployed with **Streamlit**.

## Categories
- Tshirts, Shirts, Jeans, Trousers, Shoes, Sneakers, Sandals, Dress, coat and Jackets, Bags

## Tech Stack
- **Model:** PyTorch (Transfer Learning with ResNet50)
- **Dataset:** `ashraq/fashion-product-images-small` (RGB product photos)
- **Hyperparameter Tuning:** Optuna
- **Experiment Tracking:** MLflow
- **Web App:** Streamlit

## Project Structure
- `notebook.ipynb` — Google Colab training, Optuna tuning, and MLflow tracking
- ## Contributors
- [Abdullah Tariq](https://github.com/AbdullahTariq2718)
- [Hassan Ahmad](https://github.com/HassanAhmad9959)
- [Zumair Ahmed Qureshi](https://github.com/zumairahmedqureshi)
- `best_fashion_resnet50.pth` — Best trained ResNet18 model weights
- `app.py` — Streamlit web application
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
