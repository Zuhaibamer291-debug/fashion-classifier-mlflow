"""
Open the Colab training results in the MLflow UI on this computer.

Keep this file in the unzipped project3_results folder, next to mlflow.db.

    python open_mlflow.py             open the UI at http://127.0.0.1:5000
    python open_mlflow.py photo.jpg   predict one photo with the model logged in MLflow
"""
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE / "mlflow.db"


def fix_paths() -> None:
    """MLflow stores full Colab paths (/content/mlruns). Point them to this folder."""
    new = (HERE / "mlruns").as_uri()
    con = sqlite3.connect(DB)
    with con:
        row = con.execute(
            "SELECT artifact_location FROM experiments WHERE artifact_location LIKE 'file:%/mlruns'"
        ).fetchone()
        if row and row[0] != new:
            for table, column in (("experiments", "artifact_location"), ("runs", "artifact_uri"),
                                  ("logged_models", "artifact_location")):
                con.execute(f"UPDATE {table} SET {column} = replace({column}, ?, ?)", (row[0], new))
    con.close()


def predict(photo: str) -> None:
    import mlflow
    import torch
    from PIL import Image
    from torchvision import transforms

    mlflow.set_tracking_uri(f"sqlite:///{DB.as_posix()}")
    summary = json.loads((HERE / "results" / "summary.json").read_text())
    # The finished model was logged in its own run, so take the model that is marked READY.
    con = sqlite3.connect(DB)
    folder = con.execute("SELECT artifact_location FROM logged_models WHERE status = 2 "
                         "ORDER BY creation_timestamp_ms DESC").fetchone()[0]
    con.close()
    model = mlflow.pytorch.load_model(folder, map_location="cpu").eval()
    prepare = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    with torch.no_grad():
        probs = model(prepare(Image.open(photo).convert("RGB")).unsqueeze(0)).softmax(1)[0]
    for p, k in zip(*probs.topk(3)):
        print(f"{summary['classes'][int(k)]}: {p:.1%}")


if __name__ == "__main__":
    fix_paths()
    if len(sys.argv) > 1:
        predict(sys.argv[1])
    else:
        subprocess.run([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri",
                        f"sqlite:///{DB.as_posix()}", "--port", "5000"], cwd=HERE)
