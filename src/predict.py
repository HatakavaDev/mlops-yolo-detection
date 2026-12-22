from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import ASSETS


def predict():
    result = YOLO("yolo11n.pt").predict(
        source=str(ASSETS / "bus.jpg"), conf=0.25, device="cpu",
        save=True, project=str(Path("runs").resolve()), name="smoke_predict"
    )[0]
    for box in result.boxes:
        print(result.names[int(box.cls.item())], f"{box.conf.item():.3f}")
    return result


if __name__ == "__main__":
    predict()
