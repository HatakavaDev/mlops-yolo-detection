# Виявлення об’єктів за допомогою YOLO11n

Команди виконуються з кореня проєкту на Linux. Для перевірки достатньо CPU.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ipykernel install --user --name mlops-yolo --display-name "Python (mlops-yolo)"
python src/predict.py
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=1 imgsz=320 batch=2 device=cpu
jupyter notebook --no-browser --ip=127.0.0.1
~~~

При першому запуску потрібна мережа для завантаження ваг та COCO8. Скрипт використовує bus.jpg із пакета Ultralytics. Розмічене зображення зберігається у runs/smoke_predict або в наступній пронумерованій теці. Для інтерактивної перевірки відкрийте notebooks/01_smoke_test_yolo.ipynb через SSH-тунель до порту Jupyter.
