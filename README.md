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

## Дані й моделі

На навчальній VM з кореня проєкту виконайте dvc pull. Сховище local лежить у /home/shvets/dvc-storage/mlops-yolo-detection. На іншому хості скопіюйте це сховище й змініть URL через dvc remote modify --local local url /path/to/storage. Виправте абсолютний path у configs/construction-ppe-small.yaml для нового хоста.

## Сервіси і пакетна обробка

Запускайте з кореня репозиторію. Для пакетної обробки помістіть JPEG у data/inference/input та створіть data/inference/output. Для MLflow потрібен каталог data/mlflow-server. Для API потрібні ваги з artifacts/lab03/model/best.pt.

~~~bash
docker compose -f configs/mlflow/compose.yaml up -d
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/train_yolo.py --track --epochs 3 --batch 1 --imgsz 416 --workers 1 --project runs/lab04 --name ppe
docker compose -f configs/mlflow/compose.yaml down
docker build -f configs/inference/Dockerfile -t yolo-inference:1.0 .
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f configs/inference/compose.yaml run --rm inference
docker compose -p yolo-lab06 -f configs/api/compose.yaml up --build -d
curl -fsS http://127.0.0.1:8000/health
~~~

Swagger UI доступний за адресою http://127.0.0.1:8000/docs на VM. POST /predict приймає поле file у форматі multipart/form-data, JPEG або PNG до 8 МіБ та 16 млн пікселів. Після перевірки виконайте docker compose -p yolo-lab06 -f configs/api/compose.yaml down без -v, щоб зберегти прогнози.
