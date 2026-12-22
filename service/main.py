import hashlib
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
# Keep Pillow decoding independent of the optional Ultralytics HEIF plugin.
from PIL.Image import open as open_image
from ultralytics import YOLO

WEIGHTS = Path('/app/models/best.pt')
OUTPUT = Path('/app/output')
LIMIT = 8 * 1024 * 1024
CONF = 0.25
SIZE = 416
lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    with WEIGHTS.open('rb') as stream:
        app.state.digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    app.state.model = YOLO(str(WEIGHTS))
    yield


app = FastAPI(title='Construction PPE API', lifespan=lifespan,
              description='YOLO11n · CPU inference for personal protective equipment')


@app.get('/health')
def health():
    return {'status': 'ok', 'model_sha256': app.state.digest}


def decode(data):
    try:
        with open_image(io.BytesIO(data)) as im:
            if im.format not in {'PNG', 'JPEG'}:
                raise HTTPException(415, 'Only JPEG and PNG are supported')
            if im.width * im.height > 16_000_000:
                raise HTTPException(413, 'Too many pixels')
            return im.convert('RGB')
    except Image.DecompressionBombError as error:
        raise HTTPException(413, 'Too many pixels') from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(422, 'Cannot decode image') from error


@app.post('/predict', summary='Detect PPE in a JPEG or PNG image')
def predict(file: UploadFile = File(...)):
    data = file.file.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise HTTPException(413, 'Image exceeds 8 MiB')
    image = decode(data)
    with lock:
        result = app.state.model.predict(image, device='cpu', imgsz=SIZE,
                                         conf=CONF, verbose=False)[0]
    boxes = []
    for box in result.boxes:
        label = int(box.cls.item())
        boxes.append(dict(class_id=label, class_name=result.names[label],
                          confidence=box.conf.item(), xyxy=box.xyxy[0].tolist()))
    rid = uuid4().hex
    response = dict(request_id=rid, image_sha256=hashlib.sha256(data).hexdigest(),
                    model_sha256=app.state.digest, width=image.width, height=image.height,
                    confidence_threshold=CONF, imgsz=SIZE, detections=boxes)
    temporary = OUTPUT / (rid + '.tmp')
    temporary.write_text(json.dumps(response), encoding='utf-8')
    os.replace(temporary, OUTPUT / (rid + '.json'))
    return response
