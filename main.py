from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, UploadFile
from PIL import Image

from io import BytesIO

from app import EmbeddingServiceConfig, get_embedder
from app.inference_models import CLIPModelEmbedder
from app.routers import router_v1

@asynccontextmanager
async def lifespan(app: FastAPI):
    """App start-up/tear-down logic"""

    config = EmbeddingServiceConfig()
    embedder = CLIPModelEmbedder(config)

    app.state.embedder = embedder

    try:
        yield
    finally:
        ...


app = FastAPI(lifespan=lifespan)
app.include_router(router_v1)

@app.get('/health')
async def health():
    return {'status': 'healthy'}

@app.post('/test')
async def home(
    image: UploadFile = File(...),
    embedder: CLIPModelEmbedder = Depends(get_embedder)
):
    apple_img_path = './apple.jpg'
    with Image.open(apple_img_path) as base_img:
        base_embedding = embedder.get_embedding(base_img)

    contents = await image.read()

    # Image.open(BytesIO(contents)).convert('RGB')
    with Image.open(BytesIO(contents)) as recv_img:
       recv_img_embedding = embedder.get_embedding(recv_img)

    print(f'Equal embeddings: {base_embedding == recv_img_embedding}')

