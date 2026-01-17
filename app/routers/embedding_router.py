from fastapi import APIRouter, Depends, File, UploadFile
from PIL import Image

from io import BytesIO

from app import get_embedder
from app.inference_models import CLIPModelEmbedder


embedding_router_v1 = APIRouter(prefix='/v1')

@embedding_router_v1.post('/embed')
async def embed(
    image: UploadFile = File(...),
    embedder: CLIPModelEmbedder = Depends(get_embedder)
):
    contents = await image.read()

    with Image.open(BytesIO(contents)) as img:
        embedding = embedder.get_embedding(img)

    return {'embedding': embedding}

