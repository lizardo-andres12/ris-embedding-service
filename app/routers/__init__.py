from fastapi import APIRouter
from .embedding_router import embedding_router_v1


router_v1 = APIRouter(prefix='/api')
router_v1.include_router(embedding_router_v1)

