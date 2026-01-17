from PIL import Image
from torch import compile, flatten, inference_mode
from torch.cuda import is_available
from transformers import CLIPModel, CLIPProcessor

from app.config import EmbeddingServiceConfig


class CLIPModelEmbedder:
    """Embedder using CLiP ViT model"""

    def __init__(self, config: EmbeddingServiceConfig):
        """Instantiates the model and preprocessor and sets target device according to config"""

        self.model = CLIPModel.from_pretrained(
             config.model_version, cache_dir=config.model_cache_dir
        )
        self.preprocessor = CLIPProcessor.from_pretrained(
            config.model_version, cache_dir=config.model_cache_dir, use_fast=True
        )
        self.is_cuda_available = is_available()

        # GPU optimizations
        if self.is_cuda_available and config.device == 'cuda':
            self.model.to('cuda')
            self.model = compile(self.model)

    def get_embedding(self, image: Image.Image, alt_text: str = ''):
        """Get embedding for image and optional text"""

        inputs = self.preprocessor(
            text=alt_text, images=image, return_tensors='pt', padding=True
        )

        if self.is_cuda_available:
            inputs.to('cuda')

        with inference_mode():
            outputs = self.model.get_image_features(**inputs)
            normalized_output_tensor = outputs / outputs.norm(
                dim=-1, keepdim=True
            )
            
        return flatten(normalized_output_tensor).tolist()

