# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

from nemo_curator.backends.base import NodeInfo, WorkerMetadata
from nemo_curator.models.clip import CLIPImageEmbeddings
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import ImageBatch


@dataclass
class ImageEmbeddingStage(ProcessingStage[ImageBatch, ImageBatch]):
    """Stage for generating image embeddings using CLIP model.

    This class processes image batches through a CLIP model to generate
    embeddings for each image. It assumes image data is already loaded
    in ImageObject.image_data and stores embeddings in ImageObject.embedding.
    """

    model_dir: str = None
    num_gpus_per_worker: float = 0.25
    model_inference_batch_size: int = 32  # Number of images to process through model at once
    verbose: bool = False
    remove_image_data: bool = False
    allow_tf32: bool = True  # ~5.6x faster image encoding; embeddings differ from FP32 only by rounding
    half_precision: bool = False  # FP16 autocast: ~2x faster again; cosine to FP32 embeddings above 0.999
    name: str = "image_embedding"

    def __post_init__(self) -> None:
        if torch.cuda.is_available():
            self.resources = Resources(gpus=self.num_gpus_per_worker)
        else:
            self.resources = Resources()

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def setup_on_node(self, node_info: NodeInfo, worker_metadata: WorkerMetadata) -> None:  # noqa: ARG002
        """Download the weights for the CLIP model on the node."""
        CLIPImageEmbeddings.download_weights_on_node(self.model_dir)

    def setup(self, _worker_metadata: WorkerMetadata | None = None) -> None:
        """Initialize the CLIP image embedding model."""
        # Use positional arg for compatibility with test doubles that may
        # not accept keyword arguments
        self.model = CLIPImageEmbeddings(
            self.model_dir, allow_tf32=self.allow_tf32, half_precision=self.half_precision
        )
        self.model.setup()

        if self.verbose:
            logger.info("Initialized CLIP model for image embedding generation")

    def yield_next_batch(self, task: ImageBatch) -> Generator[ImageBatch, None, None]:
        """Yield batches of images from the task.

        Args:
            task: ImageBatch containing list of ImageObject instances with pre-loaded image_data

        Yields:
            Generator[dict[str, torch.Tensor]]: A generator of model inputs for the next batch.

        """
        for i in range(0, len(task.data), self.model_inference_batch_size):
            yield task.data[i : i + self.model_inference_batch_size]

    def process(self, task: ImageBatch) -> ImageBatch:
        """Process an image batch to generate embeddings.

        Args:
            task: ImageBatch containing list of ImageObject instances with pre-loaded image_data

        Returns:
            ImageBatch with embeddings stored in ImageObject.embedding
        """

        for full_batch in self.yield_next_batch(task):
            # Images that failed to decode keep embedding=None.
            batch = [img_obj for img_obj in full_batch if img_obj.image_data is not None]
            if not batch:
                continue
            loaded_images = [img_obj.image_data for img_obj in batch]
            # Images already at CLIP's input size (e.g. from ImageResizeStage) take the batched GPU
            # transform, which leaves them unchanged; other images keep the processor path, so an
            # image's embedding never depends on which images share its batch.
            presized = all(image.shape == (224, 224, 3) and image.dtype == np.uint8 for image in loaded_images)
            batch_tensor = np.stack(loaded_images) if presized else loaded_images
            if isinstance(loaded_images[0], torch.Tensor):  # pixels ImageGpuPreprocessStage left on the GPU
                batch_tensor = torch.stack(loaded_images)

            # Generate embeddings
            with torch.no_grad():
                embeddings = self.model(batch_tensor).cpu().numpy()

            # Store embeddings in ImageObject.embedding
            for i, image_obj in enumerate(batch):
                image_obj.embedding = embeddings[i]

                # Remove image data if requested
                # This is useful for:
                #  + Efficient downstream stages that don't need the image data
                #  + Finishing pipeline without gathering images data across actors
                if self.remove_image_data:
                    image_obj.image_data = None

            if self.verbose:
                logger.info(f"Generated embeddings for {len(batch)} images.")

        return task
