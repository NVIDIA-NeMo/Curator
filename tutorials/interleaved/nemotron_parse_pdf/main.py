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

"""Run the Nemotron-Parse 3.5 PDF tutorial against an inference server."""

from __future__ import annotations

import os

from pipeline_utils import create_nemotron_parse_pdf_argparser, create_nemotron_parse_pdf_pipeline

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.backends.utils import get_available_cpu_gpu_resources
from nemo_curator.stages.interleaved.pdf.nemotron_parse import create_nemotron_parse_inference_server


def main() -> None:
    args = create_nemotron_parse_pdf_argparser().parse_args()
    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.model_path is None:
        create_nemotron_parse_pdf_pipeline(args).run(RayDataExecutor())
        return

    num_gpus = int(get_available_cpu_gpu_resources(init_and_shutdown=True)[1])
    server = create_nemotron_parse_inference_server(
        model_path=args.model_path, model_name=args.inference_server_model_name, num_replicas=num_gpus
    )
    with server:
        args.inference_server_endpoint = server.endpoint
        # This server takes longer per page than a tuned one, so a worker waits longer on a task's last pages.
        args.client_num_workers = args.client_num_workers or 8 * num_gpus
        create_nemotron_parse_pdf_pipeline(args).run(RayDataExecutor())


if __name__ == "__main__":
    main()
