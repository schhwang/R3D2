"""Helper to get a pipeline from a model path, with support for lora-only loading."""

import json
import os

from diffusers import DiffusionPipeline
from diffusers.utils.dynamic_modules_utils import get_class_from_dynamic_module


def get_pipeline(model_path: str, from_lora: bool = False):
    if from_lora:
        config = json.load(open(os.path.join(model_path, "model_index.json")))
        pipe_module, pipe_class_name = config["_class_name"]
        pipeline_cls = get_class_from_dynamic_module(model_path, pipe_module + ".py", pipe_class_name)
        vae_cls_name = config["vae"][1]
        return pipeline_cls.from_lora(model_path + "/lora", use_tiny="tiny" in vae_cls_name.lower())
    else:
        return DiffusionPipeline.from_pretrained(model_path, custom_pipeline=model_path)
