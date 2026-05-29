import inspect
import json
import logging
import os
import re
import shutil
from typing import Any

logger = logging.getLogger("rich")


def export_pipeline(save_dir: str, pipeline: Any):
    """
    Export a pipeline to a directory like any community pipeline. Additionally it also exports any custom modules
    https://huggingface.co/docs/diffusers/v0.32.2/en/using-diffusers/custom_pipeline_overview

    This function will copy the pipeline file to the save_dir and then edit the model_index.json file to include the
    custom modules.

    The pipeline file will be edited to include the custom modules in the correct place.

    Example usage:
    ```python
    export_pipeline(save_dir="outputs/r3d2_big_gram", pipeline=pipeline)
    ```

    And to load the pipeline from the saved directory:
    ```python
    from diffusers import DiffusionPipeline

    pipeline = DiffusionPipeline.from_pretrained(
        "outputs/r3d2_big_gram",
        custom_pipeline="outputs/r3d2_big_gram"
    )
    ```

    Args:
        save_dir: The directory to save the pipeline to (should containe the `model_index.json` file)
        pipeline: The pipeline to export.
    """

    # Open the model index file
    with open(os.path.join(save_dir, "model_index.json"), "r") as f:
        model_index = json.load(f)

    if isinstance(model_index["_class_name"], list):
        logger.error("Pipeline class already exported, skipping")
        return

    # Get the source file path of the pipeline class
    pipeline_class = pipeline.__class__  # Pipeline class
    pipeline_class_name = pipeline_class.__name__  # Name of the pipeline class
    pipeline_source_file = inspect.getfile(pipeline_class)  # Source file path of the pipeline class

    # Copy file to save_dir
    pipe_filename = os.path.basename(pipeline_source_file)
    pipeline_export_file = os.path.join(save_dir, pipe_filename)
    shutil.copy(pipeline_source_file, pipeline_export_file)

    logger.info(f"Copied pipeline {pipeline_class_name} from {pipeline_source_file} to {pipeline_export_file}")

    # Replace the pipeline class name
    model_index["_class_name"] = [
        pipe_filename.replace(".py", ""),
        pipeline_class_name,
    ]

    # iterate modules and find the custom modules
    custom_modules = []
    for key in model_index.keys():
        if not isinstance(model_index[key], list) or key == "_class_name":
            continue

        # Check if the import has any '.' in it
        if model_index[key][0] is not None and "." in model_index[key][0]:
            module = model_index[key][0]
            class_name = model_index[key][1]
            module_name = module.split(".")[-1]

            # Replace the module name
            model_index[key][0] = module_name

            # Copy the module to the save_dir
            module_filename = module.replace(".", "/") + ".py"
            module_export_path = os.path.join(
                save_dir, key, module_name + ".py"
            )  # e.g. copy the VAE to save_path/vae/vae_filename.py
            shutil.copy(module_filename, module_export_path)
            with open(module_export_path, "r") as f:
                module_file_content = f.read()
                if "from r3d2" in module_file_content:
                    logger.error(
                        f"Found a 'from r3d2...' import in the module {module_filename}, this is will cause issues when loading the pipeline. Please remove it!"
                    )

            logger.info(f"Found custom module {class_name} in {module_filename}. Copied to {module_export_path}")
            custom_modules.append((key, module, class_name))

    # Find the custom modules in the pipeline file imports and replace them with the new module locations
    with open(pipeline_export_file, "r") as f:
        pipeline_file_content = f.read()

    # Change import locations on pipeline file
    for key, module, class_name in custom_modules:
        if not re.search(f"^from {module} import .*$", pipeline_file_content, re.MULTILINE):
            logger.error(f"Module {module} not found in {pipeline_export_file}")
            continue
        pipeline_file_content = pipeline_file_content.replace(module, "." + key + "." + module.split(".")[-1])

    # Validate that no "from r3d2..." exists in the file content
    r3d2_imports = re.findall(r"^from r3d2.*$", pipeline_file_content, re.MULTILINE)
    if r3d2_imports:
        logger.error(
            "Found an import in the pipeline file non related to any used custom modules, this is will cause issues when loading the pipeline. Please remove it!"
        )
        logger.error(f"Bad imports: {r3d2_imports}")

    # Save the edited pipeline file and model index
    with open(pipeline_export_file, "w") as f:
        f.write(pipeline_file_content)
    with open(os.path.join(save_dir, "model_index.json"), "w") as f:
        json.dump(model_index, f, indent=2)

    logger.info(
        f"""You can now load the pipeline with:

        from diffusers import DiffusionPipeline

        save_dir = "{save_dir}"
        pipeline = DiffusionPipeline.from_pretrained(save_dir, custom_pipeline=save_dir)
        """
    )


# Example usage
if __name__ == "__main__":
    import tyro
    from rich.logging import RichHandler

    from r3d2.conf.config import ConfigList

    logging.basicConfig(
        level="NOTSET", format="%(message)s", datefmt="[%X]", handlers=[RichHandler(level=logging.INFO)]
    )

    cfg = tyro.cli(ConfigList)

    model, data, _ = cfg.instantiate()

    pipeline = model.get_pipeline()

    export_pipeline(
        save_dir="outputs/r3d2-big-fast-new",
        pipeline=pipeline,
    )
