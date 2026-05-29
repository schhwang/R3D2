import logging
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Tuple, Type

import diffusers
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProfileKwargs, ProjectConfiguration, gather_object, set_seed
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from diffusers.utils.torch_utils import is_compiled_module
from rich.logging import RichHandler
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision import transforms
from tqdm import tqdm

import wandb
from r3d2.conf.train_config import TrainingConfig
from r3d2.models.base import BaseModel
from r3d2.utils.config_utils import InstantiateConfig
from r3d2.utils.export_pipeline import export_pipeline
from r3d2.utils.image_utils import combine_images_side_by_side

logging.basicConfig(level="NOTSET", format="%(message)s", datefmt="[%X]", handlers=[RichHandler(level=logging.INFO)])
log = get_logger("rich")


@dataclass
class Pix2PixTrainerConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: Pix2PixTrainer)
    train_cfg: TrainingConfig = field(default_factory=lambda: TrainingConfig())


class Pix2PixTrainer:
    """Training pipleine for instructPix2Pix type of training.
    This is not limited by Pix2Pix model as long as the idea is to train a model that takes in an image and outputs an image.
    """

    def __init__(self, train_cfg: TrainingConfig):
        self.train_cfg = train_cfg

    def train(self, model: BaseModel, dataset):
        model.sanity_check()

        cfg: TrainingConfig = self.train_cfg

        # ******** Profiler Setup ********
        def trace_handler(p):
            pid = os.getpid()
            output = p.key_averages().table(sort_by="self_cuda_time_total", row_limit=10)
            print(output)
            p.export_chrome_trace(output_dir + "/trace_" + str(p.step_num) + "_" + str(pid) + ".json")

        profile_kwargs = ProfileKwargs(
            activities=["cpu", "cuda"],
            schedule_option={"wait": 10, "warmup": 1, "active": 3, "repeat": 1, "skip_first": 1},
            on_trace_ready=trace_handler,
        )

        # ******** Acceelrator project setup ********
        assert model.name is not None, "Model name is not set"
        experiment_name = model.name + "-pix2pix-finetune" if cfg.experiment_name is None else cfg.experiment_name
        output_dir = cfg.output_dir + "/" + time.strftime("%Y%m%d-%H%M%S") + "-" + experiment_name
        output_dir = gather_object([output_dir])[0]  # Sync the output dir across all processes to prevent conflicts
        accelerator_project_config = ProjectConfiguration(
            project_dir=output_dir, total_limit=cfg.max_num_checkpoints, automatic_checkpoint_naming=True
        )

        kwargs_handlers = [profile_kwargs]
        if cfg.vae_full_precision:
            raise NotImplementedError("This is not working")
            kwargs_handlers.append({"keep_fp32_modules": ["vae"]})
        accelerator = Accelerator(
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            mixed_precision=cfg.mixed_precision,
            log_with="wandb",
            project_config=accelerator_project_config,
            kwargs_handlers=kwargs_handlers,
        )

        if accelerator.is_main_process:
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

        log.info(f"\n Model config: {model.config_dict()}", main_process_only=True)
        log.info(f"\n Train config: {cfg.__dict__}\n", main_process_only=True)
        log.info(accelerator.state, main_process_only=False)

        if accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        # If passed along, set the training seed now.
        if cfg.seed is not None:
            set_seed(cfg.seed)
            generator = torch.Generator(device=accelerator.device).manual_seed(cfg.seed)
        else:
            generator = torch.Generator(device=accelerator.device)

        if cfg.use_ema:  # TODO: test EMA (has never been used)
            ema = EMAModel(model.trainable_params(), model_cls=model.__class__, model_config=model.config_dict())

        if cfg.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True

        # ******** Dataset setup ********
        train_dataloader = dataset.get_dataloader(
            split="train",
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            max_samples=cfg.train_max_frames,
        )

        val_dataloader = dataset.get_dataloader(
            split="val",
            batch_size=cfg.val_batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            max_samples=cfg.val_max_frames,
        )

        # ******** Optimizer setup ********
        optimizer_cls = torch.optim.AdamW

        optimizer = optimizer_cls(
            model.trainable_params(),
            lr=cfg.learning_rate * accelerator.num_processes if cfg.scale_lr_with_num_processes else cfg.learning_rate,
            betas=cfg.adam_betas,
            weight_decay=cfg.adam_weight_decay,
            eps=cfg.adam_epsilon,
        )

        # Create LR scheduler
        max_train_steps = math.ceil(len(train_dataloader) / cfg.gradient_accumulation_steps) * cfg.num_epochs
        lr_scheduler = get_scheduler(
            cfg.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=cfg.warmup_steps * cfg.gradient_accumulation_steps,
            num_training_steps=max_train_steps,
            num_cycles=cfg.num_epochs - 1,  # to make it interesting and missalign the cosine restarts
        )

        # ******** Prepare modules for training ********

        # For mixed precision training we cast the text_encoder and vae weights to half-precision
        # as these models are only used for inference, keeping weights in full precision is not required.
        weight_dtype = torch.float32
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16
        vae_dtype = torch.float32 if cfg.vae_full_precision else weight_dtype

        # Move VAE and encoders to GPU
        model.to(device=accelerator.device, dtype=weight_dtype)
        if vae_dtype != weight_dtype:
            model.vae.to(dtype=vae_dtype)

        if cfg.compile:
            model.compile()

        # ******** Prepare everything with our `accelerator`. ********
        wrapped_model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
            model, optimizer, train_dataloader, val_dataloader, lr_scheduler
        )
        wrapped_model.to(accelerator.device)  # TODO: do we need this? but breaks if not
        model = wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
        wrapped_model.train()

        def unwrap_model(_model):
            _model = accelerator.unwrap_model(_model)
            _model = _model._orig_mod if is_compiled_module(_model) else _model
            return _model

        num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.gradient_accumulation_steps)

        if accelerator.is_main_process:
            full_config = {
                "model": model.config_dict(),
                "train_config": cfg.__dict__,
                "dataset": dataset.config_dict(),
            }
            accelerator.init_trackers(
                project_name=cfg.project_name,
                config=full_config,
                init_kwargs={"wandb": {"name": experiment_name, "entity": cfg.wandb_entity}},
            )
            # Send an WanDB alert to the user
            tracker = accelerator.get_tracker("wandb")
            tracker.run.alert(
                title="New Training Job Started",
                text=f"Training job started for {experiment_name} with config: {full_config}",
            )

        total_batch_size = cfg.batch_size * accelerator.num_processes * cfg.gradient_accumulation_steps
        total_train_steps = cfg.num_epochs * math.ceil(len(train_dataloader) / cfg.gradient_accumulation_steps)

        if accelerator.is_main_process:
            log.info("***** Running training *****")
            log.info(f"  Num examples = {len(train_dataloader)}")
            log.info(f"  Num Epochs = {cfg.num_epochs}")
            log.info(f"  Instantaneous batch size per device = {cfg.batch_size}")
            log.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
            log.info(f"  Steps per epoch = {num_update_steps_per_epoch}")
            log.info(f"  Gradient Accumulation steps = {cfg.gradient_accumulation_steps}")

        global_step = 0
        first_epoch = 0

        if cfg.resume_from_checkpoint:
            accelerator.load_state(cfg.resume_from_checkpoint)

        # Progress bar
        progress_bar = tqdm(
            range(global_step, total_train_steps),
            disable=not accelerator.is_local_main_process,
        )
        progress_bar.set_description("Steps")

        if cfg.profile:
            prof = accelerator.profile()
        else:
            prof = nullcontext()

        null_embedings = model.encode_prompt("")
        # model.text_encoder.to("cpu")  # no longer needed on gpu
        if cfg.export_only:
            cfg.num_epochs = 0
        with prof:
            for epoch in range(first_epoch, cfg.num_epochs):
                wrapped_model.train()  #
                train_loss = 0.0
                for step, batch in enumerate(train_dataloader):
                    with accelerator.accumulate(wrapped_model):
                        loss, loss_dict = wrapped_model(batch, null_embedings, vae_dtype, weight_dtype)

                        avg_loss = accelerator.gather(loss.repeat(cfg.batch_size)).mean()
                        train_loss += avg_loss.item() / cfg.gradient_accumulation_steps

                        # Backpropagate
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(model.trainable_params(), cfg.max_grad_norm)
                        optimizer.step()
                        lr_scheduler.step()
                        optimizer.zero_grad()
                        if cfg.profile:
                            prof.step()

                        # Checks if the accelerator has performed an optimization step behind the scenes
                        if accelerator.sync_gradients:
                            if cfg.use_ema:
                                ema.step(model.trainable_params())
                            progress_bar.update(1)
                            global_step += 1
                            accelerator.log(
                                {
                                    "train_loss": train_loss,
                                    "lr": lr_scheduler.get_last_lr()[0],
                                    **{f"loss_{k}": v for k, v in loss_dict.items()},
                                },
                                step=global_step,
                            )
                            train_loss = 0.0

                            logs = {
                                "step_loss": loss.detach().item(),
                                "lr": lr_scheduler.get_last_lr()[0],
                            }
                            progress_bar.set_postfix(**logs)

                            # ******** Checkpointing ********
                            if global_step % cfg.checkpointing_steps == 0:
                                accelerator.save_state()
                                log.info(f"Saved checkpoint to {output_dir}", main_process_only=True)

                            # ******** Validation ********
                            if global_step % cfg.validation_every == 0:
                                # TODO: model.set_eval()? (and then set_train() ofc)
                                log.info("***** Running validation *****", main_process_only=True)

                                if cfg.use_ema:
                                    ema.store(model.trainable_params())
                                    ema.copy_to(model.trainable_params())

                                with accelerator.main_process_first():
                                    pipeline = unwrap_model(model).get_pipeline(weight_dtype=weight_dtype)
                                pipeline.to(accelerator.device)
                                pipeline.set_progress_bar_config(disable=True)

                                with accelerator.autocast():
                                    self._validation_from_pipeline(
                                        pipeline,
                                        val_dataloader,
                                        dataset.image_size,
                                        accelerator,
                                        global_step,
                                        cfg.val_save_num,
                                        generator,
                                    )

                                if cfg.use_ema:
                                    ema.restore(model.trainable_params())

                                del pipeline
                                torch.cuda.empty_cache()

        # ******** SAVE MODEL ********
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            log.info("***** Saving model *****")
            if cfg.use_ema:
                ema.copy_to(model.trainable_params())

            pipeline = unwrap_model(model).get_pipeline()
            pipeline.to("cpu")
            export_dir = output_dir + "/model"
            os.makedirs(export_dir, exist_ok=True)
            if model.is_lora:
                # save a separate lora file, so that we can load it on top of the base model later (like a small diff)
                pipeline.save_lora_weights(export_dir + "/lora", model.unet_lora_patterns, model.vae_lora_patterns)
                # fuse and unload, so that we save a clean model without lora, but still with new finetuned weights
                pipeline.fuse_lora()
                pipeline.unload_lora_weights()
            pipeline.save_pretrained(export_dir)
            export_pipeline(export_dir, pipeline)

        # ******** FINAL FULL VALIDATION ********
        with accelerator.main_process_first():
            full_validation_dataloader = dataset.get_dataloader(
                split="val",
                batch_size=cfg.val_batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
            )

        full_validation_dataloader = accelerator.prepare(full_validation_dataloader)

        pipeline = unwrap_model(model).get_pipeline()
        pipeline.to(accelerator.device)
        pipeline.set_progress_bar_config(disable=True)

        self._validation_from_pipeline(
            pipeline,
            full_validation_dataloader,
            dataset.image_size,
            accelerator,
            global_step,
            cfg.val_save_num,
            generator,
        )

        accelerator.end_training()

    @torch.no_grad()
    def _validation_from_pipeline(
        self,
        pipeline,
        dataloader: torch.utils.data.DataLoader,
        resolution: Tuple[int, int],
        accelerator: Accelerator,
        logging_step: int,
        save_num: int,
        generator: torch.Generator,
    ):
        psnr = PeakSignalNoiseRatio().to(accelerator.device)
        psnr_base = PeakSignalNoiseRatio().to(accelerator.device)
        ssim = StructuralSimilarityIndexMeasure().to(accelerator.device)
        ssim_base = StructuralSimilarityIndexMeasure().to(accelerator.device)
        ssim_with_noisy = StructuralSimilarityIndexMeasure().to(accelerator.device)
        lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(accelerator.device)
        lpips_base = LearnedPerceptualImagePatchSimilarity(normalize=True).to(accelerator.device)

        image_indexes = torch.randint(0, len(dataloader), (save_num,))
        image_indexes = image_indexes.tolist()
        images_to_save = []

        # Transform to tensor
        val_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.unsqueeze(0)),
                transforms.CenterCrop(resolution),
                # transforms.Normalize([0.5], [0.5])
            ]
        )

        progress_bar = tqdm(
            range(len(dataloader)),
            disable=not accelerator.is_local_main_process,
        )
        progress_bar.set_description("Validation")

        for step, batch in enumerate(dataloader):
            gt_batch = (batch["gt"] + 1) / 2
            pred_batch = (batch["pred"] + 1) / 2
            batch_size = len(gt_batch)

            prompt = ["" for _ in range(batch_size)]

            edited_image = pipeline(
                prompt=prompt,
                image=pred_batch,
                generator=generator,
            ).images

            edited_tensor = torch.cat([val_transforms(img) for img in edited_image], dim=0).to(accelerator.device)

            assert edited_tensor.shape == gt_batch.shape

            # Compute metrics
            psnr_base.update(pred_batch, gt_batch)
            ssim_base.update(pred_batch, gt_batch)
            lpips_base.update(pred_batch, gt_batch)
            psnr.update(edited_tensor, gt_batch)
            ssim.update(edited_tensor, gt_batch)
            lpips.update(edited_tensor, gt_batch)
            ssim_with_noisy.update(edited_tensor, pred_batch)

            if step in image_indexes:
                # We use the batch["pred"] since the image_processor applies the denormalization
                pred_batch_ = pred_batch * 2 - 1
                pred_image = pipeline.image_processor.postprocess(pred_batch_, output_type="pil")[0]
                gt_image = pipeline.image_processor.postprocess(batch["gt"], output_type="pil")[0]
                images_to_save.append(
                    combine_images_side_by_side(gt_image, combine_images_side_by_side(pred_image, edited_image[0]))
                )

            progress_bar.update(1)

        # Gather metrics from all processes
        metrics = {
            "psnr": psnr.compute(),
            "ssim": ssim.compute(),
            "lpips": lpips.compute(),
            "psnr_base": psnr_base.compute(),
            "ssim_base": ssim_base.compute(),
            "lpips_base": lpips_base.compute(),
            "ssim_consistency": ssim_with_noisy.compute(),
        }

        # Calculate improvements
        metrics["psnr_improvement"] = metrics["psnr"] - metrics["psnr_base"]
        metrics["ssim_improvement"] = metrics["ssim"] - metrics["ssim_base"]
        metrics["lpips_improvement"] = metrics["lpips_base"] - metrics["lpips"]

        if accelerator.is_main_process:
            for tracker in accelerator.trackers:
                if tracker.name == "wandb":
                    images_to_save = [wandb.Image(img, caption="Validation image") for img in images_to_save]
                    metrics["validation_image"] = images_to_save
                    tracker.log(metrics, step=logging_step)

    def validation(self, model: BaseModel, dataset):
        model.sanity_check()

        dataloader = dataset.get_dataloader(
            split="val",
            batch_size=self.train_cfg.val_batch_size,
            shuffle=False,
            num_workers=self.train_cfg.num_workers,
            max_samples=self.train_cfg.val_max_frames,
        )

        accelerator = Accelerator(
            mixed_precision=self.train_cfg.mixed_precision,
        )

        pipeline = model.get_pipeline()

        # Create generator with a fixed seed for reproducibility
        generator = torch.Generator(device=accelerator.device)
        generator.manual_seed(self.train_cfg.seed if self.train_cfg.seed is not None else 0)

        self._validation_from_pipeline(
            pipeline,
            dataloader,
            dataset.image_size,
            accelerator,
            logging_step=0,  # Use 0 as default since this is standalone validation
            save_num=self.train_cfg.val_save_num,
            generator=generator,
        )
