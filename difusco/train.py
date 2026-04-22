"""The handler for training and evaluation."""

import os
from argparse import ArgumentParser

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.utilities import rank_zero_info


def arg_parser():
  parser = ArgumentParser(description='Train a DAG priority model or DAG priority diffusion model.')
  parser.add_argument('--task', type=str, required=True,
                      choices=['dag_priority', 'dag_priority_diffusion'])
  parser.add_argument('--storage_path', type=str, required=True)
  parser.add_argument('--training_split', type=str, default='data/dag_priority_synth/train.json')
  parser.add_argument('--validation_split', type=str, default='data/dag_priority_synth/val.json')
  parser.add_argument('--test_split', type=str, default='data/dag_priority_synth/test.json')
  parser.add_argument('--validation_examples', type=int, default=64)

  parser.add_argument('--batch_size', type=int, default=64)
  parser.add_argument('--num_epochs', type=int, default=50)
  parser.add_argument('--learning_rate', type=float, default=1e-4)
  parser.add_argument('--weight_decay', type=float, default=0.0)
  parser.add_argument('--lr_scheduler', type=str, default='constant')

  parser.add_argument('--num_workers', type=int, default=16)
  parser.add_argument('--fp16', action='store_true')

  parser.add_argument('--diffusion_type', type=str, default='gaussian', choices=['gaussian'])
  parser.add_argument('--diffusion_schedule', type=str, default='linear')
  parser.add_argument('--diffusion_steps', type=int, default=1000)
  parser.add_argument('--inference_diffusion_steps', type=int, default=1000)
  parser.add_argument('--inference_schedule', type=str, default='linear')
  parser.add_argument('--inference_trick', type=str, default="ddim")
  parser.add_argument('--sequential_sampling', type=int, default=1)
  parser.add_argument('--parallel_sampling', type=int, default=1)

  parser.add_argument('--n_layers', type=int, default=12)
  parser.add_argument('--hidden_dim', type=int, default=256)
  parser.add_argument('--dag_teacher_order_key', type=str, default='teacher_order')
  parser.add_argument('--dag_teacher_priority_key', type=str, default='teacher_priority')
  parser.add_argument('--dag_value_loss_weight', type=float, default=1.0)
  parser.add_argument('--dag_rank_loss_weight', type=float, default=1.0)
  parser.add_argument('--dag_precedence_loss_weight', type=float, default=0.1)
  parser.add_argument('--dag_precedence_margin', type=float, default=0.05)
  parser.add_argument('--dag_pairwise_sample_size', type=int, default=2048)
  parser.add_argument('--dag_train_teacher_mode', type=str, default='first',
                      choices=['first', 'random', 'min_loss'])
  parser.add_argument('--dag_best_of_k_samples', type=int, default=1)
  parser.add_argument('--dag_best_of_k_noise_std', type=float, default=0.0)
  parser.add_argument('--dag_best_of_k_seed', type=int, default=0)
  parser.add_argument('--dag_proposal_loss_weight', type=float, default=1.0)
  parser.add_argument('--dag_refine_with_proposal', action='store_true')
  parser.add_argument('--dag_refine_start_step', type=int, default=0)
  parser.add_argument('--dag_refine_noise_scale', type=float, default=1.0)
  parser.add_argument('--dag_skip_denoise', action='store_true')
  parser.add_argument('--dag_reward_loss_weight', type=float, default=0.0)
  parser.add_argument('--dag_reward_probe_noise', type=float, default=0.1)
  parser.add_argument('--dag_reward_guidance_scale', type=float, default=0.0)
  parser.add_argument('--dag_disable_diffusion_aux_losses', action='store_true')
  parser.add_argument('--dag_disable_diffusion_value_loss', action='store_true')

  parser.add_argument('--project_name', type=str, default='dag_priority')
  parser.add_argument('--wandb_entity', type=str, default=None)
  parser.add_argument('--wandb_logger_name', type=str, default=None)
  parser.add_argument('--disable_wandb', action='store_true')
  parser.add_argument('--csv_logger_version', type=str, default=None)
  parser.add_argument('--disable_csv_logger', action='store_true')
  parser.add_argument("--resume_id", type=str, default=None, help="Resume training on wandb.")
  parser.add_argument('--ckpt_path', type=str, default=None)
  parser.add_argument('--resume_weight_only', action='store_true')

  parser.add_argument('--do_train', action='store_true')
  parser.add_argument('--do_test', action='store_true')
  parser.add_argument('--do_valid_only', action='store_true')

  args = parser.parse_args()
  return args


def main(args):
  epochs = args.num_epochs
  project_name = args.project_name

  if args.task == 'dag_priority':
    from pl_dag_priority_model import DAGPriorityModel
    model_class = DAGPriorityModel
    saving_mode = 'min'
  elif args.task == 'dag_priority_diffusion':
    from pl_dag_priority_diffusion_model import DAGPriorityDiffusionModel
    model_class = DAGPriorityDiffusionModel
    saving_mode = 'min'
  else:
    raise NotImplementedError

  model = model_class(param_args=args)

  if args.disable_wandb:
    logger_name = args.wandb_logger_name or project_name
    logger_version = args.csv_logger_version or 'version_0'
    logger_dir = os.path.join(args.storage_path, 'models')
    if args.disable_csv_logger:
      logger = False
    else:
      logger = CSVLogger(
          save_dir=os.path.join(args.storage_path, 'models'),
          name=logger_name,
          version=args.csv_logger_version,
      )
      logger_version = logger.version
      logger_dir = logger.log_dir
  else:
    import wandb

    wandb_id = os.getenv("WANDB_RUN_ID") or wandb.util.generate_id()
    logger = WandbLogger(
        name=args.wandb_logger_name,
        project=project_name,
        entity=args.wandb_entity,
        save_dir=os.path.join(args.storage_path, f'models'),
        id=args.resume_id or wandb_id,
    )
    logger_name = logger.name
    logger_version = logger.version
    logger_dir = logger.save_dir
  rank_zero_info(f"Logging to {logger_dir}/{logger_name}/{logger_version}")

  checkpoint_callback = ModelCheckpoint(
      monitor='val/solved_cost', mode=saving_mode,
      save_top_k=3, save_last=True,
      dirpath=os.path.join(os.path.join(args.storage_path, 'models'),
                           logger_name,
                           str(logger_version),
                           'checkpoints'),
  )
  callbacks = [TQDMProgressBar(refresh_rate=20), checkpoint_callback]
  if logger:
    callbacks.append(LearningRateMonitor(logging_interval='step'))

  if torch.cuda.is_available():
    accelerator = "gpu"
    devices = torch.cuda.device_count()
  else:
    accelerator = "cpu"
    devices = 1

  strategy = DDPStrategy(static_graph=True) if devices and devices > 1 else "auto"

  trainer = Trainer(
      accelerator=accelerator,
      devices=devices,
      max_epochs=epochs,
      callbacks=callbacks,
      logger=logger,
      check_val_every_n_epoch=1,
      strategy=strategy,
      precision=16 if args.fp16 else 32,
  )

  rank_zero_info(
      f"{'-' * 100}\n"
      f"{str(model.model)}\n"
      f"{'-' * 100}\n"
  )

  ckpt_path = args.ckpt_path
  manual_final_ckpt_path = os.path.join(
      args.storage_path,
      'models',
      logger_name,
      str(logger_version),
      'checkpoints',
      'manual_final.ckpt',
  )

  if args.do_train:
    if args.resume_weight_only:
      model = model_class.load_from_checkpoint(ckpt_path, param_args=args)
      trainer.fit(model)
    else:
      trainer.fit(model, ckpt_path=ckpt_path)

    os.makedirs(os.path.dirname(manual_final_ckpt_path), exist_ok=True)
    trainer.save_checkpoint(manual_final_ckpt_path)

    if args.do_test:
      test_ckpt_path = checkpoint_callback.best_model_path
      if not test_ckpt_path or not os.path.exists(test_ckpt_path):
        test_ckpt_path = manual_final_ckpt_path
      trainer.test(ckpt_path=test_ckpt_path)

  elif args.do_test:
    trainer.validate(model, ckpt_path=ckpt_path)
    if not args.do_valid_only:
      trainer.test(model, ckpt_path=ckpt_path)
  if trainer.logger is not None:
    trainer.logger.finalize("success")


if __name__ == '__main__':
  args = arg_parser()
  main(args)
