import os
import torch
import pandas as pd
import numpy as np

from training import train, evaluate
from params import get_finetune_params
from task_configs.utils import load_task_config
from utils import seed_torch, get_exp_code, get_splits, get_loader, save_obj
from datasets.slide_datatset import SlideDataset
from clam_dataset_modules.dataset_generic import Generic_MIL_Dataset
import sys
from pathlib import Path

# For convinience
this_file_dir = Path(__file__).resolve().parent
sys.path.append(str(this_file_dir.parent))

import time
import wandb
import torch
import torch.utils.tensorboard as tensorboard
from gigapath.classification_head import get_model
from metrics import calculate_metrics_with_task_cfg
from utils import (get_optimizer, get_loss_function, \
                  Monitor_Score, get_records_array,
                  log_writer, adjust_learning_rate)


if __name__ == '__main__':
    args = get_finetune_params()
    # set up the results dictionary
    results = {}
    for fold in range(args.folds):
        DatasetClass = SlideDataset
        dataset = pd.read_csv(args.dataset_csv)  # read the dataset csv file
        # set up the model
        model = get_model(**vars(args))
        # model.load_state_dict(torch.load(os.path.join(args.save_dir, 'fold_' + str(fold), "checkpoint.pt"), strict=True))
        model = model.to(args.device)

        # set up the optimizer
        optimizer = get_optimizer(args, model)
        epoch = args.epochs - 1
        loss_fn = get_loss_function(args.task_config)

        fp16_scaler = None

        if args.fp16:
            fp16_scaler = torch.cuda.amp.GradScaler()
            print('Using fp16 training')
        # set up the writer
        writer_dir = os.path.join(args.save_dir, f'fold_{fold}', 'tensorboard')
        if not os.path.isdir(writer_dir):
            os.makedirs(writer_dir, exist_ok=True)
        # set up the writer
        writer = tensorboard.SummaryWriter(writer_dir, flush_secs=15)
        # set up writer
        if "wandb" in args.report_to:
            wandb.init(
                project=args.exp_code,
                name=args.exp_code + '_fold_' + str(fold),
                id='fold_' + str(fold),
                tags=[],
                config=vars(args),
            )
            writer = wandb
        elif "tensorboard" in args.report_to:
            writer = tensorboard.SummaryWriter(writer_dir, flush_secs=15)
        train_splits, val_splits, test_splits = get_splits(dataset, fold=fold, split_dir=args.split_dir, **vars(args))
        train_data, val_data, test_data = DatasetClass(dataset, args.train_root_path, train_splits, args.task_config,
                                                       split_key=args.split_key) \
            , DatasetClass(dataset, args.val_root_path, val_splits, args.task_config, split_key=args.split_key) if len(
            val_splits) > 0 else None \
            , DatasetClass(dataset, args.test_root_path, test_splits, args.task_config,
                           split_key=args.split_key) if len(test_splits) > 0 else None
        train_loader, val_loader, test_loader = get_loader(train_data, val_data, test_data, **vars(args))
        test_records = evaluate(test_loader, model, fp16_scaler, loss_fn, epoch, args, mode='test')
        # update the writer for test
        log_dict = {'test_' + k: v for k, v in test_records.items() if 'prob' not in k and 'label' not in k}
        log_writer(log_dict, fold, args.report_to, writer)
        wandb.finish() if "wandb" in args.report_to else None
        records = {'test': test_records}
        for record_ in records:
            for key in records[record_]:
                if 'prob' in key or 'label' in key:
                    continue
                key_ = record_ + '_' + key
                if key_ not in results:
                    results[key_] = []
                results[key_].append(records[record_][key])

        # save the results into a csv file
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(args.save_dir, 'summary.csv'), index=False)