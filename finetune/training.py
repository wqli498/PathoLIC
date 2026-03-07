import os
import sys
from pathlib import Path

# For convinience
this_file_dir = Path(__file__).resolve().parent
sys.path.append(str(this_file_dir.parent))

import time
import wandb
import torch
import numpy as np
import torch.utils.tensorboard as tensorboard

from gigapath.classification_head import get_model
from metrics import calculate_metrics_with_task_cfg
from utils import (get_optimizer, get_loss_function, \
                  Monitor_Score, get_records_array,
                  log_writer, adjust_learning_rate)
import h5py
from wsi_core.wsi_utils import save_hdf5
from tqdm import tqdm


def train(dataloader, fold, args):
    train_loader, val_loader, test_loader = dataloader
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

    # set up the model
    model = get_model(**vars(args))
    model = model.to(args.device)
    # set up the optimizer
    optimizer = get_optimizer(args, model)
    # set up the loss function
    loss_fn = get_loss_function(args.task_config)
    # set up the monitor
    monitor = Monitor_Score()
    # set up the fp16 scaler
    fp16_scaler = None
    if args.fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()
        print('Using fp16 training')

    print('Training on {} samples'.format(len(train_loader.dataset)))
    print('Validating on {} samples'.format(len(val_loader.dataset))) if val_loader is not None else None
    print('Testing on {} samples'.format(len(test_loader.dataset))) if test_loader is not None else None
    print('Training starts!')

    # test evaluate function
    # val_records = evaluate(val_loader, model, fp16_scaler, loss_fn, 0, args)

    val_records, test_records = None, None
    merged_test_dict = {}
    merged_val_dict = {}
    merged_dict = {}
    for i in range(args.epochs):
        print('Epoch: {}'.format(i))
        train_records = train_one_epoch(train_loader, model, fp16_scaler, optimizer, loss_fn, i, fold, args)

        if val_loader is not None:
            test_records = evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test')
            val_records = evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val')
            # if val_records is None:
            #     val_records = evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val')
            #     for key, value in val_records.items():
            #         merged_val_dict[key] = []
            # new_dict = evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val')
            # for key, value in new_dict.items():
            #     merged_val_dict[key].append(value)
                # for key in val_records:
                #     if key in evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val'):
                #         val_records[key].extend(evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val')[key])
        else:
            test_records.update(evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test'))
            val_records.update(evaluate(val_loader, model, fp16_scaler, loss_fn, i, args, mode='val'))
            # update the writer for train and val
            log_dict = {'train_' + k: v for k, v in train_records.items() if 'prob' not in k and 'label' not in k}
            log_dict.update({'val_' + k: v for k, v in val_records.items() if 'prob' not in k and 'label' not in k})
            log_writer(log_dict, i, args.report_to, writer)
            # update the monitor scores
            scores = val_records['macro_auroc']

        if args.model_select == 'val' and val_loader is not None:
            monitor(scores, model, ckpt_name=os.path.join(args.save_dir, 'fold_' + str(fold), "checkpoint.pt"))
        # elif args.model_select == 'last_epoch' and i == args.epochs - 1:
        elif args.model_select == 'last_epoch':
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'fold_' + str(fold), "checkpoint.pt"))

        # load model for test
        model.load_state_dict(torch.load(os.path.join(args.save_dir, 'fold_' + str(fold), "checkpoint.pt")))
        # test the model
        # test_records = evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test')
        if test_records is None:
            test_records = evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test')
            # for key, value in test_records.items():
            #     merged_test_dict[key] = []
        # new_dict = evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test')
        # for key, value in new_dict.items():
            # merged_test_dict[key].append(value)
            # for key in test_records:
            #     if key in evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test'):
            #         val_records[key].extend(evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test')[key])
        else:
            test_records.update(evaluate(test_loader, model, fp16_scaler, loss_fn, i, args, mode='test'))
        # val_records = merged_val_dict
        # test_records = merged_test_dict

        # update the writer for test
        log_dict = {'test_' + k: v for k, v in test_records.items() if 'prob' not in k and 'label' not in k}
        log_writer(log_dict, fold, args.report_to, writer)
        wandb.finish() if "wandb" in args.report_to else None
        records = {'val': val_records, 'test': test_records}
        for record_ in records:
            for key in records[record_]:
                if 'prob' in key or 'label' in key:
                    continue
                key_ = record_ + '_' + key
                if key_ not in merged_dict:
                    merged_dict[key_] = []
                merged_dict[key_].append(records[record_][key])
    # for key_, value_ in merged_dict.items():
    #     print(key_, value_)
    # for key in val_records:
    #     if isinstance(val_records[key][0], np.ndarray):
    #         val_records[key] = np.concatenate(val_records[key], axis=0)
    #     else:
    #         # 对于标量类型，保留为列表（或可以根据需求处理，如计算平均）
    #         val_records[key] = np.array(val_records[key])
    # for key in test_records:
    #     if isinstance(test_records[key][0], np.ndarray):
    #         test_records[key] = np.concatenate(test_records[key], axis=0)
    #     else:
    #         # 对于标量类型，保留为列表（或可以根据需求处理，如计算平均）
    #         test_records[key] = np.array(test_records[key])
    return val_records, test_records, merged_dict


def train_one_epoch(train_loader, model, fp16_scaler, optimizer, loss_fn, epoch, fold, args):
    model.train()
    # set the start time
    start_time = time.time()

    # monitoring sequence length
    seq_len = 0

    # setup the records
    records = get_records_array(len(train_loader), args.n_classes)
    # atten_scores_save_dir = os.path.join(args.save_dir, 'fold_' + str(fold), 'atten_scores')
    # os.makedirs(atten_scores_save_dir, exist_ok=True)
    # atten_scores_dict = {
    #     'slide_ids': [],
    #     'attention_scores': []
    # }
    for batch_idx, batch in tqdm(enumerate(train_loader)):
        # we use a per iteration lr scheduler
        if batch_idx % args.gc == 0 and args.lr_scheduler == 'cosine':
            adjust_learning_rate(optimizer, batch_idx / len(train_loader) + epoch, args)

        # load the batch and transform this batch
        images, img_coords, label = batch['imgs'], batch['coords'], batch['labels']
        images = images.to(args.device, non_blocking=True)
        img_coords = img_coords.to(args.device, non_blocking=True)
        label = label.to(args.device, non_blocking=True).long()

        # add the sequence length
        seq_len += images.shape[1]

        with torch.cuda.amp.autocast(dtype=torch.float16 if args.fp16 else torch.float32):

            # get the logits
            logits = model(images, img_coords)
            # logits, attn_scores = model(images, img_coords)
            # atten_scores_dict['slide_ids'].append(batch['slide_id'])
            # atten_scores_dict['attention_scores'].append(attn_scores.detach().cpu().numpy())
            # get the loss
            if isinstance(loss_fn, torch.nn.BCEWithLogitsLoss):
                label = label.squeeze(-1).float()
            else:
                label = label.squeeze(-1).long()
            loss = loss_fn(logits, label)
            loss /= args.gc

            if fp16_scaler is None:
                loss.backward()
                # update the parameters with gradient accumulation
                if (batch_idx + 1) % args.gc == 0:
                    optimizer.step()
                    optimizer.zero_grad()
            else:
                fp16_scaler.scale(loss).backward()
                # update the parameters with gradient accumulation
                if (batch_idx + 1) % args.gc == 0:
                    fp16_scaler.step(optimizer)
                    fp16_scaler.update()
                    optimizer.zero_grad()

        # update the records
        records['loss'] += loss.item() * args.gc

        if (batch_idx + 1) % 20 == 0:
            time_per_it = (time.time() - start_time) / (batch_idx + 1)
            print('Epoch: {}, Batch: {}, Loss: {:.4f}, LR: {:.4f}, Time: {:.4f} sec/it, Seq len: {:.1f}, Slide ID: {}' \
                  .format(epoch, batch_idx, records['loss']/batch_idx, optimizer.param_groups[0]['lr'], time_per_it, \
                          seq_len/(batch_idx+1), batch['slide_id'][-1] if 'slide_id' in batch else 'None'))
    # save_dict_to_hdf5(os.path.join(atten_scores_save_dir,  rf'train_attn_scores.h5'), atten_scores_dict)
    records['loss'] = records['loss'] / len(train_loader)
    print('Epoch: {}, Loss: {:.4f}'.format(epoch, loss))
    return records


def evaluate(loader, model, fp16_scaler, loss_fn, epoch, args, mode):
    model.eval()

    # set the evaluation records
    records = get_records_array(len(loader), args.n_classes)
    # get the task setting
    task_setting = args.task_config.get('setting', 'multi_class')
    atten_scores_save_dir = os.path.join(args.save_dir, 'atten_scores')
    os.makedirs(atten_scores_save_dir, exist_ok=True)
    # atten_scores_dict = {
    #     'slide_ids': [],
    #     'attention_scores': []
    # }
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # load the batch and transform this batch
            images, img_coords, label = batch['imgs'], batch['coords'], batch['labels']
            images = images.to(args.device, non_blocking=True)
            img_coords = img_coords.to(args.device, non_blocking=True)
            label = label.to(args.device, non_blocking=True).long()

            with torch.cuda.amp.autocast(fp16_scaler is not None, dtype=torch.float16):
                # get the logits
                logits = model(images, img_coords)
                # logits, attn_scores = model(images, img_coords)
                # atten_scores_dict['slide_ids'].append(batch['slide_id'])
                # atten_scores_dict['attention_scores'].append(attn_scores.detach().cpu().numpy())
                # get the loss
                if isinstance(loss_fn, torch.nn.BCEWithLogitsLoss):
                    label = label.squeeze(-1).float()
                else:
                    label = label.squeeze(-1).long()
                loss = loss_fn(logits, label)

            # update the records
            records['loss'] += loss.item()
            if task_setting == 'multi_label':
                Y_prob = torch.sigmoid(logits)
                records['prob'][batch_idx] = Y_prob.cpu().numpy()
                records['label'][batch_idx] = label.cpu().numpy()
            elif task_setting == 'multi_class' or task_setting == 'binary':
                Y_prob = torch.softmax(logits, dim=1).cpu()
                records['prob'][batch_idx] = Y_prob.numpy()
                # convert label to one-hot
                label_ = torch.zeros_like(Y_prob).scatter_(1, label.cpu().unsqueeze(1), 1)
                records['label'][batch_idx] = label_.numpy()
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"[Batch {batch_idx}] Found NaN or Inf in logits!")
                print("logits:", logits)
                print("input shape:", input.shape if 'input' in locals() else "N/A")
                print("label:", label)
                print('slide_id', batch['slide_id'])
                imgs = batch['imgs']
                if torch.isnan(imgs).any() or torch.isinf(imgs).any():
                    print(f"[Batch {batch_idx}] Input imgs contain NaN or Inf!")
                    print("Min:", imgs.min().item(), "Max:", imgs.max().item())
                if torch.isnan(Y_prob).any() or torch.isinf(Y_prob).any():
                    print("probs:", Y_prob)
                    print("labels:", label_)
                    print("NaN in probs:", np.isnan(Y_prob).sum())
                    print("NaN in labels:", np.isnan(label_).sum())

    # save_dict_to_hdf5(os.path.join(atten_scores_save_dir, rf'{mode}_atten_scores.h5'), atten_scores_dict)
    records.update(calculate_metrics_with_task_cfg(records['prob'], records['label'], args.task_config))
    records['loss'] = records['loss'] / len(loader)

    if task_setting == 'multi_label':
        info = 'Epoch: {}, Loss: {:.4f}, Micro AUROC: {:.4f}, Macro AUROC: {:.4f}, Micro AUPRC: {:.4f}, Macro AUPRC: {:.4f}'.format(epoch, records['loss'], records['micro_auroc'], records['macro_auroc'], records['micro_auprc'], records['macro_auprc'])
    else:
        info = 'Epoch: {}, Loss: {:.4f}, AUROC: {:.4f}, ACC: {:.4f}, BACC: {:.4f}'.format(epoch, records['loss'], records['macro_auroc'], records['acc'], records['bacc'])
        for metric in args.task_config.get('add_metrics', []):
            info += ', {}: {:.4f}'.format(metric, records[metric])
    print(mode, info)
    return records


def save_dict_to_hdf5(filename, data_dict):
    with h5py.File(filename, 'w') as f:
        # 保存 slide_ids 到固定长度的字符串数据集
        f.create_dataset('slide_ids', data=np.string_(data_dict['slide_ids']))

        # 创建可变长度的 attention_scores 数据集
        dt = h5py.special_dtype(vlen=np.float32)  # 定义可变长度浮点数类型
        att_scores_dataset = f.create_dataset('attention_scores', (len(data_dict['attention_scores']),), dtype=dt)

        # 依次写入 attention scores
        for i, score in enumerate(data_dict['attention_scores']):
            att_scores_dataset[i] = score  # 支持每个 score 不同长度