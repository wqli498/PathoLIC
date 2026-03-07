import os
import torch
import pandas as pd
import numpy as np
from wandb.old.summary import h5py

from training import train
from params import get_finetune_params
from task_configs.utils import load_task_config
from utils import seed_torch, get_exp_code, get_splits, get_loader, save_obj
from datasets.slide_datatset import SlideDataset
from clam_dataset_modules.dataset_generic import Generic_MIL_Dataset
from glob import glob
import h5py
from clam_utils.file_utils import save_hdf5
from logger import setup_logger

if __name__ == '__main__':
    args = get_finetune_params()
    print(args)
    # for mode in ['train', 'val', 'test']:
    #     original_dir = f'/public/home/liwq2024/save/BRCA_sample/{mode}/patches/ProvGigapath_features/h5_files/'
    #     dest_dir = f'/public/home/liwq2024/save/BRCA_sample/{mode}/patches/ProvGigapath_features/cls_h5_files/'
    #     os.makedirs(dest_dir, exist_ok=True)
    #     original_folder = glob(original_dir + '*.h5')
    #     for filename in original_folder:
    #         print(filename)
    #         with h5py.File(filename, 'r') as file:
    #             features = file['whole_features'][:][:, 0]
    #             coords = file['coords'][:]
    #             print('features size: ', features.shape)
    #             print('coordinates size: ', coords.shape)
    #         filename = filename.split('/')[-1]
    #         dest_name = dest_dir + filename
    #         print(dest_name)
    #         save_hdf5(dest_name, {'features': features, 'coords': coords}, attr_dict=None, mode='w')


    # set the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device

    # set the random seed
    seed_torch(device, args.seed)

    # load the task configuration
    print('Loading task configuration from: {}'.format(args.task_cfg_path))
    args.task_config = load_task_config(args.task_cfg_path)
    print(args.task_config)
    args.task = args.task_config.get('name', 'task')
    
    # set the experiment save directory
    args.save_dir = os.path.join(args.save_dir, args.task, args.exp_name)
    args.model_code, args.task_code, args.exp_code = get_exp_code(args)  # get the experiment code
    args.save_dir = os.path.join(args.save_dir, args.exp_code)
    os.makedirs(args.save_dir, exist_ok=True)
    print('Experiment code: {}'.format(args.exp_code))
    print('Setting save directory: {}'.format(args.save_dir))

    # set the learning rate
    eff_batch_size = args.batch_size * args.gc
    if args.lr is None or args.lr < 0:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.gc)
    print("effective batch size: %d" % eff_batch_size)

    # set the split key
    if args.pat_strat:
        args.split_key = 'pat_id'
    else:
        args.split_key = 'slide_id'

    # set up the dataset
    args.split_dir = os.path.join(args.split_dir, args.task_code) if not args.pre_split_dir else args.pre_split_dir
    os.makedirs(args.split_dir, exist_ok=True)
    print('Setting split directory: {}'.format(args.split_dir))
    dataset = pd.read_csv(args.dataset_csv)  # read the dataset csv file

    # use the slide dataset
    DatasetClass = SlideDataset

    # set up the results dictionary
    results = {}

    # start cross validation
    for fold in range(args.folds):
        # set up the fold directory
        save_dir = os.path.join(args.save_dir, f'fold_{fold}')
        os.makedirs(save_dir, exist_ok=True)
        # get the splits
        print('split dir-------', args.split_dir)
        train_splits, val_splits, test_splits = get_splits(dataset, fold=fold, **vars(args))
        print('train splits', len(train_splits), train_splits)
        print('val splits', len(val_splits), val_splits)
        print('test splits', len(test_splits), test_splits)
        # instantiate the dataset
        # train_data = Generic_MIL_Dataset(csv_path=args.dataset_csv,
        #                               data_dir=args.train_root_path,
        #                               shuffle=False,
        #                               seed=args.seed,
        #                               print_info=True,
        #                               label_dict=args.task_config.get('label_dict', {}),
        #                               patient_strat=False,
        #                               ignore=[])
        # val_data = Generic_MIL_Dataset(csv_path=args.dataset_csv,
        #                               data_dir=args.val_root_path,
        #                               shuffle=False,
        #                               seed=args.seed,
        #                               print_info=True,
        #                               label_dict=args.task_config.get('label_dict', {}),
        #                               patient_strat=False,
        #                               ignore=[])
        # test_data = Generic_MIL_Dataset(csv_path=args.dataset_csv,
        #                               data_dir=args.test_root_path,
        #                               shuffle=False,
        #                               seed=args.seed,
        #                               print_info=True,
        #                               label_dict=args.task_config.get('label_dict', {}),
        #                               patient_strat=False,
        #                               ignore=[])


        train_data, val_data, test_data = DatasetClass(dataset, args.train_root_path, train_splits, args.task_config, split_key=args.split_key) \
                                        , DatasetClass(dataset, args.val_root_path, val_splits, args.task_config, split_key=args.split_key) if len(val_splits) > 0 else None \
                                        , DatasetClass(dataset, args.test_root_path, test_splits, args.task_config, split_key=args.split_key) if len(test_splits) > 0 else None
        print('num of train data', len(train_data))
        print('num of val data', len(val_data))
        print('num of test data', len(test_data))
        args.n_classes = train_data.n_classes  # get the number of classes
        # get the dataloader
        train_loader, val_loader, test_loader = get_loader(train_data, val_data, test_data, **vars(args))
        # start training
        val_records, test_records, merged_dict = train((train_loader, val_loader, test_loader), fold, args)

        # update the results
        records = {'val': val_records, 'test': test_records}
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
    results_df1 = pd.DataFrame(merged_dict)
    results_df1.to_csv(os.path.join(args.save_dir, 'summary_all.csv'), index=False)

    # print the results, mean and std
    for key in results_df.columns:
        print('{}: {:.4f} +- {:.4f}'.format(key, np.mean(results_df[key]), np.std(results_df[key])))
    print('Results saved in: {}'.format(os.path.join(args.save_dir, 'summary.csv')))
    print('Done!')
