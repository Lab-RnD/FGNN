import math
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold
from time import time
from fgnn import FGNN
import argparse
import os

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

def listI(v):
    v=v.split(',')
    v=[int(_.strip('[]')) for _ in v]

    return v


def listF(v):
    v=v.split(',')
    v=[float(_.strip('[]')) for _ in v]

    return v

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--is_save', action='store_true') 
    parser.add_argument('--greater_is_better', action='store_true', help='early stop criterion')
    parser.add_argument('--has_residual', action='store_true', help='add residual')

    parser.add_argument('--blocks', type=int, default=2, help='blocks')
    parser.add_argument('--block_shape', type=listI, default=[16,16], help='block_shape')
    parser.add_argument('--heads', type=int, default=2, help='heads')
    parser.add_argument('--embedding_size', type=int, default=16)

    parser.add_argument('--dropout_keep_prob', type=listF, default=[1, 1, 0.5]) 
    parser.add_argument('--epoch', type=int, default=2) 
    parser.add_argument('--batch_size', type=int, default=1024) 
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--optimizer_type', type=str, default='adam') 
    parser.add_argument('--l2_reg', type=float, default=0.0) 
    parser.add_argument('--random_seed', type=int, default=2026) 
    parser.add_argument('--save_path', type=str, default='./model/') 
    parser.add_argument('--field_size', type=int, default=23, help='field_size') 
    parser.add_argument('--loss_type', type=str, default='logloss')
    parser.add_argument('--verbose', type=int, default=1)
    parser.add_argument('--run_times', type=int, default=3,help='eliminate errors by multiple times')
    parser.add_argument('--deep_layers', type=listI, default=None, help='deep_layers')
    parser.add_argument('--batch_norm', type=int, default=0)
    parser.add_argument('--batch_norm_decay', type=float, default=0.995)
    parser.add_argument('--data', type=str, help='dataset name')
    parser.add_argument('--data_path', type=str, help='datapath folder')
    return parser.parse_args()

def _run_(args, file_name, run_cnt):
    print('Train _run_')

    path_prefix = os.path.join(args.data_path, args.data) 
    print(f"Train Path: {path_prefix}")

    feature_size = np.load(path_prefix + '/feature_size.npy')[0]
    print(f"Train Feature Size: {feature_size}")

    model = FGNN(args=args, feature_size=feature_size, run_cnt=run_cnt)
    print('Train FGNN')

    Xi_valid = np.load(path_prefix + '/part2/' + file_name[0])
    Xv_valid = np.load(path_prefix + '/part2/' + file_name[1])
    y_valid = np.load(path_prefix + '/part2/' + file_name[2])
    print('Train Part2 Load - Valid')

    is_continue = True
    for k in range(model.epoch):
        if not is_continue:            
            print('Train Early Stop at epoch [%d]' % (k+1))
            break
        file_count = 0
        time_epoch = 0
        for j in range(3, 11):
            if not is_continue:        
                print('Train Early Stop at epoch [%d] file [%d]' % (k+1, j))
                break
            file_count += 1
            Xi_train = np.load(path_prefix + '/part' + str(j) + '/' + file_name[0])
            Xv_train = np.load(path_prefix + '/part' + str(j) + '/' + file_name[1])
            y_train = np.load(path_prefix + '/part' + str(j) + '/' + file_name[2])

            print('Train epoch [%d] file [%d]' % (k+1, j))           
            t1 = time()
            print('Train epoch [%d] file [%d] >  Time' % (k+1, j))           
            is_continue = model.fit_once(Xi_train, Xv_train, y_train, k+1, file_count,
                      Xi_valid, Xv_valid, y_valid, early_stopping=True)
            print('Train epoch [%d] file [%d] >  fit_once' % (k+1, j))   
            time_epoch += time() - t1
            print('Train epoch [%d] file [%d] = Time [%d]' % (k+1, j, time_epoch))     

        print('Train epoch [%d] time [%d]' % (k+1, time_epoch))  
  
    print('Train Model Test')
    Xi_test = np.load(path_prefix + '/part1/' + file_name[0])
    Xv_test = np.load(path_prefix + '/part1/' + file_name[1])
    y_test = np.load(path_prefix + '/part1/' + file_name[2])

    model.restore()
    print('Train Model Restored')

    test_result, test_loss = model.evaluate(Xi_test, Xv_test, y_test)
    print("Train Model Evaluate Result [%.4lf], Logloss [%.4lf]" % (test_result, test_loss))
    return test_result, test_loss

if __name__ == "__main__":
    args = parse_args()
    print(args.__dict__)
    print('----------------------------------------------------')
    print(f"Train __main__ Dataset [{args.data}]")
    
    if args.data in ['Avazu']:
        file_name = ['train_i.npy', 'train_x.npy', 'train_y.npy']
    elif args.data in ['Criteo']:
        file_name = ['train_i.npy', 'train_x2.npy', 'train_y.npy']
   
    test_auc = []
    test_log = []
   
    print('Train __main__ run_times [%d]' % (args.run_times))
  
    for i in range(1, args.run_times + 1):
        test_result, test_loss = _run_(args, file_name, i)
        test_auc.append(test_result)
        test_log.append(test_loss)

    print('Train __main__ AUC')
    print('  Test:', test_auc)
    print('  AVG :', sum(test_auc)/len(test_auc))

    print('Train __main__ LOGLOSS')
    print('  Test:', test_log)
    print('  AVG :', sum(test_log)/len(test_log))

    print('----------------------------------------------------')