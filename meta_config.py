import argparse
import torch
import os

def str2bool(s):
    if s not in {'false', 'true'}:
        raise ValueError('Not a valid boolean string')
    return s == 'true'

parser = argparse.ArgumentParser(description='RS Models')

parser.add_argument('--seed', type=int, default=2024, help='seed')

parser.add_argument('--model', type=str, default='SASrec', help='model')

# dataset
parser.add_argument('--dataset', type=str, default='Games', help='dataset')
parser.add_argument('--max_interaction', type=int, default=50, help='Max interactions')
parser.add_argument('--min_interaction', type=int, default=5, help='Min interactions')
parser.add_argument('--noise', type=float, default=0.0, help='noise ratio')
parser.add_argument('--add_p', type=float, default=1.0, help='noise ratio')

# model
parser.add_argument('--out_dim', type=int, default=64, help='Output size of Adapter')

# experiment
parser.add_argument('--use_gpu', type=str2bool, default=True, help='training device')
parser.add_argument('--device', type=str, default='gpu', help='training device')
parser.add_argument('--device_id', type=str, default='3', help='device id for gpu')
parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
parser.add_argument('--test_batch_size', type=int, default=2048, help='Batch size')
parser.add_argument('--patience', type=int, default=60, help='patience for early stop')
parser.add_argument('--val_interval', type=int, default=20, help='Validation interval')
parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=1e-6, help='weight for L2 loss on basic models.')
parser.add_argument('--min_epochs', type=int, default=20, help='min epoch')
parser.add_argument('--n_epochs', type=int, default=60, help='max epoch')


parser.add_argument('--lambda_rank', type=float, default=0.5, help='weight for L2 loss on basic models.')
parser.add_argument('--max_rank', type=float, default=0.05, help='weight for L2 loss on basic models.')
parser.add_argument('--lambda_tra', type=float, default=0.1, help='weight for L2 loss on basic models.')
parser.add_argument('--lambda_reg', type=float, default=100.0, help='weight for L2 loss on basic models.')
parser.add_argument('--candidate_num', type=int, default=5, help='max epoch')

parser.add_argument('--rec_top_k', type=list, default=[10, 20], help='K in evaluation')


parser.add_argument('--argtype', type=str, default='crop', help='K in evaluation')
parser.add_argument('--rate', type=float, default=0.1, help='')

parser.add_argument('--method', type=str, default='AdaptiveSSL', help='')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

args.rate = float(args.rate)

if torch.cuda.is_available() and args.use_gpu:
    print('using gpu:{} to train the model'.format(args.device_id))
    args.device_id = list(range(torch.cuda.device_count()))
    args.device = torch.device("cuda")
else:
    args.device = torch.device("cpu")
    print('using cpu to train the model')


if args.dataset == "MIND":
    args.lr = 0.005
    args.weight_decay = 0.001
elif args.dataset == "Arts":
    args.lr = 0.001
    args.weight_decay = 0.0001
elif args.dataset == "Games":
    args.lr = 0.001
    args.weight_decay = 0.0001