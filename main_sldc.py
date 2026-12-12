import argparse
from trainer import train
from evaluator import test

# In[]
def main(args):
    args = vars(args)  # Converting argparse Namespace to a dict.
    if args['test_only']:
        test(args)
    else:
        train(args)

def set_smart_defaults(args):
    if args.smart_defaults:
        if args.dataset == 'cars196_224':
            args.init_cls = 20
            args.increment = 20
            args.epochs = 15

        elif args.dataset == 'imagenet-r':
            args.init_cls = 20
            args.increment = 20
            args.epochs = 10
        
        elif args.dataset == 'cifar100_224':
            args.init_cls = 10
            args.increment = 10     
            args.epochs = 5

        elif args.dataset == 'cub200_224':
            args.init_cls = 20
            args.increment = 20
            args.epochs = 15
    return args
# In[]
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "4"

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SLDC experiments unified management.')  
    
    # Basic options
    parser.add_argument('--test_only', default=False, action='store_true')
    parser.add_argument('--dataset', type=str, default='cars196_224', choices=['imagenet-r', 'cifar100_224', 'cub200_224', 'cars196_224'], help='Dataset to use')
    parser.add_argument('--smart_defaults', default=False, action='store_true')
    parser.add_argument('--prefix', type=str, default="original")
    
    # Memory parameters  
    parser.add_argument('--memory_size', type=int, default=0)
    parser.add_argument('--memory_per_class', type=int, default=0)
    parser.add_argument('--fixed_memory', default=False, action='store_true')
    parser.add_argument('--shuffle', default=True, action='store_true')
    
    # Class parameters
    parser.add_argument('--init_cls', type=int, default=20)
    parser.add_argument('--increment', type=int, default=20)
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='sldc')
    parser.add_argument('--convnet_type', type=str, default='vit-b-p16-lora-mae', choices=['vit-b-p16-lora-mocov3', 'vit-b-p16-lora', 'vit-b-p16-lora-mae'])
    parser.add_argument('--weight_decay', type=float, default=3e-5)
    parser.add_argument('--device', nargs='+', default=['0'])
    parser.add_argument('--lora_rank', type=int, default=4)
    
    # Training parameters
    parser.add_argument('--sce_a', type=float, default=0.5)
    parser.add_argument('--sce_b', type=float, default=0.5)
    parser.add_argument('--seed', nargs='+', type=int, default=[1993, 1996, 1997])
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--ca_epochs', type=int, default=5)
    parser.add_argument('--optimizer', type=str, default='adamw')
    # parser.add_argument('--optimizer', type=str, default='sgd')
    parser.add_argument('--lrate', type=float, default=1e-4)
    parser.add_argument('--head_scale', type=float, default=10.0)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--tune_classifier', default=True)
    parser.add_argument('--gamma_norm', default=0.1, type=float)
    parser.add_argument('--gamma_kd', type=float, default=1.0)
    parser.add_argument('--kd_type', type=str, default='feat')
    parser.add_argument('--only_lora', default=True, action='store_true')
    parser.add_argument('--user', type=str, default='null', choices=['null'])

    parser.add_argument('--use_linear_compensation', type=bool, default=False)
    parser.add_argument('--use_weak_nonlinear_compensation', type=bool, default=True)
    parser.add_argument('--use_mlp_compensation', type=bool, default=False)
    parser.add_argument('--gamma_1', type=float, default=1e-4)
    # parser.add_argument('--gamma_2', type=float, default=0.5)
    parser.add_argument('--gamma_2', type=float, default=0.5)
    parser.add_argument('--alpha_t', type=float, default=1.0)

    parser.add_argument('--use_auxiliary_data_enhancement', type=bool, default=True)
    parser.add_argument('--auxiliary_data_path', type=str, default="/data1/open_datasets/ImageNet-2012/train/")
    parser.add_argument('--auxiliary_data_size', type=int, default=1024)

    # LBR / reproduction options; the defaults keep the original code path
    parser.add_argument('--log_root', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--lbr', default=False, action='store_true')
    parser.add_argument('--stab_loss', type=str, default='kd', choices=['kd', 'trunk'])
    parser.add_argument('--gamma_trunk', type=float, default=1.0)
    parser.add_argument('--z_drop_ones', default=False, action='store_true')
    parser.add_argument('--max_tasks', type=int, default=None)
    parser.add_argument('--lbr_phase3', default=False, action='store_true')
    parser.add_argument('--replay_ckpt', type=str, default=None)
    parser.add_argument('--no_save_stats', default=False, action='store_true')
    parser.add_argument('--lbr_ca_s', type=float, default=1.0)
    parser.add_argument('--lbr_z_jitter', type=float, default=1.0)
    parser.add_argument('--lbr_f_recal', default=False, action='store_true')
    parser.add_argument('--lbr_hybrid', default=False, action='store_true')
    parser.add_argument('--lbr_k2k3', default=False, action='store_true')
    parser.add_argument('--kadc', default=False, action='store_true')
    parser.add_argument('--kadc_racf', action='store_true', help='with --kadc: recursive anchor-chain fusion (R-ACF) and its variants')
    parser.add_argument('--kadc_rf', action='store_true', help='with --kadc: recursive filter (RF, g = 1/2) and its closed-form precision-weighted extension')
    parser.add_argument('--kadc_rf_abl', action='store_true', help='with --kadc: ablations of the recursive filter (RF)')
    parser.add_argument('--rf_gamma', type=float, default=None, help='RF / ACF: fixed ridge gamma for every map instead of PRESS')
    parser.add_argument('--racf_lambda', type=float, default=0.5, help='R-ACF: shrinkage of the inverse-variance weight towards 0.5')
    parser.add_argument('--racf_B', type=int, default=20, help='R-ACF: bootstrap refits per task')
    parser.add_argument('--racf_sweep', action='store_true', help='R-ACF: also lambda = 0.25 and 0.75 (ablation)')
    parser.add_argument('--kadc_acf_abl', action='store_true', help='with --kadc: ACF ablations (components, gamma, w)')
    parser.add_argument('--kadc_b', action='store_true', help='with --kadc: ACF with the B1-B3 combinations')
    parser.add_argument('--kadc_b_lite', action='store_true', help='with --kadc_b: only b3 and b3_anc')
    parser.add_argument('--kadc_b_base', action='store_true', help='with --kadc_b: baselines SDC, LDC and B3 on the SLDC maps')
    parser.add_argument('--kadc_m2', action='store_true', help='with --kadc: ACF with the M2 weighted anchor')
    parser.add_argument('--kadc_m1', action='store_true', help='with --kadc: ACF + M1 chain-residual anchor')
    parser.add_argument('--kadc_acf', action='store_true', help='with --kadc: anchor-chain fusion, w = 0.5, no LOCO')
    parser.add_argument('--kadc_arcg', action='store_true', help='with --kadc: ARC with the residual gate, no LOCO')
    parser.add_argument('--kadc_arc', action='store_true', help='with --kadc: ARC (anchor, resurrection, chain)')
    parser.add_argument('--kadc_kf2', action='store_true', help='with --kadc: keyframe transport, stage-2 candidates')
    parser.add_argument('--kadc_kf', action='store_true', help='with --kadc: keyframe transport (paths through every snapshot)')
    parser.add_argument('--kadc_x1', action='store_true', help='with --kadc: weights of the chain / anchor mixture')
    parser.add_argument('--kadc_t2', action='store_true', help='with --kadc: C3 and the LOCO rule')
    parser.add_argument('--kadc_t1', action='store_true', help='with --kadc: T1 decomposition tables only')

    args = parser.parse_args()
    args = set_smart_defaults(args)  # Apply smart defaults
    main(args)