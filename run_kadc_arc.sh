#!/bin/bash
# KADC ARC on a finished run (replay, no training): run_kadc_arc.sh [dataset] [seed] [kd: 0 | 1]
cd "$(dirname "$0")"
ds=${1:-cub200_224}; s=${2:-1993}; kd=${3:-0}
flag=${FLAG:-kadc_arc}; out=${OUT:-$flag}  # OUT: output/log name when EXTRA changes the method
if [ "$kd" = 1 ]; then tag=kb; gkd=1.0; gnorm=0.1; else tag=k; gkd=0; gnorm=0; fi
name=${tag}_$ds
ck=my_ckpt/kadc_$name; [ -f my_ckpt/$name/seed$s/task9.pt ] && ck=my_ckpt/$name
ulimit -n 65536
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
mkdir -p my_logs
${PY:-python} main_sldc.py --dataset=$ds --convnet_type=vit-b-p16-lora --use_auxiliary_data_enhancement "" \
  --use_linear_compensation 1 --use_weak_nonlinear_compensation 1 --gamma_kd=$gkd --gamma_norm=$gnorm --smart_defaults \
  --seed $s --kadc --$flag $EXTRA --replay_ckpt $ck --log_root my_logs/${out}_$name --out_dir my_run_out/$out/$name \
  > my_logs/${out}_${name}_s$s.out 2>&1
