#!/bin/bash
OUT=${1:-results/gpu_hours_runs.csv}
echo "job_id,gpus,sampler,seed,train_gpu_hours,elapsed_seconds,billed_gpu_hours" > $OUT
for f in $(grep -l "seed: [0-4]," logs/chestxray_[24]gpu_*.out); do
  id=$(awk '/Job ID/{print $3}' $f)
  g=$(grep -o "GPUs: [0-9]*" $f | awk '{print $2}')
  s=$(grep -o "sampler: [a-z]*" $f | awk '{print $2}')
  k=$(grep -o "seed: [0-9]*" $f | awk '{print $2}')
  t=$(grep -o "total_gpu_hours=[0-9.]*" $f | cut -d= -f2)
  e=$(sacct -j $id -X -n -P --format=ElapsedRaw)
  b=$(awk -v e=$e 'BEGIN{printf "%.4f", e*4/3600}')
  echo "$id,$g,$s,$k,$t,$e,$b" >> $OUT
done
awk -F, 'NR>1{t+=$5; b+=$7; n++} END{printf "%d runs, training GPU-hours: %.2f, billed GPU-hours: %.2f\n", n, t, b}' $OUT
