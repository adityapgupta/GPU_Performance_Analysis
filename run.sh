#!/usr/bin/env bash
set -euo pipefail

echo "RUN THIS AGAIN TO RESUME FROM LAST KILLED TASK!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"

#gpus=("a100-80" "a100-40" "h100-96" "h200-141")
gpus=("h200-141")

dirs=("baseline" "dd_1" "dd_2" "dd_3")

for dir in "${dirs[@]}"; do
    cd $dir
    for gpu in "${gpus[@]}"; do
    	    result_dir="${gpu}_results"
	    nohup \
		    srun --gpus=$gpu --cpus-per-task=48 --mem=128G --time=03:00:00 \
			bash -c "hostname && ./run.sh \
				--output '$result_dir' \
				--cache-dir '$result_dir/cache' \
				--epochs 3 --tokens-per-epoch 1048576" \
	    >> run_$gpu.log 2>&1 &
    done
    cd ..
done
