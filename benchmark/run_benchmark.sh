#!/usr/bin/env bash

set -e
export DEVICE=${DEVICE:-"cuda"} # cuda, rocm
export CONFIG=${CONFIG:-"sample_configs/run_every_batchxseqlen.yaml"}
script_dir=$(cd "$(dirname "$0")"; pwd)

pushd "$script_dir"
echo "DIR: $(pwd)"
echo "DEVICE: ${DEVICE}"
echo "CONFIG: ${CONFIG}"

mkdir -p .cache

if [ -z $VIRTUAL_ENV ]; then
    read -p "This is not a virtual env, do you want to continue?[Y/n] " continue
    if [[ $continue != "Y" && $continue != "y" ]]; then
        exit 1
    fi
fi

python3 -m pip install -r requirements.txt
python3 -m pip install -r "requirements_${DEVICE}.txt"

if [[ $DEVICE == "rocm" ]]; then
    export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
fi

export cache_dir=${script_dir}/.cache
python3 run_bench.py --config ${CONFIG}

popd # $script_dir
