cd "$(dirname "${BASH_SOURCE[0]}")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; unset LD_LIBRARY_PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-5} NCORE_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=NO
export JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false NCORE_DEVICE=cuda NCORE_LORA_RANK=64
export NGCM_CHECKPOINT=models/neuralgcm/stochastic_evap_2_8_deg.pkl NCORE_DATA=data/era5_1p5_l12_np_daily NGCM_CACHE=runs/ngcm_starts
export PYTHONPATH=$PWD
# the truth: ERA5 at 12 UTC, not the daily mean (12-24). Years 1980-2011, 2016, 2017; a start day of another year stops with an error
export NCORE_SIX=${NCORE_SIX:-data/era5_1p5_6h/kaiday}
