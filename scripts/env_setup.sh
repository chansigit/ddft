#!/bin/bash
# Environment setup for HPC compute nodes
# Source this before running any experiments

ml --force purge
ml devel math system physics biology chemistry openssl/3.0.7 libgit2/1.9.1 git/2.45.1 gh/2.76.2 gdb/8.2.1 gcc/14.2.0 gcc/10.3.0 binutils/2.45 cmake/3.31.4 imagemagick/7.1.1-43 harfbuzz/1.4.8 udunits/2.2.26 gdal/3.10.2 geos/3.13.1 fribidi/1.0.12
ml netcdf/4.8.1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CC=$(which gcc)
export CXX=$(which g++)
ml cuda/12.4.0 nvtop nodejs/25.3.0 rust/1.90.0 R/4.4.2 python/3.12.1

source /home/users/chensj16/s/venvs/dl2025/.venv/bin/activate
