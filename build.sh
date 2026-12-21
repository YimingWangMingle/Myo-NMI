#!/bin/bash
set -eu
cd "$(dirname "$0")"
mj=$(python -c 'import mujoco,pathlib; print(pathlib.Path(mujoco.__file__).parent)')
g++ -O3 -fPIC -shared -std=c++17 interval.cc -I"$mj/include" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o interval.so
