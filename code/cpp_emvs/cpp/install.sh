#!/bin/bash

set -e

while (( $# >= 1 )); do 
    case $1 in
        --vcpkg-path) VCPKG_PATH=$2;;
    *) break;
    esac;
    shift
done

CURRENT_PATH=$(dirname $0)

if [[ -n "$VCPKG_PATH" ]]; then
    echo "-- Provided vcpkg root path via CLI: $VCPKG_PATH"

    export VCPKG_ROOT=$VCPKG_PATH 
    cmake -S $CURRENT_PATH -B $CURRENT_PATH/build --preset=vcpkg_default
else
    echo "-- No vcpkg root path provided; using CMake user preset"

    if cmake $CURRENT_PATH --list-presets | grep -q vcpkg_env ; then
        echo "-- Preset found"
        cmake -S $CURRENT_PATH -B $CURRENT_PATH/build --preset=vcpkg_env
    else
        echo "Error: CMake preset 'vcpkg_env' doesn't exist, please create it and provide environment variable VCPKG_ROOT"
        exit 1
    fi
fi 

cmake --build $CURRENT_PATH/build && make -C $CURRENT_PATH/build install