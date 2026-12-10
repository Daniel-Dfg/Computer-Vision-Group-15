#!/bin/bash

while (( $# >= 1 )); do 
    case $1 in
        --vcpkg-path) VCPKG_PATH=$2;;
    *) break;
    esac;
    shift
done

if [[ -n "$VCPKG_PATH" ]]; then
    echo "-- Provided vcpkg root path via CLI: $VCPKG_PATH"

    export VCPKG_ROOT=$VCPKG_PATH 
    cmake -S cpp -B cpp/build --preset=vcpkg
else
    echo "-- No vcpkg root path provided; using CMake user preset"

    if cmake cpp --list-presets | grep -q vcpkg_env ; then
        echo "-- Preset found"
        cmake -S cpp -B cpp/build --preset=vcpkg_env
    else
        echo "Error: CMake preset 'vcpkg_env' doesn't exist, please create it and provide environment variable VCPKG_ROOT"
        exit 1
    fi
fi 

cmake --build cpp/build && make -C cpp/build install