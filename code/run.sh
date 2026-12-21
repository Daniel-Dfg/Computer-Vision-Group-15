#!/bin/bash

while (( $# >= 1 )); do 
    case $1 in
        --vcpkg-path)
            VCPKG_PATH=$2
            shift
            shift
        ;;
        --dataset)
            DATASET=$2
            shift
            shift
        ;;
        --check-error)
            POINT_CLOUD=$2
            shift
            shift
        ;;
        --downsample)
            DOWNSAMPLE=$2
            shift
            shift
        ;;
    *) break;
    esac;
done

if [[ ! -n $VCPKG_PATH ]]; then
    echo -e "No path to vcpkg given.\n-- Please point this script to the root folder of your vcpkg installation with the flag \033[33m--vcpkg-path <PATH>\033[0m"
    exit 1
fi

CURRENT_PATH=$(dirname $0)

# 1. Install dependencies

# Python

echo "Downloading Python dependencies..."

if command -v python3 &> /dev/null; then
    PYTHON=python3
else
    PYTHON=python
fi

INVENV=$($PYTHON -c 'import sys; print ("1" if sys.prefix != sys.base_prefix else "0")')

# Check if venv exists, and warn if not
if [[ $INVENV -ne 1 ]]; then
    echo "Python virtual environment not detected. Proceed anyway?"
    select yn in "Yes" "No"; do
        case $yn in
            Yes ) echo "Continuing..."; break;;
            No  ) exit;;
        esac
    done
fi
python -m pip install -r requirements.txt > /dev/null

echo "Python dependencies downloaded."

# C++

echo "Downloading C++ dependencies and compiling..."

if ! bash $CURRENT_PATH/cpp_emvs/cpp/install.sh --vcpkg-path $1 > /dev/null; then
    echo "An error occured with C++ installation. Most commonly, this could be caused by CMake not locating nanobind."
    echo "If this is the case (as indicated by the CMake errors above), try changing line 18 of the CMakeFiles.txt"
    echo -e "  \033[33m18 | set(Python_FIND_VIRTUALENV FIRST)\033[0m"
    echo "to"
    echo -e "  \033[33m18 | set(Python_FIND_VIRTUALENV \033[32mONLY\033[33m)\033[0m"
    echo "and relaunch the script."
    echo "This error is caused by CMake failing to locate the Python .venv interpreter, the cause of which we are unsure of."

    exit 1
fi

echo "C++ compiled and installed."

# 2. Execution

if [[ ! -n $DATASET ]]; then
    echo -e "-- No dataset given. Using default (\"home_made\")..."
    DATASET="home_made"
fi

if [[ ! -n $POINT_CLOUD ]]; then
    echo "Running main.py, reconstructing point cloud..."

    $PYTHON $CURRENT_PATH/main.py --dataset $DATASET
else
    echo "Running main.py, checking existing point cloud error..."

    # Default ground truth downsampling = 1 (no downsampling)
    if [[ ! -n $DOWNSAMPLE ]]; then
        DOWNSAMPLE=1
    fi

    $PYTHON $CURRENT_PATH/main.py --dataset $DATASET --check-error $POINT_CLOUD --downsample $DOWNSAMPLE
fi
