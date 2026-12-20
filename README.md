# Computer Vision project : Group 15
 Implementation of the paper *"Efficient large-scale multi-view stereo for ultra high-resolution image sets"* by E. Tola, C. Strecha, and P. Fua, Mach. Vis. Appl., vol. 23, no. 5, pp. 903–920, Sep. 2012.


## Installation process

Install dependencies via `python -m pip install -r requirements.txt`.

Download the datasets you wish following the instructions in `/data/README-data.md`.


### C++ modules

Compile and install C++ modules by running `bash cpp/install.sh` from the root directory. This assumes that:
- CMake 3.15 or above is installed
- Python 3.13 or above is installed; if a virtual environment is set up, the build will target its version of Python
- `nanobind` has been installed (this can be done automatically by installing the project dependencies above)
- A compiler supporting C++20 exists on your machine

Compilation requires `vcpkg` to resolve dependencies; the installation script therefore needs a path to a valid `vcpkg` installation. The script provides two options:
1. Pass the path directly into the script via `bash cpp/install.sh --vcpkg-path <PATH_TO_VCPKG>` (for one-time execution)
2. Create a `CMakeUserPresets.json` in the `code/cpp_emvs/cpp` directory with a preset `vcpkg_env` that inherits from `vcpkg_default` and defines the environment variable `VCPKG_ROOT` (permanent solution)
```json
// Example CMakeUserPresets.json file
{
    "version": 2,
    "configurePresets": [
        {
            "name": "vcpkg_env",
            "inherits": "vcpkg_default",
            "environment": {
                "VCPKG_ROOT": "<PATH_TO_VCPKG>"
            }
        }
    ]
}
```

## Expected metric numbers

TODO

## Hardware info

Retrieved via `inxi -C -M -m -G -D` (Linux Mint 22)
```
Machine:
  Type: Laptop System: LENOVO product: 82LN v: IdeaPad 5 15ALC05
  Mobo: LENOVO model: LNVNB161216 v: SDK0T76463WIN
Memory:
  System RAM: total: 16 GiB
  Array-1: capacity: 16 GiB note: est. slots: 2 modules: 2 EC: None
  Device-1: Channel-A DIMM 0 type: DDR4 size: 8 GiB speed: 3200 MT/s
  Device-2: Channel-B DIMM 0 type: DDR4 size: 8 GiB speed: 3200 MT/s
CPU:
  Info: 8-core model: AMD Ryzen 7 5700U with Radeon Graphics bits: 64
    type: MT MCP cache: L2: 4 MiB
  Speed (MHz): avg: 899 min/max: 400/4372 cores: 1: 1779 2: 400 3: 400
    4: 400 5: 400 6: 400 7: 2733 8: 400 9: 400 10: 400 11: 1859 12: 1832 13: 400
    14: 400 15: 1792 16: 400
Graphics:
  Device-1: AMD Lucienne driver: amdgpu v: kernel
  Device-2: IMC Networks Integrated Camera driver: uvcvideo type: USB
Drives:
  Local Storage: total: 476.94 GiB used: 277.82 GiB (58.3%)
  ID-1: /dev/nvme0n1 vendor: Samsung model: MZALQ512HBLU-00BL2
    size: 476.94 GiB
```

 ## Contact info
 
- Mathiu **ESCARIO** - 640234 - [mathiu.andre.f.escario@vub.be](mailto:mathiu.andre.f.escario@vub.be)
- Daniel **DEFOING** - 671415 - [daniel.defoing@vub.be](mailto:daniel.defoing@vub.be)