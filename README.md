# Computer Vision Group 15
 Implementation of the paper Efficient large-scale multi-view stereo for ultra high-resolution image sets

Install dependencies via `python -m pip install -r requirements.txt`.

## C++ modules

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