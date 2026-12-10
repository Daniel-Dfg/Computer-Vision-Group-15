#include <nanobind/nanobind.h>

#include <xtensor/containers/xarray.hpp>
#include <xtensor/io/xio.hpp>
#include <xtensor/views/xview.hpp>

namespace nb = nanobind;
using namespace nb::literals;

void test_print_ndarray() {
    xt::xarray<double> arr1 {
        {1., 2., 3.},
        {4., 5., 6.},
        {7., 8., 9.}
    };

    std::cout << arr1 << std::endl;
}

int add(int a, int b) { return a + b; }

NB_MODULE(_emvs_module, m) {
    m.def("test_print_ndarray", &test_print_ndarray);
    m.def("add", &add, "a"_a, "b"_a);
}
