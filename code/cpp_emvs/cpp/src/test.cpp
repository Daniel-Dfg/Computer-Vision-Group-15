#include "common_types.hpp"
#include "xtensor_op.hpp"

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/core/xexpression.hpp>
#include <xtensor/containers/xadapt.hpp>
#include <xtensor/views/xview.hpp>
#include <xtensor/io/xio.hpp>
#include <xtensor/views/xindex_view.hpp>

#include <iostream>

template <class E>
auto a(const xt::xexpression<E> &p) {
    auto pp = p.derived_cast();
    std::cout << pp << '\n';

    // auto r = pp > 0.;
    // std::cout << r << '\n';

    return xtop::allAlongAxis(pp > 0., 1);
}

int main(int argc, const char * argv[]) {
    xt::xtensor<double, 3> a {
        { {0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3} },
        { {4, 4, 4}, {5, 5, 5}, {6, 6, 6}, {7, 7, 7} },
        { {8, 8, 8}, {9, 9, 9}, {10, 10, 10}, {11, 11, 11} },
        { {12, 12, 12}, {13, 13, 13}, {14, 14, 14}, {15, 15, 15} }
    };

    xt::xtensor<bool, 2> b {
        {true, false, false, true},
        {false, true, true, false},
        {false, true, true, false},
        {true, false, false, true},
    };

    // xt::xtensor<double, 2> * res;
    // *res = xt::xtensor<double, 2>({0, 3});
    // std::vector<double> res;
    // xt::sum(a, { 1 });

    // auto filt = xt::from_indices(xt::argwhere(b > 0));
    std::cout << xtop::selectRows(a, b) << '\n';

    // for (size_t i = 0; i < filt[0].size(); i++) {
        
    // }

    // auto filt = xt::transpose(xt::from_indices(xt::where(b > 0)));


    // std::cout << filt << '\n';
    // // auto masked = xt::view(a, xt::keep(xt::where(b > 0)[0]), xt::all(), xt::all());
    // auto masked = xt::index_view(a, filt);
    // // auto masked2 = xt::view(masked, 3, xt::keep(xt::where(b > 0)[1]), xt::all());
    // // xt::xtensor<double, 2> res;

    // std::cout << masked << '\n';
    // std::cout << xt::from_indices(xt::where(b > 0)) << '\n';

    // std::cout << b-a << '\n';
    // std::cout << a-b << '\n';

    return 0;
}