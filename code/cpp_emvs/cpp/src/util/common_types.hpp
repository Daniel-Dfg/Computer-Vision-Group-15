#pragma once

#include <xtensor/core/xshape.hpp>
#include <xtensor/containers/xfixed.hpp>

using Mat3 = xt::xtensor_fixed<double, xt::xshape<3, 3>>;
using Vec3 = xt::xtensor_fixed<double, xt::xshape<3>>;
using Vec2 = xt::xtensor_fixed<double, xt::xshape<2>>;
using UintVec2 = xt::xtensor_fixed<size_t, xt::xshape<2>>;

const double EPSILON = 1.e-10;