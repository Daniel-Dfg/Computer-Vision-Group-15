#pragma once

// #include <xtensor/containers/xadapt.hpp>
#include <xtensor/views/xview.hpp>
#include <xtensor/views/xindex_view.hpp>
#include <xtensor/core/xexpression.hpp>

#include <xtensor/io/xio.hpp>

namespace xtop {
    // Returns a view that has true where all elements of `tensor` along `axis` are true.
    template <class E>
    constexpr auto allAlongAxis(const xt::xexpression<E> &tensor, size_t axis) {
        const E &c = tensor.derived_cast();

        // Requires eval due to reducers in xtensor being annoying and holding local variable refs
        return xt::equal(xt::eval(xt::sum(c, axis)), c.shape(axis));
    }
    template <class E>
    constexpr auto allAlongAxis(xt::xexpression<E> &&tensor, size_t axis) {
        return allAlongAxis(tensor, axis);
    }

    // Selects 1D rows from 3D `mat3` where >=2D `mask` is nonzero.
    template <class E, class F, std::enable_if_t<xt::has_rank_t<E, 3>::value, int> = 0>
        requires requires (F f, size_t y, size_t x) {
            { f(y, x) } -> std::convertible_to<bool>;
        }
    constexpr auto selectRows(const xt::xexpression<E> &mat3, const xt::xexpression<F> &mask) {
        const E &c_mat3 = mat3.derived_cast();
        const F &c_mask = mask.derived_cast();

        auto mask_indices = xt::argwhere(c_mask);

        size_t d = c_mat3.shape(2);
        size_t count = mask_indices.size();

        std::vector<std::array<size_t, 3>> selected;
        selected.reserve(count * d);

        for (const auto &index : mask_indices) {
            for (size_t i = 0; i < d; i++) {
                selected.push_back({ index[0], index[1], i });
            }
        }

        return xt::reshape_view(xt::index_view(c_mat3, std::move(selected)), { count, d });
    }
    // Selects 1D rows from 2D `mat2` where 1D `mask` is nonzero.
    template <class E, class F, std::enable_if_t<xt::has_rank_t<E, 2>::value, int> = 0>
    constexpr auto selectRows(const xt::xexpression<E> &mat2, const xt::xexpression<F> &mask) {
        auto select = xt::flatten_indices(xt::argwhere(mask.derived_cast()));

        return xt::view(mat2.derived_cast(), xt::keep(select), xt::all());
    }
    // Selects 0D elements from 1D `vec` where 1D `mask` is nonzero.
    template <class E, class F, std::enable_if_t<xt::has_rank_t<E, 1>::value, int> = 0>
    constexpr auto selectRows(const xt::xexpression<E> &vec, const xt::xexpression<F> &mask) {
        auto select = xt::flatten_indices(xt::argwhere(mask.derived_cast()));

        return xt::view(vec.derived_cast(), xt::keep(select));
    }
};