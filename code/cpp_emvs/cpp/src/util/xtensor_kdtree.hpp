#pragma once

#include <nanoflann.hpp>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/containers/xadapt.hpp>

#include <type_traits>
#include <limits>
#include <vector>
#include <array>

// Namespace for all xtensor-based utilities
namespace xtop {
    // Not hardcoding this because 1) habit, and 2) in case we need a 3D version later
    template <std::floating_point numeric_t, int DIM = 2>
    struct XTensorKDTreeAdaptor {
        using coord_t = numeric_t;

        const xt::xtensor<numeric_t, 2> data;
        
        const xt::xtensor<numeric_t, 2> &derived() const { return data; }
        
        XTensorKDTreeAdaptor(const xt::xtensor<numeric_t, 2> &&data)
            : data(data)
        {
            if (data.shape(1) != DIM) throw std::invalid_argument(
                "Invalid dimension of data given to XTensorKDTreeAdaptor on construction"
            );
        }

        size_t kdtree_get_point_count() const {
            auto a = data.shape(0);
            
            return a;
        }

        numeric_t kdtree_get_pt(const size_t idx, const size_t dim) const {
            auto a = data(idx, dim);
            
            return a;
        }

        // idk man, nanoflann wants this
        template <class BBOX>
        bool kdtree_get_bbox(BBOX &/* bb */) const {
            return false;
        }
    };

    template <std::floating_point numeric_t, int DIM = 2>
    class XTensorKDTree {
        using kd_tree_t = nanoflann::KDTreeSingleIndexAdaptor<
            nanoflann::L2_Simple_Adaptor<numeric_t, XTensorKDTreeAdaptor<numeric_t, DIM>, double>,
            XTensorKDTreeAdaptor<numeric_t, DIM>,
            DIM
        >;

        // const xt::xtensor<numeric_t, 2> data;
        XTensorKDTreeAdaptor<numeric_t, DIM> adaptor;
        kd_tree_t index;

    public:
        XTensorKDTree(const xt::xtensor<numeric_t, 2> &&data_, size_t leaf_max_size = 10)
            // : data(std::forward(data))
            : adaptor(std::forward<const xt::xtensor<numeric_t, 2>>(data_))
            , index(DIM, adaptor, { leaf_max_size })
        {
            index.buildIndex();
        }
        ~XTensorKDTree() = default;

       // Disable copy
        XTensorKDTree(XTensorKDTree&) = delete;
        void operator=(const XTensorKDTree&) = delete;

        auto KNNSearch(const xt::xtensor<numeric_t, 2, xt::layout_type::row_major> &points, size_t k = 1) const {
            if (points.shape(1) != DIM) throw std::invalid_argument(
                "Invalid dimension of points given to XTensorKDTreeAdaptor on search"
            );

            const size_t p_count = points.shape(0);

            xt::xtensor<double, 2, xt::layout_type::row_major> out_dists({ p_count, k });
            xt::xtensor<size_t, 2, xt::layout_type::row_major> out_indices({ p_count, k });

            // Flag value for no result (follows scipy's implementation)
            out_dists.fill(std::numeric_limits<double>::infinity());
            out_indices.fill(p_count);

            nanoflann::KNNResultSet<double, size_t> result_set(k);

            for (size_t i = 0; i < p_count; i++) {
                result_set.init(&out_indices(i, 0), &out_dists(i, 0));
                
                index.findNeighbors(result_set, &points(i, 0));
            }

            return std::make_pair(
                std::move(out_dists), std::move(out_indices)
            );
        }
    };
};