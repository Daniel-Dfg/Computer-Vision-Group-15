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
            // printf("get point count\n");
            auto a = data.shape(0);
            // printf("point count got\n");
            // std::cout << "data shape = " << xt::adapt(data.shape()) << '\n';
            return a;
        }

        numeric_t kdtree_get_pt(const size_t idx, const size_t dim) const {
            // printf("get point\n");
            auto a = data(idx, dim);
            // printf("point got\n");
            // std::cout << "data shape = " << xt::adapt(data.shape()) << '\n';
            // std::cout << data(data.shape(0)-1, 0) << '\n';
            // std::cout << "idx = " << idx << ", dim = " << dim << ", a = " << a << '\n';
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

            // std::vector<numeric_t> point_vector(points.begin(), points.end());

            // std::cout << adaptor.data << '\n';
            // std::cout << point_vector.size() << '\n';

            // printf("KNNSearch A\n");

            xt::xtensor<double, 2, xt::layout_type::row_major> out_dists({ p_count, k });
            xt::xtensor<size_t, 2, xt::layout_type::row_major> out_indices({ p_count, k });
            // std::vector<double> out_dists;
            // std::vector<size_t> out_indices;

            // out_dists.reserve(p_count * k);
            // out_indices.reserve(p_count * k);

            // Flag value for no result (follows scipy's implementation)
            out_dists.fill(std::numeric_limits<double>::infinity());
            out_indices.fill(p_count);

            // printf("KNNSearch B\n");

            nanoflann::KNNResultSet<double, size_t> result_set(k);

            // std::cout << "Data shape = " << xt::adapt(adaptor.data.shape()) << '\n';
            // std::cout << "Point shape = " << xt::adapt(points.shape()) << '\n';

            for (size_t i = 0; i < p_count; i++) {

                // std::cout << "i = " << i << '\n';
                // result_set.init(&out_indices[i * k], &out_dists[i * k]);
                result_set.init(&out_indices(i, 0), &out_dists(i, 0));
                // result_set.init(&b, &a);

                // numeric_t p[2] = { points(i, 0), points(i, 1) };

                // auto a = &out_dists(i, 0);
                // *a = 1.;

                // std::cout << "a = " << *a << '\n';
                // std::cout << "a+1 = " << *(a+1) << '\n';

                // std::cout << *(point_vector.data() + i * DIM) << '\n';
                // std::cout << points(i, 0) << '\n';

                // printf("after init\n");

                // index.findNeighbors(result_set, &point_vector[i * DIM]);
                index.findNeighbors(result_set, &points(i, 0));
                // index.findNeighbors(result_set, p);
            }

            // printf("KNNSearch C\n");

            // std::cout << "Count = " << out_dists.shape(0) << '\n';

            return std::make_pair(
                // xt::adapt(out_dists, std::array{ p_count, k }),
                // xt::adapt(out_indices, std::array{ p_count, k })
                std::move(out_dists), std::move(out_indices)
            );
        }
    };
};