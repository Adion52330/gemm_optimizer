#pragma once

#include <cstdlib>
#include <cstddef>
#include <memory>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace gemm {

constexpr std::size_t ALIGNMENT = 64;

struct AlignedDeleter {
    void operator()(float* ptr) const noexcept {
        std::free(ptr);
    }
};

class Matrix {
private:
    std::size_t rows_;
    std::size_t cols_;

    std::unique_ptr<float, AlignedDeleter> data_;

public:
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), data_(nullptr)
    {
        if (cols != 0 &&
            rows > std::numeric_limits<std::size_t>::max() / cols) {
            throw std::length_error("Matrix dimensions overflow");
        }

        const std::size_t elements = rows * cols;

        if (elements >
            std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::length_error("Matrix allocation overflow");
        }

        const std::size_t bytes = elements * sizeof(float);

        const std::size_t allocated_bytes =
            ((bytes + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;

        void* ptr = std::aligned_alloc(
            ALIGNMENT,
            allocated_bytes == 0 ? ALIGNMENT : allocated_bytes
        );

        if (!ptr) {
            throw std::bad_alloc();
        }

        data_.reset(static_cast<float*>(ptr));

        std::fill_n(data_.get(), elements, 0.0f);
    }

    std::size_t rows() const {
        return rows_;
    }

    std::size_t cols() const {
        return cols_;
    }

    float* data() {
        return data_.get();
    }

    const float* data() const {
        return data_.get();
    }

    // Row-major indexing
    float& operator()(std::size_t i, std::size_t j) {
        return data_.get()[i * cols_ + j];
    }

    const float& operator()(std::size_t i, std::size_t j) const {
        return data_.get()[i * cols_ + j];
    }
};

}
