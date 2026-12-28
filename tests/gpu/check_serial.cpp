// The BP runs of the ensemble, one at a time: the reference for kernels/bp_tasks.cu, written for reading. In single
// precision it gives the numbers of cpp/lane_bp.cpp, bit for bit. Do not compile it with fused operations.

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

/// Checks one after the other, in the order of the rows, each with at least two columns.
/// gamma, start: may be null. Returns the iterations, negative if the run does not converge; residual: the checks that its
/// hard decision violates.
extern "C" int check_serial(int m, const int32_t* row_begin, const int32_t* columns, int n, const uint8_t* syndrome,
               const float* weights, const float* gamma, const float* start, float scaling, int max_iterations,
               int patience, float* history, float* posterior, uint8_t* hard, int32_t* residual) {
    std::vector<float> message(row_begin[m], 0), field(n), input;
    for (int j = 0; j < n; ++j) posterior[j] = field[j] = start ? start[j] : weights[j], history[j] = 0;
    int fewest = m + 1, progress = 0;
    for (int iteration = 1;; ++iteration) {
        if (gamma)
            for (int j = 0; j < n; ++j) {
                const float next = weights[j] + gamma[j] * (posterior[j] - weights[j]);
                posterior[j] += next - field[j];
                field[j] = next;
            }
        int violated = 0;  // when the iteration comes to them
        for (int r = 0; r < m; ++r) {
            const int begin = row_begin[r], degree = row_begin[r + 1] - begin;
            float first = FLT_MAX, second = first;
            bool parity = syndrome[r] != 0, before = parity;
            input.resize(degree);
            for (int e = 0; e < degree; ++e) {
                const float llr = posterior[columns[begin + e]];
                input[e] = llr - message[begin + e];
                before ^= std::signbit(llr);
                parity ^= std::signbit(input[e]);
                const float size = std::fabs(input[e]);
                if (size < first) second = first, first = size;
                else if (size < second) second = size;
            }
            violated += before;
            for (int e = 0; e < degree; ++e) {
                const float size = (std::fabs(input[e]) == first ? second : first) * scaling;
                message[begin + e] = parity != std::signbit(input[e]) ? -size : size;
                posterior[columns[begin + e]] = input[e] + message[begin + e];
            }
        }
        for (int j = 0; j < n; ++j) history[j] += posterior[j], hard[j] = std::signbit(posterior[j]);
        *residual = 0;
        for (int r = 0; r < m; ++r) {
            int parity = syndrome[r] != 0;
            for (int k = row_begin[r]; k < row_begin[r + 1]; ++k) parity ^= hard[columns[k]];
            *residual += parity;
        }
        if (*residual == 0) return iteration;
        if (violated < fewest) fewest = violated, progress = iteration;
        if (iteration >= max_iterations || (patience > 0 && iteration - progress >= patience)) return -iteration;
    }
}
