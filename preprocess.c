#include <omp.h>
#include <stdint.h>

void parallel_normalize(uint8_t* src, float* dst, int total_elements, int num_threads) {
    omp_set_num_threads(num_threads);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < total_elements; i++) {
        dst[i] = src[i] / 255.0f;
    }
}
