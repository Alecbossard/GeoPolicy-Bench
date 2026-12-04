/* Five-tap integer FIR for signed mono PCM16.
 * Calls require distinct input and output buffers of at least count samples.
 */
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define GEOPOLICY_EXPORT __declspec(dllexport)
#else
#define GEOPOLICY_EXPORT
#endif

GEOPOLICY_EXPORT void geopolicy_pcm_fir5(
    const int16_t *input, int16_t *output, size_t count
) {
    for (size_t sample = 0; sample < count; ++sample) {
        size_t left1 = sample > 0 ? sample - 1 : 0;
        size_t left2 = sample > 1 ? sample - 2 : 0;
        size_t right1 = count - sample > 1 ? sample + 1 : count - 1;
        size_t right2 = count - sample > 2 ? sample + 2 : count - 1;
        int32_t sum = (int32_t)input[left2]
                    + 4 * (int32_t)input[left1]
                    + 6 * (int32_t)input[sample]
                    + 4 * (int32_t)input[right1]
                    + (int32_t)input[right2];
        output[sample] = (int16_t)(sum / 16);
    }
}
