#include "gaussian.h"

// Bitonic merge sort of index_buffer by ascending depth.
//
// Every comparison puts the smaller element at the lower index ("flip" and
// "disperse" form), so buffer_size does not need to be a power of two:
// out-of-range elements act as +infinity and their comparisons are skipped.
//
// The host runs one dispatch per pass, with a UAV/memory barrier in between:
//
//   P = smallest power of two >= buffer_size
//   for (h = 2; h <= P; h *= 2) {
//       pass(block_height = h, is_flip = 1)
//       for (d = h / 2; d >= 2; d /= 2)
//           pass(block_height = d, is_flip = 0)
//   }
//
// Thread groups per pass: ceil((P / 2) / 1024)

StructuredBuffer<gaussian2d_t> buffer_i;
RWStructuredBuffer<int> index_buffer;

struct settings_t {
    int block_height;   // 2, 4, 8, ... P
    int is_flip;        // 1 = flip pass, 0 = disperse pass
    int buffer_size;
};

StructuredBuffer<settings_t> settings_buffer;

[shader("compute")]
[numthreads(1024,1,1)]
void computeMain(uint3 threadId: SV_DispatchThreadID) {
    settings_t settings = settings_buffer[0];

    uint t = threadId.x;
    uint height = uint(settings.block_height);
    uint half_height = height / 2;

    uint block_start = (t / half_height) * height;
    uint offset = t % half_height;

    uint i = block_start + offset;
    uint j = settings.is_flip != 0
        ? block_start + height - 1 - offset   // mirrored partner
        : i + half_height;                    // fixed stride partner

    // i < j always, so this also rejects an out-of-range i.
    if (j >= uint(settings.buffer_size)) {
        return;
    }

    int index_i = index_buffer[i];
    int index_j = index_buffer[j];

    float depth_i = buffer_i[index_i].depth;
    float depth_j = buffer_i[index_j].depth;

    // Bitonic sort is not stable: break ties by index for a repeatable order.
    if (depth_i > depth_j || (depth_i == depth_j && index_i > index_j)) {
        index_buffer[i] = index_j;
        index_buffer[j] = index_i;
    }
}
