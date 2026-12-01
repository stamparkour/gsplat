#include "gaussian.h"

RWStructuredBuffer<gaussian_t> buffer_io;

struct settings_t {
    int buffer_size;
    float target;
};
StructuredBuffer<settings_t> settings_buffer;

[shader("compute")]
[numthreads(1024,1,1)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    uint index = threadId.x;

    if(index >= settings_buffer[0].buffer_size) {
        return;
    }
    gaussian_t g = buffer_io[index];
    float4 c = g.color.color;

    c = float4(c.rgb, settings_buffer[0].target);

    g.color.color = c;
    buffer_io[index] = g;
}