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
    
    g.color.color_x = float4(g.color.color_x.rgb, settings_buffer[0].target);
    g.color.color_y = float4(g.color.color_y.rgb, settings_buffer[0].target);
    g.color.color_z = float4(g.color.color_z.rgb, settings_buffer[0].target);
    g.color.color = float4(g.color.color.rgb, settings_buffer[0].target);

    buffer_io[index] = g;
}