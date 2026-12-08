#include "gaussian.h"

RWStructuredBuffer<gaussian_t> buffer_io;
StructuredBuffer<gaussian_t> buffer_gradient;

struct settings_t {
    float learning_rate;
    int buffer_size;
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

    float l = settings_buffer[0].learning_rate;

    float mag2 = 
        dot(buffer_gradient[index].quaternion,buffer_gradient[index].quaternion) + 
        mul(buffer_gradient[index].scale,buffer_gradient[index].scale) + 
        dot(buffer_gradient[index].mean,buffer_gradient[index].mean) + 
        dot(buffer_gradient[index].color.color,buffer_gradient[index].color.color);

    if(mag2 > 0.1 * 0.1) {
        l *= 0.1 * 0.1 / mag2;
    }

    buffer_io[index].quaternion -= buffer_gradient[index].quaternion * l;
    buffer_io[index].scale -= buffer_gradient[index].scale * l;
    // roundifying
    float av = buffer_io[index].scale.x + buffer_io[index].scale.y + buffer_io[index].scale.z;
    av /= 3;
    float lerp_c = 0.05 * settings_buffer[0].learning_rate;
    buffer_io[index].scale = lerp(buffer_io[index].scale, float4(av), float4(float3(lerp_c),0));

    buffer_io[index].mean -= buffer_gradient[index].mean * l;
    buffer_io[index].color.color_x -= buffer_gradient[index].color.color_x * l;
    buffer_io[index].color.color_y -= buffer_gradient[index].color.color_y * l;
    buffer_io[index].color.color_z -= buffer_gradient[index].color.color_z * l;
    buffer_io[index].color.color -= buffer_gradient[index].color.color * l;
}