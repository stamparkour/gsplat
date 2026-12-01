#include "gaussian.h"

// One Adam step (Kingma and Ba 2015) per gaussian, the way 3DGS trains: every
// parameter has its own rate, the scale steps in log space and the opacity in
// logit space. The kernels keep plain scale and opacity (splat_math.h), so the
// gradients are moved into those spaces here with the chain rule:
//   dL/d log s     = s dL/ds
//   dL/d logit(a)  = a (1 - a) dL/da
// m and v hold the moments in the same slots as the parameters they belong to.

RWStructuredBuffer<gaussian_t> gaussians;
StructuredBuffer<gaussian_t> gradients;
RWStructuredBuffer<gaussian_t> m; // first moments
RWStructuredBuffer<gaussian_t> v; // second moments

struct settings_t {
    float lr_mean;
    float lr_scale;
    float lr_rotation;
    float lr_opacity;
    float lr_color;
    float bias1; // 1 - beta1^t
    float bias2; // 1 - beta2^t
    int count;
};

StructuredBuffer<settings_t> settings_buffer;

static const float BETA1 = 0.9;
static const float BETA2 = 0.999;
static const float EPS = 1e-15; // what 3DGS uses. the loss is a mean over pixels, so gradients are tiny
static const float OPACITY_EDGE = 1e-4; // keeps logit(a) finite

// moves the moments toward g and returns the bias corrected step direction
float4 adam(inout float4 mi, inout float4 vi, float4 g, settings_t st) {
    mi = BETA1 * mi + (1 - BETA1) * g;
    vi = BETA2 * vi + (1 - BETA2) * g * g;
    return (mi / st.bias1) / (sqrt(vi / st.bias2) + EPS);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void computeMain(uint3 threadId : SV_DispatchThreadID)
{
    settings_t st = settings_buffer[0];
    int i = int(threadId.x);
    if (i >= st.count) {
        return;
    }

    gaussian_t p = gaussians[i];
    gaussian_t g = gradients[i];
    gaussian_t mi = m[i];
    gaussian_t vi = v[i];

    p.mean.xyz -= st.lr_mean * adam(mi.mean, vi.mean, float4(g.mean.xyz, 0), st).xyz;

    // log space: the scale keeps its sign and can't reach zero
    float4 g_log_scale = float4(g.scale.xyz * p.scale.xyz, 0);
    p.scale.xyz *= exp(-st.lr_scale * adam(mi.scale, vi.scale, g_log_scale, st).xyz);

    // renormalized so the rate means the same thing every step
    p.quaternion -= st.lr_rotation * adam(mi.quaternion, vi.quaternion, g.quaternion, st);
    p.quaternion = normalize(p.quaternion);

    // rgb stays in 0..1 like the photos, opacity steps in logit space
    float4 c = p.color.color;
    float a = clamp(c.a, OPACITY_EDGE, 1 - OPACITY_EDGE);
    float4 g_color = float4(g.color.color.rgb, g.color.color.a * a * (1 - a));
    float4 step = adam(mi.color.color, vi.color.color, g_color, st);
    c.rgb = clamp(c.rgb - st.lr_color * step.rgb, 0.0, 1.0);
    float logit = log(a / (1 - a)) - st.lr_opacity * step.a;
    c.a = 1 / (1 + exp(-logit));
    p.color.color = c;

    gaussians[i] = p;
    m[i] = mi;
    v[i] = vi;
}
