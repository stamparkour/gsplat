#include <gsplat/train/shader_store.h>
#include <cstdint>
#include <vector>

using namespace gsplat::train;
using namespace gsplat::vulkan;
using gsplat::data::gaussian;
using gsplat::data::gaussian2d;

// each shader reads its settings from a one element storage buffer.
// invoke() is taken to wait for the dispatch, like the old invoke_compute,
// so the settings buffers can be locals.

static int gaussian_count(const buffer& gaussians) {
	return (int)(gaussians.size() / sizeof(gaussian));
}

static int groups(int threads) {
	return (threads + 1023) / 1024;
}

shader_store::shader_store(const std::string& shader_dir) :
	calc_covariance_sp{compute_shader_config{.file_name = "calc_covariance.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 2}},
	apply_gradient_sp{compute_shader_config{.file_name = "apply_gradient.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 3}},
	loss_l1_sp{compute_shader_config{.file_name = "loss_l1.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 5}},
	project_gaussians_sp{compute_shader_config{.file_name = "project_gaussians.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 3}},
	project_backwards_sp{compute_shader_config{.file_name = "project_backward.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 4}},
	raster_backwards_sp{compute_shader_config{.file_name = "raster_backward.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 7}},
	raster_forward_sp{compute_shader_config{.file_name = "raster_forward.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 6}},
	sort_gaussians_sp{compute_shader_config{.file_name = "sort_gaussians.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 3}},
	sh_forward_sp{compute_shader_config{.file_name = "sh_forward.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 4}},
	sh_backward_sp{compute_shader_config{.file_name = "sh_backward.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 7}},
	sh_apply_sp{compute_shader_config{.file_name = "sh_apply.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 3}},
	adam_step_sp{compute_shader_config{.file_name = "adam_step.slang.spv", .shader_dir = shader_dir, .storage_buffer_count = 5}} {
}

stamp::task::coroutine<void> shader_store::calc_covariance(buffer& gaussians) {

	struct settings_t {
		int buffer_io_size;
	};
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{n}}));

	calc_covariance_sp.bind(0, gaussians);
	calc_covariance_sp.bind(1, settings);
	calc_covariance_sp.invoke(groups(n), 1, 1);
}
stamp::task::coroutine<void> shader_store::apply_gradient(float learning_rate, buffer& gaussians, const buffer& gradients, float roundify) {

	struct settings_t {
		float learning_rate;
		int buffer_size;
		float roundify;
	};
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{learning_rate, n, roundify}}));

	apply_gradient_sp.bind(0, gaussians);
	apply_gradient_sp.bind(1, gradients);
	apply_gradient_sp.bind(2, settings);
	apply_gradient_sp.invoke(groups(n), 1, 1);
}
stamp::task::coroutine<void> shader_store::adam_step(const adam_settings& s, buffer& gaussians, const buffer& gradients, buffer& m, buffer& v) {

	struct settings_t {
		adam_settings s;
		int count;
	};
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{s, n}}));

	adam_step_sp.bind(0, gaussians);
	adam_step_sp.bind(1, gradients);
	adam_step_sp.bind(2, m);
	adam_step_sp.bind(3, v);
	adam_step_sp.bind(4, settings);
	adam_step_sp.invoke(groups(n), 1, 1);
}
stamp::task::coroutine<void> shader_store::loss_l1(int width, int height, const buffer& rastor_image, const buffer& target_image, buffer& loss_out, buffer& loss_per_pixel_out) {

	struct settings_t {
		int width;
		int height;
	};
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{width, height}}));

	loss_l1_sp.bind(0, rastor_image);
	loss_l1_sp.bind(1, target_image); // rgba8 packed, like data::pixel
	loss_l1_sp.bind(2, loss_out);
	loss_l1_sp.bind(3, loss_per_pixel_out);
	loss_l1_sp.bind(4, settings);
	loss_l1_sp.invoke(groups(width * height), 1, 1);
}

stamp::task::coroutine<void> shader_store::project_gaussians(const glm::mat4& world_to_camera, const glm::vec4& intrinsics, const glm::vec4& limits, const buffer& gaussians, buffer& gaussians_2d_out) {

	struct camera_t {
		glm::mat4 world_to_camera; // world space to camera space
		glm::vec4 intrinsics;        // fx, fy, cx, cy, in pixels
		glm::vec4 limits;
	};
	struct settings_t {
		camera_t camera;
		int gaussian_count;
		int pad0;
		int pad1;
		int pad2;
	};
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{camera_t{world_to_camera, intrinsics, limits}, n, 0, 0, 0}}));

	project_gaussians_sp.bind(0, gaussians);
	project_gaussians_sp.bind(1, gaussians_2d_out);
	project_gaussians_sp.bind(2, settings);
	project_gaussians_sp.invoke(groups(n), 1, 1);
}
stamp::task::coroutine<void> shader_store::project_backwards(
	const glm::mat4& world_to_camera,
	const glm::vec4& intrinsics,
	const glm::vec4& limits,
	const buffer& gaussians,
	const buffer& raster_grads,
	buffer& gradients) {
	struct camera_t {
		glm::mat4 world_to_camera; // same matrix as project_gaussians' camera_transform
		glm::vec4 intrinsics;        // fx, fy, cx, cy, in pixels
		glm::vec4 limits;
	};
	struct settings_t {
		camera_t camera;
		int gaussian_count;
		int pad0;
		int pad1;
		int pad2;
	};
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{camera_t{world_to_camera, intrinsics, limits}, n, 0, 0, 0}}));

	project_backwards_sp.bind(0, gaussians);
	project_backwards_sp.bind(1, raster_grads);
	project_backwards_sp.bind(2, gradients);
	project_backwards_sp.bind(3, settings);
	project_backwards_sp.invoke(groups(n), 1, 1);
}

stamp::task::coroutine<void> shader_store::sort_gaussians(const buffer& gaussians_2d, buffer& sorted_index) {
	// must match settings_t in the shader
	struct settings_t {
		int block_height;
		int is_flip;
		int buffer_size;
	};

	int n = (int)(sorted_index.size() / sizeof(int));

	// n rounded up to a power of two
	int p = 1;
	while (p < n) p *= 2;

	// one settings buffer per kind of pass, so nothing gets rewritten between passes.
	// level k holds block height 2^(k+1).
	std::vector<buffer> flip;
	std::vector<buffer> disperse;
	for (int height = 2; height <= p; height *= 2) {
		flip.push_back(std::move(co_await buffer::from_vector(std::vector{settings_t{height, 1, n}})));
		disperse.push_back(std::move(co_await buffer::from_vector(std::vector{settings_t{height, 0, n}})));
	}

	sort_gaussians_sp.bind(0, gaussians_2d);
	sort_gaussians_sp.bind(1, sorted_index);

	// bitonic merge sort. each level merges pairs of sorted blocks: one flip pass
	// compares mirrored elements, then disperse passes halve the stride down to 1.
	// within a pass no two threads touch the same element.
	for (int level = 0; level < (int)flip.size(); level++) {
		sort_gaussians_sp.bind(2, flip[level]);
		sort_gaussians_sp.invoke(groups(p / 2), 1, 1);

		for (int k = level - 1; k >= 0; k--) {
			sort_gaussians_sp.bind(2, disperse[k]);
			sort_gaussians_sp.invoke(groups(p / 2), 1, 1);
		}
	}
}

stamp::task::coroutine<void> shader_store::raster_forward(
	int width,
	int height,
	const glm::vec4& background_color,
	float near_plane,
	const buffer& gaussians_2d,
	const buffer& gaussians,
	const buffer& sorted_index,
	buffer& rastor_image_out,
	buffer& pixel_state_out) {

	struct settings_t {
		glm::vec4 background; // rgb, 0..1
		int width;
		int height;
		int gaussian_count;
		float near_plane;
	};
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{background_color, width, height, gaussian_count(gaussians), near_plane}}));

	raster_forward_sp.bind(0, gaussians_2d);
	raster_forward_sp.bind(1, gaussians);
	raster_forward_sp.bind(2, sorted_index);
	raster_forward_sp.bind(3, rastor_image_out);
	raster_forward_sp.bind(4, pixel_state_out);
	raster_forward_sp.bind(5, settings);
	raster_forward_sp.invoke(groups(width * height), 1, 1);
}

stamp::task::coroutine<void> shader_store::raster_backwards(
	int width,
	int height,
	const glm::vec4& background_color,
	float near_plane,
	const buffer& gaussians_2d,
	const buffer& gaussians,
	const buffer& sorted_index,
	const buffer& pixel_state_in,
	const buffer& loss,
	buffer& raster_grads_out) {

	// same settings as raster_forward
	struct settings_t {
		glm::vec4 background; // rgb, 0..1
		int width;
		int height;
		int gaussian_count;
		float near_plane;
	};
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{background_color, width, height, gaussian_count(gaussians), near_plane}}));

	raster_backwards_sp.bind(0, gaussians_2d);
	raster_backwards_sp.bind(1, gaussians);
	raster_backwards_sp.bind(2, sorted_index);
	raster_backwards_sp.bind(3, pixel_state_in);
	raster_backwards_sp.bind(4, loss);
	raster_backwards_sp.bind(5, raster_grads_out);
	raster_backwards_sp.bind(6, settings);
	raster_backwards_sp.invoke(groups(width * height), 1, 1);
}

// sh_forward and sh_backward take the same settings
struct sh_settings_t {
	glm::vec4 camera_center; // w unused
	int gaussian_count;
	int degree;
	int pad0;
	int pad1;
};

stamp::task::coroutine<void> shader_store::sh_forward(const glm::vec3& camera_center, int degree, buffer& gaussians, const buffer& sh, buffer& base_rgb) {
	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{sh_settings_t{glm::vec4(camera_center, 0.0f), n, degree, 0, 0}}));

	sh_forward_sp.bind(0, gaussians);
	sh_forward_sp.bind(1, sh);
	sh_forward_sp.bind(2, base_rgb);
	sh_forward_sp.bind(3, settings);
	sh_forward_sp.invoke(groups(n), 1, 1);
}

stamp::task::coroutine<void> shader_store::sh_backward(
	const glm::vec3& camera_center,
	int degree,
	buffer& gaussians,
	const buffer& base_rgb,
	const buffer& sh,
	const buffer& raster_grads,
	buffer& sh_grads,
	buffer& gradients) {

	int n = gaussian_count(gaussians);
	buffer settings = std::move(co_await buffer::from_vector(std::vector{sh_settings_t{glm::vec4(camera_center, 0.0f), n, degree, 0, 0}}));

	sh_backward_sp.bind(0, gaussians);
	sh_backward_sp.bind(1, base_rgb);
	sh_backward_sp.bind(2, sh);
	sh_backward_sp.bind(3, raster_grads);
	sh_backward_sp.bind(4, sh_grads);
	sh_backward_sp.bind(5, gradients);
	sh_backward_sp.bind(6, settings);
	sh_backward_sp.invoke(groups(n), 1, 1);
}

stamp::task::coroutine<void> shader_store::sh_apply(float learning_rate, buffer& sh, const buffer& sh_grads) {

	struct settings_t {
		float learning_rate;
		int count;
	};
	int count = (int)(sh.size() / sizeof(float));
	buffer settings = std::move(co_await buffer::from_vector(std::vector{settings_t{learning_rate, count}}));

	sh_apply_sp.bind(0, sh);
	sh_apply_sp.bind(1, sh_grads);
	sh_apply_sp.bind(2, settings);
	sh_apply_sp.invoke(groups(count), 1, 1);
}
