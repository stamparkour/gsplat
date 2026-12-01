#include <gsplat/train.h>
#include <gsplat/train/modify.h>
#include <glm/gtc/quaternion.hpp>
#include <iostream>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <filesystem>
#include <stb_image_write.h>
#include <algorithm>
#include <limits>
#include <fstream>
#include <random>
#include <cmath>

using namespace gsplat::train;
using namespace gsplat::vulkan;
using namespace gsplat::data;

// the buffers sized by the gaussian count, remade whenever modify_gaussians
// changes it. sorted_index starts as 0, 1, ..., n-1 and the sort permutes it in
// place after that
static stamp::task::coroutine<void> make_gaussian_buffers(int n, buffer& gaussians_2d, buffer& sorted_index, buffer& raster_grads) {
	gaussians_2d = buffer{n * sizeof(gaussian2d)};
	std::vector<int> index(n);
	std::iota(index.begin(), index.end(), 0);
	sorted_index = std::move(co_await buffer::from_vector(index));
	raster_grads = buffer{n * 9 * sizeof(float)}; // RASTER_GRAD_STRIDE in splat_math.h
}

// Adam's first and second moments, zero, one gaussian's worth per gaussian
static stamp::task::coroutine<void> make_adam_state(const buffer& gaussians, buffer& m, buffer& v) {
	m = buffer{gaussians.size()};
	v = buffer{gaussians.size()};
	co_await m.clear();
	co_await v.clear();
}

// the paper's scene size: 1.1 times the farthest camera from the cameras' average position
static float scene_extent(const std::vector<camera>& cameras) {
	std::vector<glm::vec3> centers;
	glm::vec3 mean{0};
	for (auto& c : cameras) {
		centers.push_back(glm::vec3(glm::inverse(c.world_to_camera)[3]));
		mean += centers.back();
	}
	mean /= (float)centers.size();
	float farthest = 0;
	for (auto& p : centers) farthest = std::max(farthest, glm::length(p - mean));
	return 1.1f * farthest;
}

camera gsplat::train::make_camera(const image_pose& pose, glm::vec4 intrinsics, int width, int height, float near_plane) {
	// images.txt lists QW QX QY QZ and image_set::colmap_txt keeps that order,
	// so the real part is in .x here (gaussian_t keeps it last)
	const glm::vec4& q = pose.quaternion;
	glm::mat4 world_to_camera = glm::mat4_cast(glm::normalize(glm::quat(q.x, q.y, q.z, q.w))); // glm::quat takes (w, x, y, z)
	// COLMAP's TX TY TZ is the world to camera translation, not where the camera is
	world_to_camera[3] = glm::vec4(glm::vec3(pose.position), 1.0f);

	// 1.3 tan(fov/2), with tan(fovx/2) = (W/2) / fx
	float limx = 1.3f * (0.5f * width) / intrinsics.x;
	float limy = 1.3f * (0.5f * height) / intrinsics.y;
	return camera{world_to_camera, intrinsics, glm::vec4(limx, limy, near_plane, 0.0f)};
}

void gsplat::train::record_epoch_loss(int epoch, float loss) {
	std::cout << "epoch " << epoch << "  loss " << loss << std::endl;
}

stamp::task::coroutine<void> gsplat::train::train(shader_store* shaders, database* db, train_settings ts) {
	auto& images = db->image_set().data();
	if (images.empty()) throw std::runtime_error("train: no images in the database");
	if (ts.intrinsics.x <= 0 || ts.intrinsics.y <= 0) throw std::runtime_error("train: set train_settings::intrinsics (fx, fy, cx, cy), nothing loads cameras.txt yet");
	if (ts.images_per_step < 1) throw std::runtime_error("train: images_per_step must be at least 1");
	if (ts.sh_degree < 0 || ts.sh_degree > 3) throw std::runtime_error("train: sh_degree goes from 0 (off) to 3");
	if (ts.sh_degree > 0 && ts.sh_interval < 1) throw std::runtime_error("train: sh_interval must be at least 1");

	int n = (int)db->gaussian_set().size();
	if (n == 0) throw std::runtime_error("train: no gaussians in the database");
	const int width = (int)images[0].width();
	const int height = (int)images[0].height();
	const int pixels = width * height;
	if (pixels == 0) throw std::runtime_error("train: images have no size");
	for (auto& img : images) {
		if ((int)img.width() != width || (int)img.height() != height) throw std::runtime_error("train: every image has to be the same size");
	}

	// the gaussians stay on the GPU for the whole run. project_backwards adds
	// into gradients and apply_gradient reads them from there
	buffer gaussians = std::move(co_await buffer::from_vector(db->gaussian_set()));
	buffer gradients{gaussians.size()};

	std::cout << "loading images into gpu" << std::endl;
	// the photos go up once
	std::vector<buffer> targets;
	targets.reserve(images.size());
	for (auto& img : images) {
		std::cout << "image: " << img.name() << std::endl;
		targets.push_back(std::move(co_await buffer::from_vector(img.data())));
	}

	buffer gaussians_2d, sorted_index, raster_grads;
	co_await make_gaussian_buffers(n, gaussians_2d, sorted_index, raster_grads);
	std::vector<float> grad_sum(n), grad_views(n); // for modify_gaussians
	// per pixel
	buffer image_out{pixels * sizeof(glm::vec4)};
	buffer pixel_states{pixels * sizeof(pixel_state)};
	buffer dL_dC{pixels * sizeof(glm::vec4)};
	buffer loss_per_pixel{pixels * sizeof(float)};

	std::vector<camera> cameras;
	for (auto& img : images) {
		cameras.push_back(make_camera(img.pose(), ts.intrinsics, width, height, ts.near_plane));
	}
	glm::vec4 background = ts.background;

	// gradients is a sum over images_per_step images, so dividing the
	// learning rate by it steps along their mean
	float step_rate = ts.learning_rate / ts.images_per_step;

	// no calc_covariance: project_gaussians builds Sigma from the quaternion and scale
	int images_in_step = 0;

	float min_loss = std::numeric_limits<float>::infinity();
	int time_since_last_min_loss = 0;

	const bool modify_on = ts.modify_interval > 0;
	// modify_gaussians runs after epochs interval, 2 interval, ... up to half the
	// epochs, so the gradient statistic is only needed until the last of those
	const int last_modify = modify_on ? ts.epochs / 2 / ts.modify_interval * ts.modify_interval : 0;
	const float extent = scene_extent(cameras);

	// Adam's moments start over after every modify_gaussians, since the gaussians
	// they belonged to got split or removed, and t starts over with them so the
	// bias correction stays right. the mean's rate follows the whole run instead.
	buffer adam_m, adam_v;
	int adam_t = 0;
	int step_index = 0;
	const int total_steps = std::max(1, ts.epochs * (int)images.size() / ts.images_per_step);
	if (ts.adam) co_await make_adam_state(gaussians, adam_m, adam_v);
	std::mt19937 rng{0}; // fixed seed so runs repeat

	// spherical harmonics wait until the gaussian count is final (after the
	// last modify_gaussians), so the coefficients never have to follow a split
	// or a removal, then go up one degree every sh_interval epochs. with
	// sh_degree = 0 none of the sh shaders run and nothing below changes.
	const int sh_start = std::max(last_modify, ts.sh_interval);
	auto sh_degree_at = [&](int epoch) {
		return (ts.sh_degree == 0 || epoch < sh_start) ? 0 : std::min(ts.sh_degree, 1 + (epoch - sh_start) / ts.sh_interval);
	};
	std::vector<glm::vec3> centers;
	for (auto& c : cameras) centers.push_back(glm::vec3(glm::inverse(c.world_to_camera)[3]));
	buffer sh, sh_grads, base_rgb; // made when the first degree turns on

	std::cout << "starting gaussians: " << db->gaussian_set().size() << std::endl;

	for (int epoch = 0; epoch < ts.epochs; epoch++) {
		const int sh_deg = sh_degree_at(epoch);
		if (sh_deg > 0 && sh_degree_at(epoch - 1) == 0) {
			sh = std::move(co_await buffer::from_vector(std::vector<float>(n * 45, 0.0f))); // SH_STRIDE in sh_math.h
			sh_grads = std::move(co_await buffer::from_vector(std::vector<float>(n * 45, 0.0f)));
			base_rgb = buffer{n * sizeof(glm::vec4)};
		}
		if (sh_deg != sh_degree_at(epoch - 1)) {
			std::cout << "sh degree " << sh_deg << std::endl;
		}

		float epoch_loss = 0;
		for (int k = 0; k < (int)images.size(); k++) {

			camera& cam = cameras[k];
			if (images_in_step == 0) {
				co_await gradients.clear();
				if (sh_deg > 0) co_await sh_grads.clear();
			}

			// forward. sh_forward puts this camera's colors into gaussians until sh_backward
			if (sh_deg > 0) co_await shaders->sh_forward(centers[k], sh_deg, gaussians, sh, base_rgb);
			co_await shaders->calc_covariance(gaussians);
			co_await shaders->project_gaussians(cam.world_to_camera, cam.intrinsics, cam.limits, gaussians, gaussians_2d);
			co_await shaders->sort_gaussians(gaussians_2d, sorted_index);
			co_await shaders->raster_forward(width, height, background, ts.near_plane, gaussians_2d, gaussians, sorted_index, image_out, pixel_states);
			co_await shaders->loss_l1(width, height, image_out, targets[k], dL_dC, loss_per_pixel);
			{
				// each pixel's share is already divided by 3 x pixels, so the sum is the mean
				auto strand = loss_per_pixel.co_iostream_strand();

				strand.set_gpos(0, stamp::task::co_stream_strand::beg);

				while (true) {
					float tmp;
					char* buf = (char*)&tmp;
					int length = sizeof(float);

					while (true) {
						int d = strand.try_get_span(buf, length);
						// TODO: test for strand.bad or fail
						buf += d;
						length -= d;
						if (length == 0) break;
						else co_await strand;
					}
					epoch_loss += tmp;
					if (strand.eof()) break;
				}
			}

			// backward. raster_grads are 2D and belong to this image's camera, so
			// they start from zero every image. gradients are 3D and keep adding up.
			co_await raster_grads.clear();
			co_await shaders->raster_backwards(width, height, background, ts.near_plane, gaussians_2d, gaussians, sorted_index, pixel_states, dL_dC, raster_grads);
			if (sh_deg > 0) co_await shaders->sh_backward(centers[k], sh_deg, gaussians, base_rgb, sh, raster_grads, sh_grads, gradients);
			co_await shaders->project_backwards(cam.world_to_camera, cam.intrinsics, cam.limits, gaussians, raster_grads, gradients);

			if (epoch < last_modify) {
				// the paper's statistic: length of d loss / d 2D mean in NDC, which is the
				// pixel gradient times W/2 and H/2. a gaussian with no gradient didn't get seen.
				// raster_grads is cleared every image, so this is one bulk read per image
				std::vector<float> rg = co_await raster_grads.to_vector<float>();
				for (int i = 0; i < n; i++) {
					float g = glm::length(glm::vec2(rg[i * 9 + 4] * 0.5f * width, rg[i * 9 + 5] * 0.5f * height));
					if (g > 0) {
						grad_sum[i] += g;
						grad_views[i]++;
					}
				}
			}

			if (++images_in_step == ts.images_per_step) {
				if (ts.adam) {
					adam_t++;
					float progress = std::min(1.0f, step_index / (float)std::max(1, total_steps - 1));
					float lr_mean = extent * std::exp(std::lerp(std::log(ts.lr_mean), std::log(ts.lr_mean_final), progress));
					shader_store::adam_settings as{lr_mean, ts.lr_scale, ts.lr_rotation, ts.lr_opacity, ts.lr_color,
						(float)(1.0 - std::pow(0.9, adam_t)), (float)(1.0 - std::pow(0.999, adam_t))};
					co_await shaders->adam_step(as, gaussians, gradients, adam_m, adam_v);
					step_index++;
				}
				else {
					co_await shaders->apply_gradient(step_rate, gaussians, gradients, ts.roundify);
				}
				if (sh_deg > 0) co_await shaders->sh_apply(step_rate * ts.sh_rate_scale, sh, sh_grads);
				images_in_step = 0;
			}
		}
		record_epoch_loss(epoch, epoch_loss / images.size());

		time_since_last_min_loss++;
		if (epoch_loss < min_loss) {
			min_loss = epoch_loss;
			time_since_last_min_loss = 0;
		}
		if (!ts.adam && ts.lr_patience > 0 && time_since_last_min_loss > ts.lr_patience) {
			step_rate *= ts.lr_decay;
			time_since_last_min_loss = 0;
			std::cout << "learning rate: " << step_rate << std::endl;
		}

		if (!ts.export_png_path.empty()) {
			std::vector<glm::vec4> last_render = co_await image_out.to_vector<glm::vec4>();
			export_png(ts.export_png_path + "out" + std::to_string(epoch) + ".png", last_render, width, height);
		}

		// only in the first half of training, like the paper (densifies until 15k of 30k iterations)
		if (modify_on && (epoch + 1) % ts.modify_interval == 0 && epoch + 1 <= ts.epochs / 2) {
			min_loss = std::numeric_limits<float>::infinity();
			if (sh_deg > 0) throw std::runtime_error("train: modify_gaussians ran after spherical harmonics started");
			std::vector<float> grad(n);
			float av_grad = 0;
			for (int i = 0; i < n; i++) av_grad += grad[i] = grad_views[i] > 0 ? grad_sum[i] / grad_views[i] : 0.0f;
			av_grad /= n;

			auto tmp_gaussians = co_await modify_gaussians(gaussians, grad, extent, rng, epoch / ts.modify_interval);
			int before = n;
			n = (int)(gaussians.size() / sizeof(gaussian));
			std::cout << "gaussians: " << before << " -> " << n << std::endl;

			gradients = buffer{gaussians.size()};
			co_await make_gaussian_buffers(n, gaussians_2d, sorted_index, raster_grads);
			if (ts.adam) {
				co_await make_adam_state(gaussians, adam_m, adam_v);
				adam_t = 0;
			}
			grad_sum.assign(n, 0.0f);
			grad_views.assign(n, 0.0f);
			// gradients was remade, so the half finished step is dropped
			images_in_step = 0;

			if (!ts.export_ply_path.empty()) {
				export_ply(ts.export_png_path + "out" + std::to_string(epoch) + ".ply", tmp_gaussians);
			}
		}
	}

	db->gaussian_set() = co_await gaussians.to_vector<gaussian>();
}

void my_write_func(void* context, void* data, int size) {
	std::ofstream* stream = (std::ofstream*)context;
	stream->write((const char*)data, size);
}

void gsplat::train::export_png(const std::string& out_path, const std::vector<glm::vec4>& pixels, int width, int height) {
	std::vector<unsigned char> vec{};
	vec.resize(width * height * 4);

	{
		for (std::size_t i = 0; i < pixels.size(); i++) {
			glm::vec4 v = pixels[i];
			v.x = std::clamp<float>(v.x, 0, 1);
			v.y = std::clamp<float>(v.y, 0, 1);
			v.z = std::clamp<float>(v.z, 0, 1);
			v.w = std::clamp<float>(v.w, 0, 1);
			vec[i * 4 + 0] = (unsigned char)(v.x * 255);// R
			vec[i * 4 + 1] = (unsigned char)(v.y * 255);// G
			vec[i * 4 + 2] = (unsigned char)(v.z * 255);// B
			vec[i * 4 + 3] = (unsigned char)(v.w * 255);// A
		}
	}
	std::filesystem::path path = out_path;
	path.remove_filename();
	std::filesystem::create_directories(path);
	//std::ofstream stream{out_path};

	if (!stbi_write_png(out_path.c_str(), width, height, 4, vec.data(), width*4)) {
		throw std::runtime_error("failed to export image");
	}
}

void gsplat::train::export_ply(const std::string& out_path, const std::vector<gsplat::data::gaussian>& gaussians) {
	std::ofstream f_out{out_path};

	f_out << "ply\n"
		<< "format ascii 1.0\n"
		<< "element vertex " << gaussians.size() << "\n"
		<< "property float x\n"
		<< "property float y\n"
		<< "property float z\n"
		<< "property float qw\n"
		<< "property float qx\n"
		<< "property float qy\n"
		<< "property float qz\n"
		<< "property float sx\n"
		<< "property float sy\n"
		<< "property float sz\n"
		<< "property float a\n"
		<< "property float r\n"
		<< "property float g\n"
		<< "property float b\n"
		<< "end_header\n";

	for (int i = 0; i < gaussians.size(); i++) {
		auto& g = gaussians[i];
		f_out << g.mean.x << " "
			<< g.mean.y << " "
			<< g.mean.z << " "
			<< g.quaternion.w << " "
			<< g.quaternion.x << " "
			<< g.quaternion.y << " "
			<< g.quaternion.z << " "
			<< g.scale.x << " "
			<< g.scale.y << " "
			<< g.scale.z << " "
			<< g.color.color.a << " "
			<< g.color.color.r << " "
			<< g.color.color.g << " "
			<< g.color.color.b << "\n";
	}
	f_out.close();
}