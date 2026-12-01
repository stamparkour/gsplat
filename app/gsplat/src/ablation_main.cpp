// gsplat_ablation <colmap dir> out=<dir> [key=value ...]
// trains on every image except each test_every-th one (the 3DGS paper holds out
// every 8th), then renders the held out views and writes <out>/results.json with
// the settings, test and train PSNR, the gaussian count and the run time.
// keys: epochs, images_per_step, lr, modify_interval, tau_pos, alpha_reset,
// lr_patience, lr_decay, roundify, test_every, renders (1 saves the test views),
// adam (1 swaps in the original optimizer), lr_mean, lr_mean_final, lr_scale,
// lr_rotation, lr_opacity, lr_color

#include <gsplat/vulkan/vulkan2.h>
#include <gsplat/vulkan/memory.h>
#include <gsplat/data/database.h>
#include <gsplat/train.h>
#include <gsplat/train/modify.h>
#include <gsplat/train/shader_store.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>

using namespace gsplat;

// renders each image's view with the trained gaussians and returns its PSNR
// against the photo (rgb, render clamped to 0..1)
static stamp::task::coroutine<void> evaluate(train::shader_store& shaders, const std::vector<data::gaussian>& gs,
	std::vector<data::image>& imgs, const train::train_settings& ts, std::vector<float>& psnr, const std::string& render_dir) {
	using vulkan::buffer;
	if (imgs.empty()) co_return;
	int n = (int)gs.size();
	int width = (int)imgs[0].width(), height = (int)imgs[0].height(), pixels = width * height;

	buffer gaussians = std::move(co_await buffer::from_vector(gs));
	buffer gaussians_2d{n * sizeof(data::gaussian2d)};
	std::vector<int> index(n);
	std::iota(index.begin(), index.end(), 0);
	buffer sorted_index = std::move(co_await buffer::from_vector(index));
	buffer image_out{pixels * sizeof(glm::vec4)};
	buffer pixel_states{pixels * sizeof(train::pixel_state)};

	co_await shaders.calc_covariance(gaussians);
	for (auto& img : imgs) {
		train::camera cam = train::make_camera(img.pose(), ts.intrinsics, width, height, ts.near_plane);
		co_await shaders.project_gaussians(cam.world_to_camera, cam.intrinsics, cam.limits, gaussians, gaussians_2d);
		co_await shaders.sort_gaussians(gaussians_2d, sorted_index);
		co_await shaders.raster_forward(width, height, ts.background, ts.near_plane, gaussians_2d, gaussians, sorted_index, image_out, pixel_states);
		std::vector<glm::vec4> px = co_await image_out.to_vector<glm::vec4>();

		double se = 0;
		const auto& target = img.data();
		for (int i = 0; i < pixels; i++) {
			glm::vec3 r = glm::clamp(glm::vec3(px[i]), 0.0f, 1.0f);
			glm::vec3 t{target[i].r / 255.0f, target[i].g / 255.0f, target[i].b / 255.0f};
			glm::vec3 d = r - t;
			se += d.x * d.x + d.y * d.y + d.z * d.z;
		}
		double mse = se / (3.0 * pixels);
		psnr.push_back((float)(10.0 * std::log10(1.0 / std::max(mse, 1e-12))));
		if (!render_dir.empty()) train::export_png(render_dir + img.name() + ".png", px, width, height);
	}
}

static float mean(const std::vector<float>& v) {
	return v.empty() ? 0.0f : std::accumulate(v.begin(), v.end(), 0.0f) / v.size();
}

int main(int argc, char** argv) {
	if (argc < 2) {
		std::cerr << "usage: gsplat_ablation <colmap dir> out=<dir> [key=value ...]" << std::endl;
		return 1;
	}
	std::string path = argv[1], out;
	int test_every = 8;
	bool renders = false;

	// defaults are the team's main (source.cpp): 300 epochs, 5 images per step,
	// lr 5, modify every 30 epochs, white background
	train::train_settings ts{
		.epochs = 300,
		.images_per_step = 5,
		.learning_rate = 5.0f,
		.near_plane = 0.2f,
		.background{1, 1, 1, 1},
		.modify_interval = 30,
	};
	for (int i = 2; i < argc; i++) {
		std::string arg = argv[i];
		auto eq = arg.find('=');
		if (eq == std::string::npos) throw std::runtime_error("expected key=value, got " + arg);
		std::string key = arg.substr(0, eq), value = arg.substr(eq + 1);
		if (key == "epochs") ts.epochs = std::stoi(value);
		else if (key == "images_per_step") ts.images_per_step = std::stoi(value);
		else if (key == "lr") ts.learning_rate = std::stof(value);
		else if (key == "modify_interval") ts.modify_interval = std::stoi(value);
		else if (key == "tau_pos") train::tau_pos = std::stof(value);
		else if (key == "alpha_reset") train::epochs_per_alpha_reset = std::stoi(value);
		else if (key == "lr_patience") ts.lr_patience = std::stoi(value);
		else if (key == "lr_decay") ts.lr_decay = std::stof(value);
		else if (key == "roundify") ts.roundify = std::stof(value);
		else if (key == "adam") ts.adam = value != "0";
		else if (key == "lr_mean") ts.lr_mean = std::stof(value);
		else if (key == "lr_mean_final") ts.lr_mean_final = std::stof(value);
		else if (key == "lr_scale") ts.lr_scale = std::stof(value);
		else if (key == "lr_rotation") ts.lr_rotation = std::stof(value);
		else if (key == "lr_opacity") ts.lr_opacity = std::stof(value);
		else if (key == "lr_color") ts.lr_color = std::stof(value);
		else if (key == "test_every") test_every = std::stoi(value);
		else if (key == "renders") renders = value != "0";
		else if (key == "out") out = value.empty() || value.back() == '/' ? value : value + "/";
		else throw std::runtime_error("unknown key " + key);
	}
	if (out.empty()) throw std::runtime_error("out= is required");
	std::filesystem::create_directories(out);

	vulkan::vulkan_context_config cfg{.project_name = "gsplat", .major_version = 0, .minor_version = 1, .patch_version = 0};
	vulkan::vulkan_context ctx{cfg};
	vulkan::vulkan_memory_manager memory{};

	data::database db = data::database::colmap(path);
	auto& all = db.image_set().data();
	const auto& pose = all.at(0).pose();
	ts.intrinsics = glm::vec4{pose.fx, pose.fy, pose.cx, pose.cy};

	// hold out every test_every-th image
	std::vector<data::image> train_imgs, test_imgs;
	for (int i = 0; i < (int)all.size(); i++) {
		if (test_every > 0 && i % test_every == 0) test_imgs.push_back(std::move(all[i]));
		else train_imgs.push_back(std::move(all[i]));
	}
	all = std::move(train_imgs);
	std::cout << db.gaussian_set().size() << " starting gaussians, " << all.size() << " train images, " << test_imgs.size() << " test images" << std::endl;

	std::string shader_dir = (std::filesystem::absolute(argv[0]).parent_path() / "shaders").string();
	train::shader_store shaders{shader_dir};

	auto t0 = std::chrono::steady_clock::now();
	train::train(&shaders, &db, ts).resume();
	double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

	std::vector<float> test_psnr, train_psnr;
	evaluate(shaders, db.gaussian_set(), test_imgs, ts, test_psnr, renders ? out + "test_" : "").resume();
	evaluate(shaders, db.gaussian_set(), all, ts, train_psnr, "").resume();

	std::ofstream f{out + "results.json"};
	f << "{\"optimizer\": \"" << (ts.adam ? "adam" : "sgd") << "\", \"epochs\": " << ts.epochs << ", \"images_per_step\": " << ts.images_per_step
	  << ", \"lr\": " << ts.learning_rate << ", \"modify_interval\": " << ts.modify_interval
	  << ", \"tau_pos\": " << train::tau_pos << ", \"alpha_reset\": " << train::epochs_per_alpha_reset
	  << ", \"lr_patience\": " << ts.lr_patience << ", \"lr_decay\": " << ts.lr_decay << ", \"roundify\": " << ts.roundify
	  << ", \"test_psnr\": " << mean(test_psnr) << ", \"train_psnr\": " << mean(train_psnr)
	  << ", \"gaussians\": " << db.gaussian_set().size() << ", \"seconds\": " << seconds << "}\n";
	std::cout << "test psnr " << mean(test_psnr) << "  train psnr " << mean(train_psnr) << "  gaussians " << db.gaussian_set().size() << "  seconds " << seconds << std::endl;
	return 0;
}
