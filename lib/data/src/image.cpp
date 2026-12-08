#include <gsplat/data/image.h>
#include <gsplat/data/image_set.h>
#include <gsplat/data/camera_dir.h>
#include <stb_image.h>
#include <gsplat/core/word_iterable.h>
#include <fstream>
#include <filesystem>
#include <regex>

using namespace gsplat::data;
using namespace gsplat::vulkan;
using namespace gsplat::core;

struct camera_intrinsics {
	float fx, fy, cx, cy;
};

image_set gsplat::data::image_set::colmap_txt(const std::string& images_dir, const std::string& images_txt_path, const std::string& cameras_txt_path, int max_entries) {
	image_set o{};

	std::ifstream file2{cameras_txt_path};
	std::string str;
	std::vector<std::string> words{};
	if (!file2) throw std::runtime_error("failed to open colmap points3d file");

	std::vector<camera_intrinsics> intrinics{};
	static std::regex parse_frame_id{"(\\d+)"};
	auto camera_dirs = parse_txt_cam_dir(images_dir + "/camera_dir.txt");

	while (true) {
		std::getline(file2, str);
		if (!file2) break;
		words.clear();
		for (const auto& v : word_iterable{str}) {
			words.push_back(std::string{v});
		}

		if (words.empty()) continue;
		if (words[0].empty() || words[0][0] == '#') continue;

		int l = std::stoi(words[0]);
		if (intrinics.size() <= l) {
			intrinics.resize((std::size_t)l + 1);
		}

		camera_intrinsics c{};
		if (words[1] == "PINHOLE" || words[1] == "RADIAL") {
			c.fx = std::stof(words[4]);
			c.fy = std::stof(words[5]);
			c.cx = std::stof(words[6]);
			c.cy = std::stof(words[7]);
		}
		else if (words[1] == "SIMPLE_PINHOLE" || words[1] == "SIMPLE_RADIAL") {
			c.fx = std::stof(words[4]);
			c.fy = c.fx;
			c.cx = std::stof(words[5]);
			c.cy = std::stof(words[6]);
		}
		intrinics[l] = c;
	}

	std::ifstream file{images_txt_path};
	if (!file) throw std::runtime_error("failed to open colmap points3d file");

	int line_type = 0;
	while (true) {
		std::getline(file, str);
		if (!file) break;
		words.clear();
        // Remove carriage return character if on linux
        if (str.ends_with('\r')) {
            str.pop_back();
        }

		for (const auto& v : word_iterable{str}) {
			words.push_back(std::string{v});
		}

		if (words.empty()) continue;
		if (words[0].empty() || words[0][0] == '#') continue;

		// checking line_type

		// good
		if (line_type == 0) {
			line_type++;
		}
		// bad
		else if (line_type == 1) {
			line_type = 0;
			continue;
		}

		int camera_id = std::stoi(words[8]);

		image_pose pose{};
		pose.cx = intrinics[camera_id].cx;
		pose.cy = intrinics[camera_id].cy;
		pose.fx = intrinics[camera_id].fx;
		pose.fy = intrinics[camera_id].fy;
		pose.quaternion = {
			std::stof(words[1]),
			std::stof(words[2]),
			std::stof(words[3]),
			std::stof(words[4])
		};
		pose.position = {
			std::stof(words[5]),
			std::stof(words[6]),
			std::stof(words[7]),
			0
		};
		std::string path{images_dir + "/" + words[9]};

		std::cmatch result{};
		std::regex_search(words[9].c_str(), result, parse_frame_id);
		std::string id_str = result[1].str();
		int id = std::stoi(id_str);

		auto& ref_img = o.images_v.emplace_back(image::read_image(path, pose));
		if(camera_dirs.size() > id + 1) ref_img.pose().cam_dir = camera_dirs[id + 1];

		if (o.images_v.size() == max_entries) break;
	}

	return o;
}

image gsplat::data::image::read_image(const std::string& path, const image_pose& pose) {
	image o{};
	o.pose_v = pose;

	int width, height, n;
	unsigned char *data = stbi_load(path.c_str(), &width, &height, &n, 4);
	if (!data) throw std::runtime_error("failed to load image " + path);
	o.width_v = width;
	o.height_v = height;
	// ... process data if not NULL ...
	// ... x = width, y = height, n = # 8-bit components per pixel ...
	// ... replace '0' with '1'..'4' to force that many components per pixel
	// ... but 'n' will always be the number that it would have been if you said 0

	o.data_v.resize((std::size_t)width * (std::size_t)height);

	for (int y = 0; y < height; ++y) {
		for (int x = 0; x < width; ++x) {
			int i = x + y * width;
			pixel p{};
			p.r = data[i*4+0];
			p.g = data[i*4+1];
			p.b = data[i*4+2];
			p.a = data[i*4+3];
			o.data_v[i] = p;
		}
	}

	stbi_image_free(data);

	std::filesystem::path p = path;
	o.name_v = p.filename().string();

	return o;
}

stamp::task::coroutine<void> image::store_vulkan() {
	image_v = std::move(co_await buffer::from_vector(data_v));
}

stamp::task::coroutine<void> image::fetch_vulkan() {
	data_v = co_await image_v.to_vector<pixel>();
}
