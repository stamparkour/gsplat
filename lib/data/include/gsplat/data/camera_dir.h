#ifndef GSPLAT_DATA_CAMERA_DIR_H
#define GSPLAT_DATA_CAMERA_DIR_H

#include <gsplat/data/configure.h>
#include <gsplat/vulkan/memory.h>
#include <vector>
#include <cstdint>
#include <string>
#include <fstream>

namespace gsplat::data {
	inline std::vector<glm::vec4> parse_txt_cam_dir(const std::string& path) {
		std::ifstream stream{path};
		std::vector<glm::vec4> vec{};
		while (stream) {
			float x, y, z;
			stream >> x;
			stream >> y;
			stream >> z;

			vec.push_back({x,y,z, 0});
		}
		return vec;
	}
}

#endif // GSPLAT_DATA_GAUSSIAN_H
