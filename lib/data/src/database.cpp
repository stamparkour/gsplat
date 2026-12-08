#include <gsplat/data/database.h>

using namespace gsplat::data;

database database::colmap(const std::string& dir) {
	database o{};

	o.gaussians_v = gsplat::data::gaussian_colmap_txt(dir + "/sparse/0/points3D.txt");
	o.images_v = gsplat::data::image_set::colmap_txt(dir + "/images/", dir + "/sparse/0/images.txt", dir + "/sparse/0/cameras.txt", 20);

	for (auto& g : o.gaussians_v) {
		float dist = 0;
		for (auto& c : o.images_v.data()) {
			auto p = c.pose().position;
			dist += glm::distance(p, g.mean);
		}
		dist /= o.images_v.data().size();
		dist /= 5;
		if (dist < 0.2) dist = 0.2;

		// g.scale *= dist * dist;
	}

	return std::move(o);
}
