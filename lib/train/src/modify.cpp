#include <gsplat/train/modify.h>
#include <gsplat/vulkan/memory.h>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <stdexcept>

using namespace gsplat::data;
using gsplat::vulkan::buffer;

void gsplat::train::split_gaussians(std::vector<gaussian>& gaussians, std::span<const float> grad, float scene_extent, std::mt19937& rng) {
	if (grad.size() != gaussians.size()) throw std::runtime_error("split_gaussians: needs one gradient per gaussian");

	std::normal_distribution<float> normal{0.0f, 1.0f};
	std::vector<gaussian> out;
	out.reserve(gaussians.size());

	for (std::size_t i = 0; i < gaussians.size(); i++) {
		const gaussian& g = gaussians[i];
		glm::vec3 s = glm::abs(glm::vec3(g.scale));

		if (grad[i] < tau_pos) {
			out.push_back(g);
		}
		else if (std::max({s.x, s.y, s.z}) <= percent_dense * scene_extent) {
			// small: clone. the paper's code leaves the copy in place and training pulls them apart
			out.push_back(g);
			out.push_back(g);
		}
		else {
			// big: two children drawn from the parent's own gaussian, smaller by phi
			glm::vec4 q = g.quaternion; // x, y, z, w like the shaders
			glm::mat3 R = glm::mat3_cast(glm::normalize(glm::quat(q.w, q.x, q.y, q.z)));
			for (int c = 0; c < 2; c++) {
				gaussian child = g;
				glm::vec3 z{normal(rng), normal(rng), normal(rng)}; // braces keep the draws in order
				child.mean += glm::vec4(R * (s * z), 0.0f);
				child.scale /= phi;
				out.push_back(child);
			}
		}
	}
	gaussians = std::move(out);
}

void gsplat::train::remove_gaussians(std::vector<gaussian>& gaussians) {
	std::erase_if(gaussians, [](const gaussian& g) { return g.color.color.a < epsilon_alpha; });
}

stamp::task::coroutine<std::vector<gsplat::data::gaussian>> gsplat::train::modify_gaussians(buffer& gaussians, std::span<const float> grad, float scene_extent, std::mt19937& rng, int epoch) {
	std::vector<gaussian> g = co_await gaussians.to_vector<gaussian>();
	split_gaussians(g, grad, scene_extent, rng);
	remove_gaussians(g);
	if (epochs_per_alpha_reset > 0 && (epoch % epochs_per_alpha_reset) == 0) {
		for (int i = 0; i < g.size(); i++) {
			g[i].color.color.a = 0.01;
		}
	}
	if (g.empty()) throw std::runtime_error("modify_gaussians: every gaussian was removed");

	gaussians.clear(); // clear to reduce memory usage
	auto tmp_g = std::move(co_await buffer::from_vector(g));
	if (!gaussians.empty()) {
		gaussians = std::move(tmp_g);
	}
	else {
		// undo resizing to prevent memory error.
		g.resize(gaussians.size() / sizeof(gaussian));
		tmp_g = std::move(co_await buffer::from_vector(g));
		gaussians = std::move(tmp_g);
	}
	co_return g;
}
