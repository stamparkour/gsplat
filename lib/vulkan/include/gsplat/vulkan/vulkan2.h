#ifndef GSPLAT_VULKAN_VULKAN2_H
#define GSPLAT_VULKAN_VULKAN2_H

#include <gsplat/vulkan/config.h>
#include <gsplat/vulkan/vulkan_include.h>
#include <stamp/task/coroutine.h>
#include <cstdint>
#include <stamp/task/coroutine.h>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>

namespace gsplat::vulkan {
	struct vulkan_context_config {
		std::string project_name;
		int major_version;
		int minor_version;
		int patch_version;
	};

    struct vulkan_queue {
        VkQueue handle = VK_NULL_HANDLE;
        uint32_t family_index;
        uint32_t index;
    };

    class vulkan_context {
        inline static vulkan_context* global_context = nullptr;
        inline static const vulkan_context_config* global_config = nullptr;
        inline static VkInstance instance_v = VK_NULL_HANDLE;
        inline static VkPhysicalDevice phys_dev_v = VK_NULL_HANDLE;
        inline static VkDevice dev_v = VK_NULL_HANDLE;
        inline static vulkan_queue queue_v;
        inline static VkDescriptorPool desc_pool_v;
        inline static VkCommandPool cmd_pool_v;
        inline static stamp::task::co_simple_stack on_destroy_stack;
        inline static VkDebugUtilsMessengerEXT debug_messanger_v;

    public:
        vulkan_context(const vulkan_context_config&);
        ~vulkan_context();

		static VkDevice device();
		static VkPhysicalDevice physical_device();
		static VkInstance instance();
		static uint32_t queue_family_index();
		static uint32_t queue_index();
		static VkQueue queue();
		static VkDescriptorPool descriptor_pool();
        static VkCommandPool command_pool();
        static VkQueue graphics_queue();

        static auto co_on_destroy() {
            return on_destroy_stack.push();
        }
    };

    // Contains default device criteria such as graphics and compute queue requirement
    struct device_criteria {
        int discrete_score = 100;
        VkQueueFlags required_queues = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        std::function<int(const VkPhysicalDeviceProperties&)> prop_scorer;
        std::function<int(const VkPhysicalDeviceFeatures&)> feature_scorer;
        std::function<int(const VkPhysicalDeviceMemoryProperties&)> mem_props_scorer;
    };

    VkDebugUtilsMessengerEXT create_debug_messanger(VkInstance instance);
    VkInstance create_instance(const VkApplicationInfo&, std::vector<const char*> layers, std::vector<const char*> exts, VkInstanceCreateFlags);
    VkPhysicalDevice create_physical_device(VkInstance instance, const device_criteria& criteria);
    uint32_t find_queue_family_index(VkPhysicalDevice device, VkQueueFlags required_queues);
    std::vector<VkExtensionProperties> get_available_extensions(const char* layer_name);
    std::vector<const char*> get_glfw_extensions();
    std::vector<VkLayerProperties> get_available_layers();
    std::vector<VkExtensionProperties> get_available_device_extensions(VkPhysicalDevice device, const char* layer_name);

    // Utility functions
    template <typename T, typename U, typename Cmp, typename NotFound>
    bool vec_contains_vec(
        std::vector<T> superset,
        std::vector<U> subset,
        Cmp&& comparator,
        NotFound&& not_found_cb
    );
    template <typename T, typename U, typename Cmp>
    bool vec_contains_vec(
        std::vector<T> superset,
        std::vector<U> subset,
        Cmp&& comparator
    );
}

// Return true if "superset" vector is a superset of subset vector
// else returns false and calls not_found_cb with the first not found element
template <typename T, typename U, typename Cmp, typename NotFound>
bool gsplat::vulkan::vec_contains_vec(
    std::vector<T> superset,
    std::vector<U> subset,
    Cmp&& comparator,
    NotFound&& not_found_cb
) {
    for (auto& val : subset) {
        // Checks if val of subset is in superset
        auto contains_comparator = [&val, &comparator](T superset_val) {
            return comparator(superset_val, val);
        };
        if (!std::any_of(superset.begin(), superset.end(), contains_comparator)) {
            // If val of subset if not in superset, return false and call not_found_cb
            not_found_cb(val);
            return false;
        }
    }
    return true;
}
template <typename T, typename U, typename Cmp>
bool gsplat::vulkan::vec_contains_vec(std::vector<T> superset, std::vector<U> subset, Cmp&& comparator) {
    return vec_contains_vec(superset, subset, std::forward(comparator), [](const U&){});
}

#endif // GSPLAT_VULKAN_VULKAN2_H
